"""Independent batched L-BFGS, three starts, hard-domain feasibility checks.

No global-optimality claim: convergence records concern only local discrete
optimization. The hard barrier remains infinite at nonpositive clearance.
Infeasible initial guesses are restored with a separately recorded soft solve;
hard optimization uses only feasible starts and rejects infeasible trial steps.
"""

import time

import numpy as np
import torch

from .paths import DiscretePath


def optimize(metric, initial, max_iterations=160, gradient_tolerance=1e-4,
             relative_tolerance=1e-7, subdivisions=16):
    """One L-BFGS history and Armijo step length per sample, memory 8.

    Converged iff gradient infinity norm <= tolerance, or both relative energy
    change <= tolerance and max-coordinate step <= tolerance for 3 accepted
    iterations. Backtracking exhaustion is a failure, never convergence.
    """
    shape = initial[:, 1:-1].shape
    first, last = initial[:, :1].detach(), initial[:, -1:].detach()

    def assemble(flat):
        return torch.cat((first, flat.reshape(shape), last), dim=1)

    def value_grad(flat):
        variable = flat.detach().requires_grad_(True)
        energy = metric.energy(assemble(variable))
        gradient = torch.autograd.grad(energy.sum(), variable)[0]
        return energy.detach(), gradient.detach()

    flat = initial[:, 1:-1].flatten(1).clone()
    energy, gradient = value_grad(flat)
    if not torch.isfinite(energy).all() or not torch.isfinite(gradient).all():
        raise ValueError("Optimizer initial state must have finite energy/gradient")
    count = len(flat)
    active = torch.ones(count, dtype=torch.bool)
    status = torch.full((count,), 3, dtype=torch.int64)  # 3 iteration limit
    iterations = torch.zeros(count, dtype=torch.int64)
    small_steps = torch.zeros(count, dtype=torch.int64)
    history = []
    for iteration in range(max_iterations):
        done = gradient.abs().amax(-1) <= gradient_tolerance
        status[active & done] = 0
        active &= ~done
        if not active.any():
            break
        q, alphas = gradient.clone(), []
        for displacement, grad_change, rho in reversed(history):
            alpha = rho * (displacement * q).sum(-1)
            q -= alpha[:, None] * grad_change
            alphas.append(alpha)
        if history:
            displacement, grad_change, _ = history[-1]
            gamma = ((displacement * grad_change).sum(-1) / grad_change.square().sum(-1).clamp_min(1e-24)).clamp(1e-5, 100)
        else:
            gamma = torch.full((count,), 1 / (2 * (initial.shape[1] - 1)), dtype=flat.dtype)
        direction = gamma[:, None] * q
        for (displacement, grad_change, rho), alpha in zip(history, reversed(alphas)):
            adjustment = rho * (grad_change * direction).sum(-1)
            direction += displacement * (alpha - adjustment)[:, None]
        direction = -direction
        descent = (direction * gradient).sum(-1)
        wrong = (descent >= 0) | ~torch.isfinite(direction).all(-1)
        direction[wrong] = -gradient[wrong] / (2 * (initial.shape[1] - 1))
        # Bound proposed displacement, then use an actual objective line search.
        direction *= (2 / direction.norm(dim=-1).clamp_min(2))[:, None]
        direction[~active] = 0
        descent = (direction * gradient).sum(-1)
        scale = torch.ones(count, dtype=flat.dtype)
        accepted = ~active
        next_flat = flat.clone()
        for _ in range(22):
            pending = torch.where(~accepted)[0]
            trial = flat[pending] + scale[pending, None] * direction[pending]
            with torch.no_grad():
                points = torch.cat((first[pending], trial.reshape(len(pending), *shape[1:]), last[pending]), dim=1)
                pending_metric = metric.select(pending)
                trial_energy = pending_metric.energy(points)
                good = torch.isfinite(trial_energy) & (trial_energy <= energy[pending] + 1e-4 * scale[pending] * descent[pending])
                if metric.kind == "hard" and good.any():
                    candidates = torch.where(good)[0]
                    good[candidates] &= pending_metric.select(candidates).minimum_gap(points[candidates], subdivisions) > 0
            take = pending[good]
            next_flat[take] = trial[good]
            accepted[take] = True
            if accepted.all():
                break
            scale[~accepted] *= 0.5
        failed = active & ~accepted
        status[failed] = 2
        active &= ~failed
        iterations[active] = iteration + 1
        next_energy, next_gradient = value_grad(next_flat)
        displacement = next_flat - flat
        grad_change = next_gradient - gradient
        sy = (displacement * grad_change).sum(-1)
        usable = sy > 1e-12 * displacement.norm(dim=-1) * grad_change.norm(dim=-1)
        rho = torch.where(usable, 1 / sy.clamp_min(1e-30), torch.zeros_like(sy))
        history.append((displacement, grad_change, rho))
        history = history[-8:]
        small = ((energy - next_energy).abs() <= relative_tolerance * energy.abs().clamp_min(1))
        small &= displacement.abs().amax(-1) <= relative_tolerance
        small_steps = torch.where(active & small, small_steps + 1, torch.zeros_like(small_steps))
        stable = active & (small_steps >= 3)
        status[stable] = 1
        active &= ~stable
        flat, energy, gradient = next_flat, next_energy, next_gradient
    status[active & (gradient.abs().amax(-1) <= gradient_tolerance)] = 0
    return assemble(flat).detach(), dict(energy=energy, gradient_inf=gradient.abs().amax(-1),
                                         iterations=iterations, status=status)


def initial_guesses(metric, a0, a1, knots):
    times = torch.linspace(0, 1, knots, dtype=a0.dtype)
    straight = a0[:, None] + times[None, :, None, None] * (a1 - a0)[:, None]
    zero = torch.where((times <= 0.5)[None, :, None, None],
        (1 - 2 * times)[None, :, None, None] * a0[:, None],
        (2 * times - 1)[None, :, None, None] * a1[:, None])
    variable = straight.detach().requires_grad_(True)
    soft = metric.select(torch.arange(len(a0)), kind="soft")
    distances = soft.distances(variable)
    cost = ((soft.ell - distances).clamp_min(0) / soft.ell).square().sum()
    gradient = torch.autograd.grad(cost, variable)[0]
    direction = -gradient / gradient.flatten(2).norm(dim=-1).clamp_min(1e-12)[:, :, None, None]
    bent = straight + 2 * torch.sin(torch.pi * times)[None, :, None, None] * direction
    bent[:, 0], bent[:, -1] = a0, a1
    return torch.stack((straight, zero, bent.detach()), dim=1)


def reparameterize(points):
    """Equal g arc-length polygon samples, node speed L_g * unit tangent.

    Hermite's analytic derivative is the training label between knots. As with
    any finite Hermite reconstruction, its between-knot speed need not be
    exactly constant; collision checks use this final curve, not the polygon.
    """
    points = np.asarray(points, dtype=np.float64)
    count, knots, horizon, _ = points.shape
    result, velocities, lengths = np.empty_like(points), np.empty_like(points), []
    for i, row in enumerate(points):
        flat = row.reshape(knots, -1)
        segment_lengths = np.linalg.norm(np.diff(flat, axis=0), axis=1)
        arc = np.r_[0, np.cumsum(segment_lengths)]
        length = arc[-1]
        lengths.append(length)
        if length <= 1e-14:
            result[i] = row[0]
            velocities[i] = 0
            continue
        keep = np.r_[True, segment_lengths > 1e-14]
        targets = np.linspace(0, length, knots)
        sampled = np.stack([np.interp(targets, arc[keep], flat[keep, d]) for d in range(flat.shape[1])], axis=-1)
        sampled[0], sampled[-1] = flat[0], flat[-1]
        tangents = np.empty_like(sampled)
        tangents[0], tangents[-1] = sampled[1] - sampled[0], sampled[-1] - sampled[-2]
        tangents[1:-1] = sampled[2:] - sampled[:-2]
        norms = np.linalg.norm(tangents, axis=-1, keepdims=True)
        velocities[i] = (length * tangents / np.maximum(norms, 1e-14)).reshape(knots, horizon, 2)
        result[i] = sampled.reshape(knots, horizon, 2)
    return result, velocities, np.asarray(lengths)


def interpolated_minimum(metric, points, velocities, subdivisions=16):
    knots = points.shape[1]
    if subdivisions < 16:
        raise ValueError("At least 16 subdivisions are required")
    path = DiscretePath(np.linspace(0, 1, knots), points, velocities, np.arange(len(points)).astype(str))
    times = torch.linspace(0, 1, (knots - 1) * subdivisions + 1)
    indices = torch.arange(len(points)).repeat_interleave(len(times))
    query, _ = path.sample(indices, times.repeat(len(points)))
    query = query.reshape(len(points), len(times), *points.shape[-2:]).double()
    return metric.distances(query).amin((1, 2, 3))


def solve(metric, a0, a1, knots=17, max_iterations=160, gradient_tolerance=1e-4,
          relative_tolerance=1e-7, subdivisions=16):
    """Solve an affected batch; endpoints and returned paths are normalized x."""
    start = time.monotonic()
    initials = initial_guesses(metric, a0, a1, knots)
    count = len(a0)
    repeated = metric.select(torch.arange(count).repeat_interleave(3))
    guesses = initials.flatten(0, 1)
    with torch.no_grad():
        initial_energy = repeated.energy(guesses)
        initial_gap = repeated.minimum_gap(guesses, subdivisions)
    restoration_iterations = torch.zeros(3 * count, dtype=torch.int64)
    if metric.kind == "hard":
        invalid = torch.where(initial_gap <= 0)[0]
        if len(invalid):
            soft_metric = repeated.select(invalid, kind="soft", beta=40.0)
            restored, info = optimize(soft_metric, guesses[invalid], max_iterations=min(max_iterations, 80),
                                     gradient_tolerance=gradient_tolerance, relative_tolerance=relative_tolerance,
                                     subdivisions=subdivisions)
            guesses[invalid] = restored
            restoration_iterations[invalid] = info["iterations"]
    with torch.no_grad():
        feasible = repeated.minimum_gap(guesses, subdivisions) > 0 if metric.kind == "hard" else torch.ones(3 * count, dtype=torch.bool)
        restored_energy = repeated.energy(guesses)
    chosen = torch.where(feasible & torch.isfinite(restored_energy))[0]
    energy = torch.full((3 * count,), float("inf"), dtype=a0.dtype)
    iterations = torch.zeros(3 * count, dtype=torch.int64)
    status = torch.full((3 * count,), 4, dtype=torch.int64)  # infeasible initialization
    gradient_inf = torch.full((3 * count,), float("inf"), dtype=a0.dtype)
    if len(chosen):
        improved, info = optimize(repeated.select(chosen), guesses[chosen], max_iterations=max_iterations,
                                 gradient_tolerance=gradient_tolerance, relative_tolerance=relative_tolerance,
                                 subdivisions=subdivisions)
        guesses[chosen] = improved
        energy[chosen], iterations[chosen], status[chosen], gradient_inf[chosen] = (
            info["energy"], info["iterations"], info["status"], info["gradient_inf"])
    winner = energy.reshape(count, 3).argmin(-1)
    selected = torch.arange(count) * 3 + winner
    points, velocities, lengths = reparameterize(guesses[selected].numpy())
    final_gap = interpolated_minimum(metric, points, velocities, subdivisions)
    # Reparameterization is recorded separately: it deliberately changes E_G.
    with torch.no_grad():
        reparameterized_energy = metric.energy(torch.from_numpy(points))
    line = initials[:, 0].numpy()
    deviation = np.linalg.norm((points - line).reshape(count, knots, -1), axis=-1).max(-1)
    return points, velocities, dict(
        initial_energy=initial_energy.reshape(count, 3).numpy(),
        restored_energy=restored_energy.reshape(count, 3).numpy(),
        optimized_energy=energy.reshape(count, 3).numpy(),
        reparameterized_energy=reparameterized_energy.numpy(),
        iterations=iterations.reshape(count, 3).numpy(), status=status.reshape(count, 3).numpy(),
        gradient_inf=gradient_inf.reshape(count, 3).numpy(),
        restoration_iterations=restoration_iterations.reshape(count, 3).numpy(),
        winner=winner.numpy(), selected_energy=energy[selected].numpy(),
        converged=((status[selected] == 0) | (status[selected] == 1)).numpy(),
        hard_initialization_failed=(~torch.isfinite(energy[selected])).numpy(),
        minimum_gap=final_gap.numpy(), max_deviation=deviation, g_length=lengths,
        seconds_per_path=np.full(count, (time.monotonic() - start) / count))
