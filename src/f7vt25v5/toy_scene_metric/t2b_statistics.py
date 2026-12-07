"""Compute validation selections and held-out evaluation statistics."""

import math

import numpy as np


METRIC_ARMS = ("conformal-soft", "conformal-hard", "directional-soft", "directional-hard")


def choose_setting(rows, baseline_reach):
    if not rows:
        raise ValueError("No tuning settings")
    eligible = [row for row in rows if row["iid_reach"] >= baseline_reach - .02 - 1e-12]
    if eligible:
        selected = min(eligible, key=lambda row: (row["shift_collision"], -row["iid_reach"], str(row["setting"])))
    else:
        selected = min(rows, key=lambda row: (-row["iid_reach"], row["shift_collision"], str(row["setting"])))
    return dict(selected=selected, constraint_satisfied=bool(eligible), baseline_reach=baseline_reach,
                minimum_iid_reach=baseline_reach - .02)


def paired(values, reference):
    values, reference = np.asarray(values, float), np.asarray(reference, float)
    if values.shape != (3,) or reference.shape != (3,) or not np.isfinite([values, reference]).all():
        raise ValueError("Exactly three finite, aligned seeds required")
    differences = reference - values
    return dict(mean=float(differences.mean()), se=float(differences.std(ddof=1) / math.sqrt(3)),
                by_seed=differences.tolist())


def toy_gate(validation, test):
    if any(arm not in validation for arm in METRIC_ARMS):
        raise ValueError("Four validation metric arms required")
    for arm in METRIC_ARMS:
        if np.asarray(validation[arm]).shape != (3,):
            raise ValueError("Three validation seeds required")
    winner = min(METRIC_ARMS, key=lambda arm: float(np.mean(validation[arm])))
    collision = paired(test[winner]["collision"], test["straight"]["collision"])
    reach = paired(test[winner]["reach"], test["straight"]["reach"])
    winner_collision = float(np.mean(test[winner]["collision"]))
    control_collision = float(np.mean(test["same-information"]["collision"]))
    checks = dict(collision_reduction=collision["mean"] > 0 and collision["mean"] > 2 * collision["se"],
                  no_worse_than_same_information=winner_collision <= control_collision,
                  reach_noninferiority=reach["mean"] <= 2 * reach["se"])
    return dict(winner=winner, validation_collision={a: float(np.mean(validation[a])) for a in METRIC_ARMS},
        collision_reduction=collision, reach_drop=reach, winner_collision=winner_collision,
        same_information_collision=control_collision, checks=checks, passed=all(checks.values()))


def binomial_se(rate, count):
    if not 0 <= rate <= 1 or count < 1:
        raise ValueError("Invalid binomial rate/count")
    return math.sqrt(rate * (1 - rate) / count)


def summarize(values, reference):
    values = np.asarray(values, float)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)),
                seed_se=float(values.std(ddof=1) / math.sqrt(3)), by_seed=values.tolist(),
                paired_difference_from_straight=paired(values, reference))
