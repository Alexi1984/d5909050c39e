"""CPU geodesics for the scene metric (native/geodesic.cpp): the objective and solver of fast.py, one problem at a time.

`build` compiles the kernel into a run directory (server only). `Solver(library, atlas)` wraps the leaves of a fast.Atlas;
`rows(Rows)` flattens the geometry of every row, and `solve` / `energy` / `distances` evaluate one row. Results equal the torch
implementation up to rounding (tests/libero_scene_metric/test_native.py); the search for nearby geometry is redone whenever a
ball may have moved by more than `delta`, and every solution is checked on a fresh search at the barrier radius.
"""
import ctypes
import functools
from pathlib import Path
import subprocess

import numpy as np

SOURCE = Path(__file__).parent / 'native' / 'geodesic.cpp'
INFO = ('affected', 'gap', 'straight_energy', 'energy', 'gradient', 'iterations', 'evaluations', 'status', 'winner', 'rounds',
        'unverified', 'builds', 'queries', 'cluster_queries', 'sphere_queries', 'collect_seconds')
POINT = 13                                                       # position 3, rotation 9 (row-major), gripper 1
double, long, integer, unsigned = (np.ctypeslib.ndpointer(dtype=t, flags='C_CONTIGUOUS') for t in (np.float64, np.int64, np.int32, np.uint64))


def build(directory, flags=('-O3', '-march=native')):
    """Compile once; returns the path of the shared library."""
    library = Path(directory) / 'geodesic.so'
    if not library.exists():
        result = subprocess.run(['c++', '-std=c++17', '-shared', '-fPIC', *flags, str(SOURCE), '-o', str(library)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
    return library


@functools.lru_cache(maxsize=4)
def load(library):
    lib = ctypes.CDLL(str(library))
    geometry = [ctypes.c_int, ctypes.c_int, double, double, long, long, ctypes.c_int, double, double, unsigned, ctypes.c_int, integer,
                integer, double, double]
    lib.ag_atlas.argtypes = [ctypes.c_int, integer, double, double, double, double, double, double, integer, ctypes.c_void_p]
    lib.ag_atlas.restype = ctypes.c_void_p
    lib.ag_free.argtypes, lib.ag_free.restype = [ctypes.c_void_p], None
    lib.ag_leaf_distance.argtypes, lib.ag_leaf_distance.restype = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, double, double, ctypes.c_void_p], None
    lib.ag_energy.argtypes = [ctypes.c_void_p, *geometry, double, double, double, double, double, double, double]
    lib.ag_energy.restype = ctypes.c_int
    lib.ag_distances.argtypes = [ctypes.c_void_p, *geometry, double, double, ctypes.c_int, double, ctypes.c_double, double]
    lib.ag_distances.restype = ctypes.c_int
    lib.ag_solve.argtypes = [ctypes.c_void_p, *geometry, double, double, ctypes.c_int, double, double, double, double]
    lib.ag_solve.restype = ctypes.c_int
    # Previously compiled conformal libraries retain their original ABI.
    if hasattr(lib, 'ag_pullback_energy'):
        lib.ag_pullback_energy.argtypes = lib.ag_energy.argtypes
        lib.ag_pullback_solve.argtypes = lib.ag_solve.argtypes
    return lib


class Options:
    """Solver settings. `delta` is the ball displacement (m) after which nearby geometry is searched again; `kappa` bounds how much
    faster than the ball the sampled distance may change (the search radius is ell + kappa*delta)."""

    def __init__(self, knots=17, ell=.02, beta=39.785163964294284, max_iterations=60, stall=3, history=8, line_search_steps=20, starts=2,
                 rounds=4, gradient_tolerance=1e-4, relative_tolerance=1e-4, step_limit=4., kappa=1.5, delta=.004, form='conformal'):
        if form not in ('conformal', 'pullback') or not np.isfinite([ell, beta]).all() or ell <= 0 or beta < 0:
            raise ValueError('Invalid scene metric form, range or strength')
        self.form = form
        self.knots, self.ell, self.beta = knots, ell, beta
        self.values = np.array([knots, max_iterations, stall, history, line_search_steps, starts, rounds, ell, beta, gradient_tolerance,
                                relative_tolerance, step_limit, kappa, delta], dtype=np.float64)


class Solver:
    def __init__(self, library, atlas):
        self.lib, self.atlas = load(str(library)), atlas
        leaves = len(atlas.kind)
        kind = np.array(atlas.kind, dtype=np.int32)
        fields = {name: getattr(atlas, name).cpu().double().numpy() for name in ('size', 'low', 'high', 'shape_low', 'shape_high')}
        self.volumes, dims, values = [], np.full((leaves, 3), 2, dtype=np.int32), []
        pointers = (ctypes.c_void_p * leaves)()
        for i in range(leaves):
            if kind[i] < 0:
                grid = atlas.volume[i].detach().cpu().float().numpy()
                self.volumes.append(grid)                        # keep alive
                dims[i] = grid.shape[::-1]
                pointers[i] = grid.ctypes.data
        error = np.array([float(e) for e in atlas.error.cpu()], dtype=np.float64)
        self.handle = self.lib.ag_atlas(leaves, kind, fields['size'].copy(), fields['low'].copy(), fields['high'].copy(),
                                        fields['shape_low'].copy(), fields['shape_high'].copy(), error, dims, ctypes.cast(pointers, ctypes.c_void_p))
        self.pointers = pointers

    def __del__(self):
        if getattr(self, 'handle', None):
            self.lib.ag_free(self.handle)
            self.handle = None

    def leaf_distance(self, leaf, x, gradient=False):
        x = np.ascontiguousarray(x, dtype=np.float64)
        value, grad = np.empty(len(x)), np.empty((len(x), 3)) if gradient else None
        self.lib.ag_leaf_distance(self.handle, int(leaf), len(x), x, value, grad.ctypes.data if gradient else None)
        return (value, grad) if gradient else value


class RowGeometry:
    """Flat geometry of every row of a fast.Rows as numpy arrays; `row(i)` gives the ctypes arguments of one row."""

    def __init__(self, rows):
        # cluster order: clusters of a row are contiguous and refer to contiguous balls
        self.groups = rows.groups
        numpy = lambda t, kind=np.float64: np.ascontiguousarray(t.detach().cpu().numpy(), dtype=kind)
        self.cluster_center, self.cluster_radius = numpy(rows.cluster_center), numpy(rows.cluster_radius)
        self.cluster_first, self.cluster_count = numpy(rows.cluster_start, np.int64), numpy(rows.cluster_count, np.int64)
        self.cluster_row = numpy(rows.cluster_row, np.int64)
        self.ball, self.radius = numpy(rows.ball), numpy(rows.radius)
        allowed = rows.allowed.cpu().numpy()
        weight = (np.uint64(1) << np.arange(rows.groups, dtype=np.uint64))
        self.mask = np.ascontiguousarray((allowed.astype(np.uint64) * weight[None]).sum(1, dtype=np.uint64) if rows.groups else np.zeros(len(allowed), np.uint64))
        self.leaf, self.group = numpy(rows.leaf, np.int32), numpy(rows.group, np.int32)
        self.center, self.rotation = numpy(rows.center), numpy(rows.rotation)
        self.element_first, self.element_count = numpy(rows.element_start, np.int64), numpy(rows.element_count, np.int64)
        self.rows = rows.size
        self.cluster_begin = np.searchsorted(self.cluster_row, np.arange(self.rows + 1))
        if rows.size and (len(self.cluster_begin) != rows.size + 1 or np.any(np.diff(self.cluster_row) < 0)):
            raise ValueError('Rows are not grouped by row')
        self.ball_begin = np.concatenate(([0], np.cumsum(np.bincount(rows.ball_row.cpu().numpy(), minlength=self.rows)))).astype(np.int64)

    def arguments(self, row):
        c0, c1 = int(self.cluster_begin[row]), int(self.cluster_begin[row + 1])
        first = int(self.cluster_first[c0]) if c1 > c0 else int(self.ball_begin[row])
        b0, b1 = int(self.ball_begin[row]), int(self.ball_begin[row + 1])
        e0, e1 = int(self.element_first[row]), int(self.element_first[row] + self.element_count[row])
        if first != b0 and c1 > c0:
            raise ValueError('Balls of a row must be contiguous')
        # at least one entry each, so that empty arrays keep a valid pointer
        pad = lambda a: a if a.size else np.zeros((1,) + a.shape[1:], a.dtype)
        return (self.groups, c1 - c0, pad(self.cluster_center[c0:c1]), pad(self.cluster_radius[c0:c1]), pad(self.cluster_first[c0:c1] - b0),
                pad(self.cluster_count[c0:c1]), b1 - b0, pad(self.ball[b0:b1]), pad(self.radius[b0:b1]), pad(self.mask[b0:b1]), e1 - e0,
                pad(self.leaf[e0:e1]), pad(self.group[e0:e1]), pad(self.center[e0:e1]), pad(self.rotation[e0:e1].reshape(e1 - e0, 9)))


def mapping_arrays(position, rotation, md_low, md_span, command_low, command_span):
    """[30] doubles per row: p0, r0 (row-major), md_low, md_span, command_low, command_span. Inputs are [B,3], [B,3,3], [6], [6], [3], [3]."""
    b = len(position)
    out = np.empty((b, 30))
    out[:, :3], out[:, 3:12] = position, rotation.reshape(b, 9)
    out[:, 12:18], out[:, 18:24], out[:, 24:27], out[:, 27:30] = md_low, md_span, command_low, command_span
    return np.ascontiguousarray(out)


def mapping_of(mapping):
    numpy = lambda t: t.detach().cpu().double().numpy()
    return mapping_arrays(numpy(mapping.position), numpy(mapping.rotation), numpy(mapping.md_low), numpy(mapping.md_span),
                          numpy(mapping.command_low), numpy(mapping.command_span))


def energy(solver, geometry, row, mapping, options, path):
    """E*(7H), gradient [K-2,H,7], wbar [K-1], Phi at the 2K-1 quadrature points of one path [K,H,13]."""
    path = np.ascontiguousarray(path, dtype=np.float64)
    knots, horizon = path.shape[:2]
    value, gradient, wbar = np.empty(1), np.empty((knots - 2, horizon, 7)), np.empty(knots - 1)
    phi = np.empty(2 * knots - 1)
    opt = options.values.copy()
    opt[0] = knots
    evaluate = solver.lib.ag_pullback_energy if options.form == 'pullback' else solver.lib.ag_energy
    evaluate(solver.handle, *geometry.arguments(row), mapping[row:row + 1].copy(), opt, path, value, gradient, wbar, phi)
    return float(value[0]), gradient, wbar, phi


def distances(solver, geometry, row, mapping, options, states, cutoff):
    """min distance per (point, step, group) [Q,H,G], inf at or above the cutoff."""
    states = np.ascontiguousarray(states, dtype=np.float64)
    out = np.empty((len(states), states.shape[1], geometry.groups))
    solver.lib.ag_distances(solver.handle, *geometry.arguments(row), mapping[row:row + 1].copy(), options.values, len(states), states, cutoff, out)
    return out


def solve(solver, geometry, row, mapping, options, a0, a1):
    """Geodesics of the endpoint pairs a0, a1 [M,H,13] that share the geometry of `row`; (points [M,K,H,13], info dict of [M])."""
    a0, a1 = (np.ascontiguousarray(v, dtype=np.float64) for v in (a0, a1))
    count, horizon = a0.shape[:2]
    out = np.empty((count, options.knots, horizon, POINT))
    info = np.empty((count, len(INFO)))
    minimize = solver.lib.ag_pullback_solve if options.form == 'pullback' else solver.lib.ag_solve
    minimize(solver.handle, *geometry.arguments(row), mapping[row:row + 1].copy(), options.values, count, a0, a1, out, info)
    return out, {name: info[:, i] for i, name in enumerate(INFO)}


def solve_arm(solver, geometry, row, mapping, options, a0, a1):
    """Solve the scene metric's arm factor. Geometry uses the observed hand shape.

    A zero gripper coordinate embeds the six-dimensional arm problem in the existing
    kernel. Its gripper gradient vanishes for every iterate. Keeping that coordinate
    zero through arc-length resampling and Hermite interpolation gives zero gripper
    displacement in the training reader, which already supplies A's true gripper path.
    The independent linear gripper path adds the same constant to both reported energies.
    """
    start, end = (np.array(v, dtype=np.float64, copy=True) for v in (a0, a1))
    gripper_energy = .5 * np.square(end[..., 12] - start[..., 12]).sum(axis=-1) / (7 * start.shape[-2])
    start[..., 12] = 0.
    end[..., 12] = 0.
    points, info = solve(solver, geometry, row, mapping, options, start, end)
    info['energy'] += gripper_energy
    info['straight_energy'] += gripper_energy
    return points, info
