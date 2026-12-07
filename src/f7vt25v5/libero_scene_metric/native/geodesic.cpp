// CPU kernel for scene-metric geodesics: the objective, endpoints, quadrature and retractions of fast.py / metric.py,
// one problem at a time, double precision, hand-written gradients. Compiled on the server by native.py and compared
// with the torch implementation by tests/libero_scene_metric/test_native.py. No torch, no simulator.
//
// A path has K knots, each a state of H steps (position[3], rotation[9] row-major, gripper[1]); the 2K-1 quadrature
// points are the knots and the interval midpoints. A state maps to 2H+1 end-effector poses (context pose, then the
// middle and the end of every step). Phi(state) = sum over steps and obstacle groups of phi(min distance), the minimum
// over three sweep poses, moving balls and obstacle leaves.
//
// Candidate (pose, ball, leaf) triples are collected by lower bounds, reused while no ball can have moved by more than
// `delta`, and collected again otherwise. `verify` evaluates the final path on a fresh collection at the barrier
// radius; a path whose energy differs is continued (see solve_pair).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using std::vector;

namespace {

const double INF = std::numeric_limits<double>::infinity();
enum { H = 8, J = 2 * H + 1, C = 13, D = 7 * H };      // steps, poses, state size, tangent size per knot

// ---------------------------------------------------------------- small linear algebra and SO(3) -------------------

inline double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline void cross3(const double* a, const double* b, double* o) {
    double x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
    o[0] = x; o[1] = y; o[2] = z;
}
inline void mv(const double* A, const double* v, double* o) {
    double x = dot3(A, v), y = dot3(A + 3, v), z = dot3(A + 6, v);
    o[0] = x; o[1] = y; o[2] = z;
}
inline void mtv(const double* A, const double* v, double* o) {
    double x = A[0] * v[0] + A[3] * v[1] + A[6] * v[2], y = A[1] * v[0] + A[4] * v[1] + A[7] * v[2], z = A[2] * v[0] + A[5] * v[1] + A[8] * v[2];
    o[0] = x; o[1] = y; o[2] = z;
}
inline void mul(const double* A, const double* B, double* O) {
    double t[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
    std::memcpy(O, t, sizeof t);
}
inline void mulT(const double* A, const double* B, double* O) {   // A^T B
    double t[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) t[3 * i + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
    std::memcpy(O, t, sizeof t);
}

void so3_exp(const double* w, double* R) {
    double t2 = dot3(w, w), a, b;
    if (t2 < 1e-8) {
        a = 1 - t2 / 6 + t2 * t2 / 120 - t2 * t2 * t2 / 5040;
        b = .5 - t2 / 24 + t2 * t2 / 720 - t2 * t2 * t2 / 40320;
    } else {
        double t = std::sqrt(t2), s = std::sin(.5 * t);
        a = std::sin(t) / t;
        b = 2 * s * s / t2;
    }
    double x = w[0], y = w[1], z = w[2], c = 1 - b * t2;
    R[0] = c + b * x * x; R[1] = b * x * y - a * z; R[2] = b * x * z + a * y;
    R[3] = b * x * y + a * z; R[4] = c + b * y * y; R[5] = b * y * z - a * x;
    R[6] = b * x * z - a * y; R[7] = b * y * z + a * x; R[8] = c + b * z * z;
}

void so3_log(const double* r, double* out) {            // Shepperd, as openwam so3.log
    double d[4] = {1 + r[0] + r[4] + r[8], 1 + r[0] - r[4] - r[8], 1 - r[0] + r[4] - r[8], 1 - r[0] - r[4] + r[8]};
    double x = r[7] - r[5], y = r[2] - r[6], z = r[3] - r[1], xy = r[1] + r[3], xz = r[2] + r[6], yz = r[5] + r[7];
    int k = 0;
    for (int i = 1; i < 4; i++) if (d[i] > d[k]) k = i;
    double q[4];
    switch (k) {
        case 0: q[0] = d[0]; q[1] = x; q[2] = y; q[3] = z; break;
        case 1: q[0] = x; q[1] = d[1]; q[2] = xy; q[3] = xz; break;
        case 2: q[0] = y; q[1] = xy; q[2] = d[2]; q[3] = yz; break;
        default: q[0] = z; q[1] = xz; q[2] = yz; q[3] = d[3];
    }
    double n = 1 / (2 * std::sqrt(d[k]));
    for (double& v : q) v *= n;
    n = 1 / std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& v : q) v *= n;
    if (q[0] < 0) for (double& v : q) v = -v;
    double s2 = q[1] * q[1] + q[2] * q[2] + q[3] * q[3], s = std::sqrt(std::max(s2, 1e-30));
    double scale = s2 < 1e-8 ? 2 + s2 / 3 + 3 * s2 * s2 / 20 + 5 * s2 * s2 * s2 / 56 : 2 * std::atan2(s, q[0]) / s;
    for (int i = 0; i < 3; i++) out[i] = q[i + 1] * scale;
}

// Jacobian coefficients: J_l = I + a hat + b hat^2, J_l^{-1} = I - hat/2 + c hat^2; right versions flip the sign of hat.
struct Jac { double a, b, c; };
Jac jacobian(const double* w) {
    double t2 = dot3(w, w);
    if (t2 < 1e-2) {
        double t4 = t2 * t2, t6 = t4 * t2;
        return {.5 - t2 / 24 + t4 / 720 - t6 / 40320, 1. / 6 - t2 / 120 + t4 / 5040 - t6 / 362880, 1. / 12 + t2 / 720 + t4 / 30240 + t6 / 1209600};
    }
    double t = std::sqrt(t2), s = std::sin(.5 * t);
    return {2 * s * s / t2, (t - std::sin(t)) / (t2 * t), 1 / t2 - (1 + std::cos(t)) / (2 * t * std::sin(t))};
}
inline void apply(const double* w, double s1, double s2, const double* v, double* o) {   // v + s1 w x v + s2 w x (w x v)
    double t[3], u[3];
    cross3(w, v, t); cross3(w, t, u);
    for (int i = 0; i < 3; i++) o[i] = v[i] + s1 * t[i] + s2 * u[i];
}
inline void jl(const double* w, const Jac& j, const double* v, double* o) { apply(w, j.a, j.b, v, o); }
inline void jl_inv(const double* w, const Jac& j, const double* v, double* o) { apply(w, -.5, j.c, v, o); }
inline void jr_inv(const double* w, const Jac& j, const double* v, double* o) { apply(w, .5, j.c, v, o); }

// ------------------------------------------------------------------------------ distance fields --------------------

struct Leaf {
    int kind, n[3];                     // kind -1: grid
    double size[3], low[3], high[3], slow[3], shigh[3], error, scale[3], slack;
    const float* values;                // [nz][ny][nx]
};

inline double trilinear(const Leaf& L, const double* c, double* dg) {
    double t[3];
    int i[3];
    for (int k = 0; k < 3; k++) {
        double f = (c[k] - L.low[k]) * L.scale[k];
        int q = (int)f;
        if (q > L.n[k] - 2) q = L.n[k] - 2;
        if (q < 0) q = 0;
        i[k] = q; t[k] = f - q;
    }
    const long row = L.n[0], plane = (long)L.n[0] * L.n[1];
    const float* v = L.values + i[2] * plane + i[1] * row + i[0];
    const double c000 = v[0], c100 = v[1], c010 = v[row], c110 = v[row + 1];
    const float* u = v + plane;
    const double c001 = u[0], c101 = u[1], c011 = u[row], c111 = u[row + 1];
    const double a = t[0], b = t[1], e = t[2];
    const double x00 = c000 + (c100 - c000) * a, x10 = c010 + (c110 - c010) * a, x01 = c001 + (c101 - c001) * a, x11 = c011 + (c111 - c011) * a;
    const double y0 = x00 + (x10 - x00) * b, y1 = x01 + (x11 - x01) * b;
    if (dg) {
        double dx0 = (c100 - c000) + ((c110 - c010) - (c100 - c000)) * b, dx1 = (c101 - c001) + ((c111 - c011) - (c101 - c001)) * b;
        dg[0] = (dx0 + (dx1 - dx0) * e) * L.scale[0];
        dg[1] = ((x10 - x00) + ((x11 - x01) - (x10 - x00)) * e) * L.scale[1];
        dg[2] = (y1 - y0) * L.scale[2];
    }
    return y0 + (y1 - y0) * e;
}

inline double primitive(const Leaf& L, const double* p, double* g) {
    double q0, q1, m, n, co0, co1;
    switch (L.kind) {
        case 0:
            if (g) { g[0] = g[1] = 0; g[2] = 1; }
            return p[2];
        case 2:
            n = std::max(std::sqrt(dot3(p, p)), 1e-30);
            if (g) for (int i = 0; i < 3; i++) g[i] = p[i] / n;
            return n - L.size[0];
        case 3: {
            double z = p[2] - std::min(std::max(p[2], -L.size[1]), L.size[1]);
            n = std::max(std::sqrt(p[0] * p[0] + p[1] * p[1] + z * z), 1e-30);
            if (g) { g[0] = p[0] / n; g[1] = p[1] / n; g[2] = z / n; }
            return n - L.size[0];
        }
        case 5: {
            double r = std::max(std::sqrt(p[0] * p[0] + p[1] * p[1]), 1e-30);
            q0 = r - L.size[0]; q1 = std::fabs(p[2]) - L.size[1];
            m = std::max(q0, q1);
            co0 = std::max(q0, 0.); co1 = std::max(q1, 0.);
            n = std::max(std::sqrt(co0 * co0 + co1 * co1), 1e-30);
            if (g) {
                double radial, axial;
                if (m > 0) { radial = co0 / n; axial = co1 / n; }
                else if (q0 >= q1) { radial = 1; axial = 0; }
                else { radial = 0; axial = 1; }
                double s = p[2] > 0 ? 1. : (p[2] < 0 ? -1. : 0.);
                g[0] = radial * p[0] / r; g[1] = radial * p[1] / r; g[2] = axial * s;
            }
            return n + std::min(m, 0.);
        }
        default: {                      // 6, box
            double q[3] = {std::fabs(p[0]) - L.size[0], std::fabs(p[1]) - L.size[1], std::fabs(p[2]) - L.size[2]};
            int axis = 0;
            for (int i = 1; i < 3; i++) if (q[i] > q[axis]) axis = i;
            double o[3] = {std::max(q[0], 0.), std::max(q[1], 0.), std::max(q[2], 0.)};
            n = std::max(std::sqrt(dot3(o, o)), 1e-30);
            if (g) {
                for (int i = 0; i < 3; i++) {
                    double s = p[i] > 0 ? 1. : (p[i] < 0 ? -1. : 0.);
                    g[i] = q[axis] > 0 ? o[i] / n * s : (i == axis ? s : 0.);
                }
            }
            return n + std::min(q[axis], 0.);
        }
    }
}

// Same arithmetic as grid.asset_distance; gradient of the selected branch. `depth` is how far the point is inside the
// grid domain (INF for shapes), negative outside.
inline double leaf_distance(const Leaf& L, const double* x, double* g, double* depth = nullptr) {
    if (L.kind >= 0) {
        if (depth) *depth = INF;
        return primitive(L, x, g);
    }
    double c[3], off2 = 0, e[3], inner = INF;
    for (int i = 0; i < 3; i++) {
        c[i] = std::min(std::max(x[i], L.low[i]), L.high[i]);
        e[i] = x[i] - c[i];
        off2 += e[i] * e[i];
        inner = std::min(inner, std::min(x[i] - L.low[i], L.high[i] - x[i]));
    }
    double t[3], value = trilinear(L, c, g ? t : nullptr) - L.error, off = 0;
    if (depth) *depth = inner;
    if (off2 == 0) {
        if (g) for (int i = 0; i < 3; i++) g[i] = t[i];
        return value;
    }
    off = std::sqrt(off2);
    value -= off;
    double low2 = 0, u[3];
    for (int i = 0; i < 3; i++) {
        u[i] = std::max(std::max(L.slow[i] - x[i], x[i] - L.shigh[i]), 0.);
        low2 += u[i] * u[i];
    }
    double lower = std::sqrt(low2);
    if (lower > value) {
        if (g) for (int i = 0; i < 3; i++) g[i] = u[i] > 0 ? (x[i] < L.slow[i] ? -u[i] : u[i]) / lower : 0.;
        return lower;
    }
    if (g) for (int i = 0; i < 3; i++) g[i] = (e[i] == 0 ? t[i] : 0.) - e[i] / off;
    return value;
}

struct Atlas {
    vector<Leaf> leaves;
    double slack = 0;
};

// A lower bound, over every ball of radius r around centers within `rho` of x, of leaf_distance - r, where `value` is
// leaf_distance at x. In-domain the interpolant is within half a voxel diagonal of a 1-Lipschitz function; the
// extension outside the domain can change twice as fast.
inline double lower_bound(const Leaf& L, double value, double depth, double rho) {
    if (L.kind >= 0) return value - rho;
    return value - (depth >= rho ? rho : 2 * rho) - L.slack;
}

// ------------------------------------------------------------------------------ one problem ------------------------

struct Mapping {
    double p0[3], r0[9], md_low[6], md_span[6], cmd_low[3], cmd_span[3];
};

struct Geometry {
    const Atlas* atlas;
    int clusters, balls, elements, groups;
    const double *cluster_center, *cluster_radius, *ball, *radius, *center, *rotation;
    const int64_t *cluster_first, *cluster_count;
    const uint64_t* mask;                // groups each ball may touch
    const int *leaf, *group;
    double reach, bound_center[3], bound_radius;   // max |ball|; sphere around every ball with its radius

    void finish() {
        reach = 0;
        double c[3] = {0, 0, 0};
        for (int k = 0; k < clusters; k++) for (int i = 0; i < 3; i++) c[i] += cluster_center[3 * k + i] / std::max(1, clusters);
        for (int i = 0; i < 3; i++) bound_center[i] = c[i];
        bound_radius = 0;
        for (int k = 0; k < clusters; k++) {
            double d2 = 0;
            for (int i = 0; i < 3; i++) d2 += (cluster_center[3 * k + i] - c[i]) * (cluster_center[3 * k + i] - c[i]);
            bound_radius = std::max(bound_radius, std::sqrt(d2) + cluster_radius[k]);
        }
        for (int k = 0; k < balls; k++) reach = std::max(reach, std::sqrt(dot3(ball + 3 * k, ball + 3 * k)));
    }
};

struct Options {
    int knots, max_iterations, stall, history, line_search_steps, starts, rounds;
    double ell, beta, gradient_tolerance, relative_tolerance, step_limit, kappa, delta;
    bool pullback = false;
};

struct Chain {                           // the 17 poses of a state
    double w[H][3], u[H][3];             // step rotation vectors, Log of the state rotations
    double P[J][3], R[J][9];
};

struct Entry { int ball, element; double d; };

struct Work {
    const Geometry& geo;
    const Mapping& map;
    const Options& opt;
    int K, Q;
    vector<Chain> chain;                 // current path points
    vector<double> refP, refR;           // poses at which `entries` was collected
    vector<vector<Entry>> entries;       // [q*J+j]
    vector<double> allow;                // per (q,j): displacement of a ball for which its entries are complete, -1 if never collected
    long evaluations = 0, builds = 0, entry_queries = 0, cluster_queries = 0, sphere_queries = 0;
    double collect_seconds = 0, total_seconds = 0;
    vector<double> best;                 // [J][G]
    vector<Entry> witness;
    vector<double> phi, cov;             // per point; cov [Q][H][6]
    vector<int> order;                   // points along the path: knot, midpoint, knot, ...
    vector<double> last_local, last_low;

    Work(const Geometry& g, const Mapping& m, const Options& o)
        : geo(g), map(m), opt(o), K(o.knots), Q(2 * o.knots - 1), chain(2 * o.knots - 1), refP((2 * o.knots - 1) * J * 3),
          refR((2 * o.knots - 1) * J * 9), entries((size_t)(2 * o.knots - 1) * J), allow((size_t)(2 * o.knots - 1) * J, -1.), best(J * std::max(1, g.groups)), witness(J * std::max(1, g.groups)),
          phi(2 * o.knots - 1), cov((2 * o.knots - 1) * H * 6) {
        for (int i = 0; i < K; i++) {
            order.push_back(i);
            if (i + 1 < K) order.push_back(K + i);
        }
        last_local.resize(3 * (size_t)geo.clusters + 3);
        last_low.resize(geo.clusters + 1);
    }

    void poses(const double* x, Chain& c) const {
        const double* md_low = map.md_low;
        const double* md_span = map.md_span;
        double d[3], w[3], R[9];
        std::memcpy(c.P[0], map.p0, sizeof map.p0);
        std::memcpy(c.R[0], map.r0, sizeof map.r0);
        for (int h = 0; h < H; h++) {
            const double* s = x + C * h;
            so3_log(s + 3, c.u[h]);
            for (int i = 0; i < 3; i++) {
                d[i] = .05 * (md_low[i] + .5 * (s[i] + 1) * md_span[i]);
                w[i] = c.w[h][i] = .5 * (md_low[3 + i] + (c.u[h][i] - map.cmd_low[i]) / map.cmd_span[i] * md_span[3 + i]);
            }
            double norm = std::sqrt(dot3(w, w));
            if (norm > M_PI - 1e-9) {                     // principal geodesic of the step, as so3.log(so3.exp(d))
                double E[9];
                so3_exp(w, E);
                so3_log(E, w);
                for (int i = 0; i < 3; i++) c.w[h][i] = w[i];
            }
            for (int i = 0; i < 3; i++) {
                c.P[2 * h + 1][i] = c.P[2 * h][i] + .5 * d[i];
                c.P[2 * h + 2][i] = c.P[2 * h][i] + d[i];
            }
            double half[3] = {.5 * w[0], .5 * w[1], .5 * w[2]};
            so3_exp(half, R);
            mul(R, c.R[2 * h], c.R[2 * h + 1]);
            so3_exp(w, R);
            mul(R, c.R[2 * h], c.R[2 * h + 2]);
        }
    }

    // Collect every (pose, ball, element) with distance < cut at the current poses, for the (q,j) marked in `mask` (all if null).
    void collect(double cut, const vector<char>* mask = nullptr) {
        auto begin = std::chrono::steady_clock::now();
        builds++;
        const double gap = opt.delta * opt.kappa;
        const double room = std::max(1e-7, std::min(opt.delta, (cut - opt.ell) / opt.kappa));
        for (int q = 0; q < Q; q++)
            for (int j = 0; j < J; j++)
                if (!mask || (*mask)[q * J + j]) {
                    entries[(size_t)q * J + j].clear();
                    allow[(size_t)q * J + j] = room;
                    std::memcpy(&refP[(q * J + j) * 3], chain[q].P[j], sizeof chain[q].P[j]);
                    std::memcpy(&refR[(q * J + j) * 9], chain[q].R[j], sizeof chain[q].R[j]);
                }
        for (int j = 0; j < J; j++)
            for (int e = 0; e < geo.elements; e++) {
                const Leaf& L = geo.atlas->leaves[geo.leaf[e]];
                const uint64_t bit = 1ull << geo.group[e];
                std::fill(last_low.begin(), last_low.end(), -INF);
                for (int q : order) {
                    if (mask && !(*mask)[q * J + j]) continue;
                    const Chain& c = chain[q];
                    double M[9], t[3], x[3], local[3], depth;
                    mulT(geo.rotation + 9 * e, c.R[j], M);
                    double delta_p[3] = {c.P[j][0] - geo.center[3 * e], c.P[j][1] - geo.center[3 * e + 1], c.P[j][2] - geo.center[3 * e + 2]};
                    mtv(geo.rotation + 9 * e, delta_p, t);
                    // sphere around the whole moving set
                    mv(M, geo.bound_center, x);
                    for (int i = 0; i < 3; i++) local[i] = x[i] + t[i];
                    double* seen = last_local.data();
                    double& far = last_low[0];
                    double dl[3] = {local[0] - seen[0], local[1] - seen[1], local[2] - seen[2]};
                    if (far - std::sqrt(dot3(dl, dl)) * 2 < cut + 2 * L.slack) {
                        sphere_queries++;
                        // leaf_distance writes `depth`; evaluate it before lower_bound reads `depth`. As two arguments of one call the
                        // order would be unspecified (C++17), and `depth` could be read uninitialized or from the previous query.
                        const double sphere_value = leaf_distance(L, local, nullptr, &depth);
                        far = lower_bound(L, sphere_value, depth, geo.bound_radius);
                        std::memcpy(seen, local, sizeof local);
                        if (far >= cut) continue;
                    } else {
                        continue;
                    }
                    for (int k = 0; k < geo.clusters; k++) {
                        mv(M, geo.cluster_center + 3 * k, x);
                        for (int i = 0; i < 3; i++) local[i] = x[i] + t[i];
                        double* at = last_local.data() + 3 * (k + 1);
                        double* low = &last_low[k + 1];
                        double dc[3] = {local[0] - at[0], local[1] - at[1], local[2] - at[2]};
                        if (*low - std::sqrt(dot3(dc, dc)) * 2 >= cut + 2 * L.slack) continue;
                        cluster_queries++;
                        const double cluster_value = leaf_distance(L, local, nullptr, &depth);   // writes depth first, as above
                        double v = lower_bound(L, cluster_value, depth, geo.cluster_radius[k]);
                        *low = v;
                        std::memcpy(at, local, sizeof local);
                        if (v >= cut) continue;
                        for (int64_t b = geo.cluster_first[k]; b < geo.cluster_first[k] + geo.cluster_count[k]; b++) {
                            if (!(geo.mask[b] & bit)) continue;
                            mv(M, geo.ball + 3 * b, x);
                            for (int i = 0; i < 3; i++) local[i] = x[i] + t[i];
                            double s = leaf_distance(L, local, nullptr) - geo.radius[b];
                            entry_queries++;
                            if (s < cut) entries[(size_t)q * J + j].push_back({(int)b, e, s});
                        }
                    }
                }
            }
        // Drop entries that cannot be the nearest of their group while the path moves by less than `delta`.
        vector<double> low(geo.groups);
        for (int q = 0; q < Q; q++)
            for (int j = 0; j < J; j++) {
                if (mask && !(*mask)[q * J + j]) continue;
                auto& list = entries[(size_t)q * J + j];
                if (list.size() < 2) continue;
                std::fill(low.begin(), low.end(), INF);
                for (auto& en : list) low[geo.group[en.element]] = std::min(low[geo.group[en.element]], en.d);
                size_t m = 0;
                for (auto& en : list) if (en.d <= low[geo.group[en.element]] + 2 * gap) list[m++] = en;
                list.resize(m);
            }
        collect_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    }

    void invalidate() { std::fill(allow.begin(), allow.end(), -1.); }

    // Make the entries complete for the current poses: search again around the poses that moved too far.
    void refresh(double cut) {
        vector<char> mask((size_t)Q * J, 0);
        bool any = false;
        for (int q = 0; q < Q; q++)
            for (int j = 0; j < J; j++) {
                const size_t k = (size_t)q * J + j;
                const double* p = &refP[k * 3];
                const double* r = &refR[k * 9];
                double dp[3] = {chain[q].P[j][0] - p[0], chain[q].P[j][1] - p[1], chain[q].P[j][2] - p[2]};
                double trace = 0;
                for (int i = 0; i < 9; i++) trace += r[i] * chain[q].R[j][i];
                if (std::sqrt(dot3(dp, dp)) + geo.reach * std::sqrt(std::max(0., 3 - trace)) > allow[k]) { mask[k] = 1; any = true; }
            }
        if (any) collect(cut, &mask);
    }

    // Phi is the sum of the soft barriers. Optionally keep each graph feature F=barrier/2,
    // or pull its supplied adjoint back to the action state instead of differentiating Phi.
    double phi_point(int q, double* out, double* features = nullptr, const double* adjoints = nullptr) {
        const Chain& c = chain[q];
        const int G = geo.groups;
        std::fill(best.begin(), best.end(), INF);
        for (int j = 0; j < J; j++) {
            auto& list = entries[(size_t)q * J + j];
            int last = -1;
            double M[9], t[3];
            for (size_t n = 0; n < list.size(); n++) {
                const Entry& en = list[n];
                const int e = en.element;
                if (e != last) {
                    last = e;
                    mulT(geo.rotation + 9 * e, c.R[j], M);
                    double dp[3] = {c.P[j][0] - geo.center[3 * e], c.P[j][1] - geo.center[3 * e + 1], c.P[j][2] - geo.center[3 * e + 2]};
                    mtv(geo.rotation + 9 * e, dp, t);
                }
                const double* b = geo.ball + 3 * en.ball;
                double x[3] = {M[0] * b[0] + M[1] * b[1] + M[2] * b[2] + t[0], M[3] * b[0] + M[4] * b[1] + M[5] * b[2] + t[1],
                               M[6] * b[0] + M[7] * b[1] + M[8] * b[2] + t[2]};
                double s = leaf_distance(geo.atlas->leaves[geo.leaf[e]], x, nullptr) - geo.radius[en.ball];
                double* slot = &best[j * G + geo.group[e]];
                if (s < *slot) { *slot = s; witness[j * G + geo.group[e]] = en; }
            }
        }
        double total = 0, force[J][3] = {{0}}, torque[J][3] = {{0}};
        bool any = false;
        for (int h = 0; h < H; h++)
            for (int g = 0; g < G; g++) {
                int at = 2 * h;
                for (int j = 2 * h + 1; j <= 2 * h + 2; j++) if (best[j * G + g] < best[at * G + g]) at = j;
                double d = best[at * G + g];
                if (d >= opt.ell) continue;
                double z = (opt.ell - d) / opt.ell;
                total += z * z;
                int feature = h * G + g;
                if (features) features[feature] = 0.5 * z * z;
                if (!out || (adjoints && adjoints[feature] == 0.)) continue;
                any = true;
                const Entry& en = witness[at * G + g];
                const int e = en.element;
                double local[3], dp[3] = {c.P[at][0] - geo.center[3 * e], c.P[at][1] - geo.center[3 * e + 1], c.P[at][2] - geo.center[3 * e + 2]}, lever[3], unit[3], n[3];
                mv(c.R[at], geo.ball + 3 * en.ball, lever);                       // world offset of the ball from the pose
                for (int i = 0; i < 3; i++) dp[i] += lever[i];
                mtv(geo.rotation + 9 * e, dp, local);
                leaf_distance(geo.atlas->leaves[geo.leaf[e]], local, unit);
                mv(geo.rotation + 9 * e, unit, n);
                double slope = -2 * z / opt.ell;
                if (adjoints) slope *= 0.5 * adjoints[feature];
                double f[3] = {slope * n[0], slope * n[1], slope * n[2]}, tq[3];
                cross3(lever, f, tq);
                for (int i = 0; i < 3; i++) { force[at][i] += f[i]; torque[at][i] += tq[i]; }
            }
        if (out) {
            std::fill(out, out + H * 6, 0.);
            if (any) pull_back(c, force, torque, out);
        }
        return total;
    }

    // Forces and torques (world, left) on the poses -> covector on the body tangents of the state rotations/positions.
    void pull_back(const Chain& c, double (*force)[3], double (*torque)[3], double* out) const {
        double after[3] = {0, 0, 0}, spin[3] = {0, 0, 0};       // force on / torque of everything behind step h
        for (int h = H - 1; h >= 0; h--) {
            double F[3], T[3], Gw[3], Gd[3], a[3], b[3], hw[3], mw[3];
            for (int i = 0; i < 3; i++) {
                F[i] = after[i] + force[2 * h + 2][i];
                T[i] = spin[i] + torque[2 * h + 2][i];
                Gd[i] = F[i] + .5 * force[2 * h + 1][i];
                hw[i] = c.w[h][i];
                mw[i] = .5 * c.w[h][i];
            }
            Jac jw = jacobian(hw), jm = jacobian(mw);
            apply(hw, -jw.a, jw.b, T, a);                        // J_l^T = J_r
            apply(mw, -jm.a, jm.b, torque[2 * h + 1], b);
            for (int i = 0; i < 3; i++) Gw[i] = a[i] + .5 * b[i];
            // covector on the state
            double gu[3], gv[3], dw[3];
            for (int i = 0; i < 3; i++) dw[i] = .5 * map.md_span[3 + i] / map.cmd_span[i];
            for (int i = 0; i < 3; i++) gu[i] = dw[i] * Gw[i];
            Jac ju = jacobian(c.u[h]);
            jl_inv(c.u[h], ju, gu, gv);                          // J_r^{-T} = J_l^{-1}
            for (int i = 0; i < 3; i++) { out[6 * h + i] = .025 * map.md_span[i] * Gd[i]; out[6 * h + 3 + i] = gv[i]; }
            // torque on the rotation at the start of the step
            double m1[3], m2[3];
            // exp(w)^T T = R_{2h} R_{2h+2}^T T ; exp(w/2)^T tau = R_{2h} R_{2h+1}^T tau
            mtv(c.R[2 * h + 2], T, m1); mv(c.R[2 * h], m1, m1);
            mtv(c.R[2 * h + 1], torque[2 * h + 1], m2); mv(c.R[2 * h], m2, m2);
            for (int i = 0; i < 3; i++) { spin[i] = m1[i] + m2[i]; after[i] = F[i] + force[2 * h + 1][i]; }
        }
    }

    // Integral of squared feature velocity for quadratic interpolation through the
    // same end/midpoint samples as the base solver. Keep features separate by step
    // and obstacle. cov receives derivatives of the full, time-scaled extra energy.
    double pullback_intervals(bool gradient) {
        const int count = H * geo.groups, stride = std::max(count, 1);
        vector<double> features((size_t)Q * stride, 0.);
        vector<double> adjoints(gradient ? features.size() : 0, 0.);
        for (int q = 0; q < Q; q++) phi[q] = phi_point(q, nullptr, &features[(size_t)q * stride]);
        double sum = 0.;
        for (int i = 0; i < K - 1; i++) {
            for (int j = 0; j < count; j++) {
                size_t left = (size_t)i * stride + j, mid = (size_t)(K + i) * stride + j, right = left + stride;
                double change = features[right] - features[left];
                double curvature = features[left] + features[right] - 2 * features[mid];
                sum += change * change + (4. / 3.) * curvature * curvature;
                if (gradient) {
                    double scale = opt.beta * (K - 1);
                    adjoints[left] += scale * ((4. / 3.) * curvature - change);
                    adjoints[mid] -= scale * (8. / 3.) * curvature;
                    adjoints[right] += scale * ((4. / 3.) * curvature + change);
                }
            }
        }
        if (gradient) {
            for (int q = 1; q < Q; q++) {
                if (q != K - 1) phi_point(q, &cov[(size_t)q * H * 6], nullptr, &adjoints[(size_t)q * stride]);
            }
        }
        return opt.beta * sum;
    }

    // E*(7H) at knots x [K][H][13]; optionally the gradient [K-2][H][7] on the inner knots' body tangents and wbar [K-1].
    double energy(const double* x, double* grad, double* wbar, double cut_collect) {
        evaluations++;
        const int n = K - 1;
        vector<double> delta((size_t)n * H * 7), S(n, 0.), mids((size_t)n * H * C);
        for (int i = 0; i < n; i++)
            for (int h = 0; h < H; h++) {
                const double *a = x + (i * H + h) * C, *b = x + ((i + 1) * H + h) * C;
                double* d = &delta[(i * H + h) * 7];
                double* m = &mids[(i * H + h) * C];
                double R[9], hw[3];
                for (int k = 0; k < 3; k++) d[k] = b[k] - a[k];
                mulT(a + 3, b + 3, R);
                so3_log(R, d + 3);
                d[6] = b[12] - a[12];
                for (int k = 0; k < 7; k++) S[i] += d[k] * d[k];
                for (int k = 0; k < 3; k++) { m[k] = a[k] + .5 * d[k]; hw[k] = .5 * d[3 + k]; }
                so3_exp(hw, R);
                mul(a + 3, R, m + 3);
                m[12] = a[12] + .5 * d[6];
            }
        for (int q = 0; q < Q; q++) poses(q < K ? x + q * H * C : &mids[(q - K) * H * C], chain[q]);
        refresh(cut_collect);
        double value = 0;
        vector<double> bar(n, 1.);
        if (opt.pullback) {
            value = pullback_intervals(grad != nullptr);
        } else {
            for (int q = 0; q < Q; q++) phi[q] = phi_point(q, grad && q > 0 && q != K - 1 ? &cov[q * H * 6] : nullptr);
            for (int i = 0; i < n; i++) bar[i] = (6 + opt.beta * (phi[i] + phi[i + 1] + 4 * phi[K + i])) / 6;
        }
        for (int i = 0; i < n; i++) value += bar[i] * S[i];
        value *= .5 * n;
        if (wbar) std::copy(bar.begin(), bar.end(), wbar);
        if (!grad) return value;
        const int inner = K - 2;
        std::fill(grad, grad + (size_t)inner * D, 0.);
        for (int i = 1; i <= inner; i++)
            for (int h = 0; h < H; h++) {
                double* g = grad + ((i - 1) * H + h) * 7;
                const double *d0 = &delta[((i - 1) * H + h) * 7], *d1 = &delta[(i * H + h) * 7];
                for (int k = 0; k < 7; k++) g[k] = n * (bar[i - 1] * d0[k] - bar[i] * d1[k]);
                double weight = opt.pullback ? 1. : opt.beta * n / 12. * (S[i - 1] + S[i]);
                const double* cv = &cov[(i * H + h) * 6];
                for (int k = 0; k < 6; k++) g[k] += weight * cv[k];
            }
        for (int i = 0; i < n; i++) {                                 // midpoints: pull the covector to both ends
            double weight = opt.pullback ? 1. : opt.beta * n / 3. * S[i];
            for (int h = 0; h < H; h++) {
                const double* cv = &cov[((K + i) * H + h) * 6];
                bool left = i >= 1, right = i + 1 <= inner;
                if (!left && !right) continue;
                const double* dw = &delta[(i * H + h) * 7 + 3];
                double half[3] = {.5 * dw[0], .5 * dw[1], .5 * dw[2]}, r0[3], r1[3], rv[3], tmp[3];
                Jac jh = jacobian(half), jd = jacobian(dw);
                jl(half, jh, cv + 3, tmp);                            // J_l(d/2) F = J_r(d/2)^T F
                if (left) {
                    double turned[3], E[9];
                    so3_exp(half, E);
                    mv(E, cv + 3, turned);                            // exp(d/2) F
                    jr_inv(dw, jd, tmp, rv);                          // J_l^{-T} = J_r^{-1}
                    for (int k = 0; k < 3; k++) r0[k] = turned[k] - .5 * rv[k];
                    double* g = grad + ((i - 1) * H + h) * 7;
                    for (int k = 0; k < 3; k++) { g[k] += weight * .5 * cv[k]; g[3 + k] += weight * r0[k]; }
                }
                if (right) {
                    jl_inv(dw, jd, tmp, rv);                          // J_r^{-T} = J_l^{-1}
                    for (int k = 0; k < 3; k++) r1[k] = .5 * rv[k];
                    double* g = grad + (i * H + h) * 7;
                    for (int k = 0; k < 3; k++) { g[k] += weight * .5 * cv[k]; g[3 + k] += weight * r1[k]; }
                }
            }
        }
        return value;
    }
};


// ------------------------------------------------------------------------------ retraction helpers -----------------

void exp_state(const double* x, const double* v, double scale, double* o) {
    double w[3] = {scale * v[3], scale * v[4], scale * v[5]}, E[9];
    for (int k = 0; k < 3; k++) o[k] = x[k] + scale * v[k];
    so3_exp(w, E);
    mul(x + 3, E, o + 3);
    o[12] = x[12] + scale * v[6];
}

void log_state(const double* x, const double* y, double* v) {
    double R[9];
    for (int k = 0; k < 3; k++) v[k] = y[k] - x[k];
    mulT(x + 3, y + 3, R);
    so3_log(R, v + 3);
    v[6] = y[12] - x[12];
}

// x [K][H][13] along the product geodesic from a to b, endpoints copied exactly.
void straight_path(const double* a, const double* b, int K, double* x) {
    for (int k = 0; k < K; k++)
        for (int h = 0; h < H; h++) {
            double v[7];
            log_state(a + h * C, b + h * C, v);
            const double t = (double)k / (K - 1);
            double* o = x + (k * H + h) * C;
            exp_state(a + h * C, v, t, o);
            if (k == 0) std::memcpy(o, a + h * C, C * sizeof(double));
            if (k == K - 1) std::memcpy(o, b + h * C, C * sizeof(double));
        }
}

// T z = r for every column of r [inner][D]; T is the tridiagonal path Laplacian of wbar (precondition() of fast.py).
void precondition(const double* r, const double* wbar, int inner, double* z) {
    vector<double> c(inner), d((size_t)inner * D);
    for (int i = 0; i < inner; i++) {
        double diag = wbar[i] + wbar[i + 1];
        double pivot = diag - (i ? (-wbar[i]) * c[i - 1] : 0.);
        c[i] = -wbar[i + 1] / pivot;
        for (int k = 0; k < D; k++) d[(size_t)i * D + k] = (r[(size_t)i * D + k] - (i ? -wbar[i] * d[(size_t)(i - 1) * D + k] : 0.)) / pivot;
    }
    for (int i = inner - 1; i >= 0; i--)
        for (int k = 0; k < D; k++) z[(size_t)i * D + k] = d[(size_t)i * D + k] - (i + 1 < inner ? c[i] * z[(size_t)(i + 1) * D + k] : 0.);
    const double scale = 1. / (inner + 1);                 // 1/(K-1)
    for (size_t k = 0; k < (size_t)inner * D; k++) z[k] *= scale;
}

struct Result {
    vector<double> x;
    double energy = INF, gradient = INF;                    // E*(7H)
    int iterations = 0, status = 4;
    bool finite = false;
};

// Preconditioned Riemannian L-BFGS with Armijo backtracking (optimize() of fast.py), one path, endpoints fixed.
Result optimize(Work& work, const vector<double>& start, double cut) {
    const Options& opt = work.opt;
    const int K = opt.knots, inner = K - 2;
    const size_t n = (size_t)inner * D;
    Result out;
    vector<double> x = start, g(n), wbar(K - 1), direction(n), q(n), z(n), gt(n), wt(K - 1), trial = x;
    double energy = work.energy(x.data(), g.data(), wbar.data(), cut);
    auto finite = [](double e, const vector<double>& v) {
        if (!std::isfinite(e)) return false;
        for (double a : v) if (!std::isfinite(a)) return false;
        return true;
    };
    auto inf_norm = [](const vector<double>& v) { double m = 0; for (double a : v) m = std::max(m, std::fabs(a)); return m; };
    auto dot = [](const vector<double>& a, const vector<double>& b) { double s = 0; for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i]; return s; };
    auto norm = [&](const vector<double>& v) { return std::sqrt(dot(v, v)); };
    auto retract = [&](double scale, const vector<double>& base_x, vector<double>& y) {
        for (int i = 0; i < inner; i++)
            for (int h = 0; h < H; h++)
                exp_state(&base_x[(size_t)((i + 1) * H + h) * C], &direction[(size_t)(i * H + h) * 7], scale, &y[(size_t)((i + 1) * H + h) * C]);
    };
    out.finite = finite(energy, g);
    out.x = x;
    if (!out.finite) return out;
    int small = 0;
    struct Pair { vector<double> s, y; double rho; };
    vector<Pair> history;
    out.status = 3;
    double gmax = inf_norm(g);
    if (gmax <= opt.gradient_tolerance) out.status = 0;
    while (out.status == 3 && out.iterations < opt.max_iterations) {
        // two-loop recursion
        q = g;
        vector<double> alpha(history.size());
        for (int m = (int)history.size() - 1; m >= 0; m--) {
            alpha[m] = history[m].rho * dot(history[m].s, q);
            for (size_t k = 0; k < n; k++) q[k] -= alpha[m] * history[m].y[k];
        }
        precondition(q.data(), wbar.data(), inner, direction.data());
        if (!history.empty()) {
            const Pair& last = history.back();
            vector<double> by(n);
            precondition(last.y.data(), wbar.data(), inner, by.data());
            double sy = dot(last.s, last.y), yby = std::max(dot(last.y, by), 1e-24);
            double scale = last.rho > 0 ? std::min(std::max(sy / yby, .05), 20.) : 1.;
            for (double& v : direction) v *= scale;
        }
        for (size_t m = 0; m < history.size(); m++) {
            double b = history[m].rho * dot(history[m].y, direction);
            for (size_t k = 0; k < n; k++) direction[k] += history[m].s[k] * (alpha[m] - b);
        }
        for (double& v : direction) v = -v;
        double descent = dot(direction, g);
        bool wrong = !(descent < 0) || !finite(descent, direction);
        if (wrong) {
            precondition(g.data(), wbar.data(), inner, direction.data());
            for (double& v : direction) v = -v;
        }
        double dn = norm(direction);
        double limit = opt.step_limit / std::max(dn, opt.step_limit);
        for (double& v : direction) v *= limit;
        descent = dot(direction, g);
        // line search
        double scale = 1, high = INF, et = 0;
        bool reached = false;
        for (int ls = 0; ls < opt.line_search_steps; ls++) {
            retract(scale, x, trial);
            et = work.energy(trial.data(), gt.data(), wt.data(), cut);
            if (finite(et, gt) && et <= energy + 1e-4 * scale * descent) { reached = true; break; }
            high = scale;
            scale = .5 * high;
        }
        out.iterations++;
        if (!reached) { out.status = 2; break; }
        // transport the step, gradient change and history to the new point
        vector<double> step(n), turn((size_t)inner * H * 9);
        for (int i = 0; i < inner; i++)
            for (int h = 0; h < H; h++) {
                double* s = &step[(size_t)(i * H + h) * 7];
                log_state(&x[(size_t)((i + 1) * H + h) * C], &trial[(size_t)((i + 1) * H + h) * C], s);
                double hw[3] = {-.5 * s[3], -.5 * s[4], -.5 * s[5]};
                so3_exp(hw, &turn[(size_t)(i * H + h) * 9]);
            }
        auto transport = [&](vector<double>& v) {
            for (int i = 0; i < inner; i++)
                for (int h = 0; h < H; h++) {
                    double* p = &v[(size_t)(i * H + h) * 7 + 3];
                    mv(&turn[(size_t)(i * H + h) * 9], p, p);
                }
        };
        vector<double> s_new = step, old_g = g, y_new(n);
        transport(s_new);
        transport(old_g);
        for (size_t k = 0; k < n; k++) y_new[k] = gt[k] - old_g[k];
        for (auto& pair : history) { transport(pair.s); transport(pair.y); }
        double sy = dot(s_new, y_new), usable = sy > 1e-12 * norm(s_new) * norm(y_new);
        history.push_back({s_new, y_new, usable ? 1 / std::max(sy, 1e-30) : 0.});
        if ((int)history.size() > opt.history) history.erase(history.begin());
        double old_energy = energy;
        x = trial; g = gt; wbar = wt; energy = et;
        gmax = inf_norm(g);
        if (std::fabs(old_energy - energy) <= opt.relative_tolerance * std::max(std::fabs(old_energy), 1e-9)) small++;
        else small = 0;
        if (gmax <= opt.gradient_tolerance) out.status = 0;
        else if (small >= opt.stall) out.status = 1;
    }
    out.x = x;
    out.energy = energy;
    out.gradient = gmax;
    return out;
}

struct Info { double affected, gap, straight_energy, energy, gradient, iterations, evaluations, status, winner, rounds, unverified, builds, queries, clusters, spheres, collect; };

// Geodesic for one endpoint pair [H][13]; x [K][H][13].
void solve_pair(const Geometry& geo, const Mapping& map, const Options& opt, const double* a0, const double* a1, double* out_x, Info& info) {
    const int K = opt.knots, inner = K - 2;
    const double seven_h = 7. * H;
    Work work(geo, map, opt);
    const double optimize_cut = opt.ell + opt.kappa * opt.delta;
    vector<double> line((size_t)K * H * C);
    straight_path(a0, a1, K, line.data());
    std::memcpy(out_x, line.data(), line.size() * sizeof(double));
    info = Info{};
    double straight = 0;
    for (int i = 0; i + 1 < K; i++)
        for (int h = 0; h < H; h++) {
            double v[7];
            log_state(&line[(size_t)(i * H + h) * C], &line[(size_t)((i + 1) * H + h) * C], v);
            for (double u : v) straight += u * u;
        }
    straight *= .5 * (K - 1) / seven_h;                 // E of the straight path without obstacles
    info.energy = info.straight_energy = straight;
    info.gap = INF;
    // Poses of the quadrature points of the straight path, then every entry below the barrier radius.
    work.energy(line.data(), nullptr, nullptr, opt.ell);       // populate the straight path's geometry candidates
    const double straight_full = work.energy(line.data(), nullptr, nullptr, opt.ell) / seven_h;
    double gap = INF;
    for (auto& list : work.entries) for (auto& e : list) gap = std::min(gap, e.d);
    info.gap = gap;
    if (!(gap < opt.ell)) return;
    info.affected = 1;
    info.straight_energy = straight_full;
    vector<vector<double>> starts = {line};
    if (opt.starts > 1) {                                // bent start: away from the barrier at every knot
        vector<double> bent = line;
        for (int k = 1; k < K - 1; k++) {
            vector<double> cov(6 * H);
            work.phi_point(k, cov.data());
            double n2 = 0;
            for (double v : cov) n2 += v * v;
            double length = std::sqrt(n2), amplitude = 2 * std::sin(M_PI * k / (K - 1));
            for (int h = 0; h < H; h++) {
                double v[7] = {0, 0, 0, 0, 0, 0, 0};
                for (int i = 0; i < 6; i++) v[i] = -cov[6 * h + i] / std::max(length, 1e-12);
                exp_state(&line[(size_t)(k * H + h) * C], v, amplitude, &bent[(size_t)(k * H + h) * C]);
            }
        }
        starts.push_back(bent);
    }
    double best = INF;
    vector<double> best_x;
    for (size_t s = 0; s < starts.size(); s++) {
        vector<double> x = starts[s];
        Result r;
        double full = INF;
        int round = 0;
        bool bad = true;
        for (; round < opt.rounds && bad; round++) {
            r = optimize(work, x, optimize_cut);
            if (!r.finite) break;
            // Energy of the final path on a fresh collection at the barrier radius: nothing may have been missed.
            work.invalidate();
            full = work.energy(r.x.data(), nullptr, nullptr, opt.ell);
            work.invalidate();
            bad = std::fabs(full - r.energy) > 1e-7 * std::max(1., std::fabs(full));
            x = r.x;
            if (bad) { r.energy = full; }
        }
        if (!r.finite) { info.status = 4; continue; }
        info.iterations += r.iterations;
        info.evaluations = (double)work.evaluations;
        if (bad) info.unverified += 1;
        if (full < best) {
            best = full;
            best_x = r.x;
            info.energy = full / seven_h;
            info.gradient = r.gradient;
            info.status = r.status;
            info.winner = (double)s;
            info.rounds = round;
        }
    }
    if (best < INF) std::memcpy(out_x, best_x.data(), best_x.size() * sizeof(double));
    info.builds = (double)work.builds;
    info.queries = (double)work.entry_queries;
    info.clusters = (double)work.cluster_queries;
    info.spheres = (double)work.sphere_queries;
    info.collect = work.collect_seconds;
    (void)inner;
}

}  // namespace

// ------------------------------------------------------------------------------ C interface ------------------------

namespace {
void fill_geometry(Geometry& g, const Atlas* atlas, int groups, int clusters, const double* cc, const double* cr, const int64_t* cf, const int64_t* cn,
                   int balls, const double* ball, const double* radius, const uint64_t* mask,
                   int elements, const int* leaf, const int* group, const double* center, const double* rotation) {
    g.atlas = atlas; g.groups = groups;
    g.clusters = clusters; g.cluster_center = cc; g.cluster_radius = cr; g.cluster_first = cf; g.cluster_count = cn;
    g.balls = balls; g.ball = ball; g.radius = radius; g.mask = mask;
    g.elements = elements; g.leaf = leaf; g.group = group; g.center = center; g.rotation = rotation;
    g.finish();
}
Mapping read_mapping(const double* m) {
    Mapping o;
    std::memcpy(o.p0, m, 3 * sizeof(double)); std::memcpy(o.r0, m + 3, 9 * sizeof(double));
    std::memcpy(o.md_low, m + 12, 6 * sizeof(double)); std::memcpy(o.md_span, m + 18, 6 * sizeof(double));
    std::memcpy(o.cmd_low, m + 24, 3 * sizeof(double)); std::memcpy(o.cmd_span, m + 27, 3 * sizeof(double));
    return o;
}
Options read_options(const double* v) {
    Options o;
    o.knots = (int)v[0]; o.max_iterations = (int)v[1]; o.stall = (int)v[2]; o.history = (int)v[3]; o.line_search_steps = (int)v[4];
    o.starts = (int)v[5]; o.rounds = (int)v[6];
    o.ell = v[7]; o.beta = v[8]; o.gradient_tolerance = v[9]; o.relative_tolerance = v[10]; o.step_limit = v[11]; o.kappa = v[12]; o.delta = v[13];
    return o;
}
}  // namespace

extern "C" {

// Leaves: kind -1 is a grid. values[i] points to nx*ny*nz float32 values in [z][y][x] order (nullptr for a shape).
void* ag_atlas(int count, const int* kind, const double* size, const double* low, const double* high, const double* shape_low, const double* shape_high,
               const double* error, const int* dims, const float* const* values) {
    Atlas* atlas = new Atlas;
    atlas->leaves.resize(count);
    for (int i = 0; i < count; i++) {
        Leaf& L = atlas->leaves[i];
        L.kind = kind[i]; L.error = error[i]; L.values = values[i]; L.slack = 0;
        double diagonal = 0;
        for (int k = 0; k < 3; k++) {
            L.size[k] = size[3 * i + k]; L.low[k] = low[3 * i + k]; L.high[k] = high[3 * i + k];
            L.slow[k] = shape_low[3 * i + k]; L.shigh[k] = shape_high[3 * i + k];
            L.n[k] = dims[3 * i + k];
            double cell = (L.high[k] - L.low[k]) / std::max(1, L.n[k] - 1);
            L.scale[k] = L.kind >= 0 ? 0 : (L.n[k] - 1) / (L.high[k] - L.low[k]);
            diagonal += cell * cell;
        }
        if (L.kind < 0) L.slack = std::sqrt(diagonal);
        atlas->slack = std::max(atlas->slack, L.slack);
    }
    return atlas;
}

void ag_free(void* atlas) { delete static_cast<Atlas*>(atlas); }

// Distances of one leaf at points [n][3] (tests).
void ag_leaf_distance(const void* atlas, int leaf, int n, const double* x, double* value, double* gradient) {
    const Leaf& L = static_cast<const Atlas*>(atlas)->leaves[leaf];
    for (int i = 0; i < n; i++) value[i] = leaf_distance(L, x + 3 * i, gradient ? gradient + 3 * i : nullptr);
}

#define AG_GEOMETRY int groups, int clusters, const double* cluster_center, const double* cluster_radius, const int64_t* cluster_first, \
    const int64_t* cluster_count, int balls, const double* ball, const double* radius, const uint64_t* mask, int elements, const int* leaf, \
    const int* group, const double* center, const double* rotation
#define AG_PASS groups, clusters, cluster_center, cluster_radius, cluster_first, cluster_count, balls, ball, radius, mask, elements, leaf, group, center, rotation

// E*(7H) (not divided), the gradient on inner knots [K-2][H][7] and wbar [K-1] of a path [K][H][13]. `phi`, if given,
// receives Phi at the 2K-1 quadrature points (knots first).
static int path_energy(bool pullback, const void* atlas, AG_GEOMETRY, const double* mapping, const double* options,
                       const double* path, double* energy, double* gradient, double* wbar, double* phi) {
    Geometry g;
    fill_geometry(g, static_cast<const Atlas*>(atlas), AG_PASS);
    Mapping m = read_mapping(mapping);
    Options o = read_options(options);
    o.pullback = pullback;
    Work work(g, m, o);
    *energy = work.energy(path, gradient, wbar, o.ell + o.kappa * o.delta);
    if (phi) std::copy(work.phi.begin(), work.phi.end(), phi);
    return 0;
}

int ag_energy(const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, const double* path, double* energy, double* gradient,
              double* wbar, double* phi) {
    return path_energy(false, atlas, AG_PASS, mapping, options, path, energy, gradient, wbar, phi);
}

int ag_pullback_energy(const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, const double* path, double* energy,
                       double* gradient, double* wbar, double* phi) {
    return path_energy(true, atlas, AG_PASS, mapping, options, path, energy, gradient, wbar, phi);
}

// min distance per (point, step, group) below the cutoff (else inf) for points [Q][H][13] with their own collection.
int ag_distances(const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, int points, const double* states, double cutoff, double* out) {
    Geometry g;
    fill_geometry(g, static_cast<const Atlas*>(atlas), AG_PASS);
    Mapping m = read_mapping(mapping);
    Options o = read_options(options);
    o.knots = points;                       // enough room: 2*points-1 >= points
    Work work(g, m, o);
    for (int q = 0; q < points; q++) work.poses(states + (size_t)q * H * C, work.chain[q]);
    for (int q = points; q < work.Q; q++) work.chain[q] = work.chain[0];
    work.collect(cutoff);
    const int G = g.groups;
    for (int q = 0; q < points; q++) {
        work.phi_point(q, nullptr);
        for (int h = 0; h < H; h++)
            for (int k = 0; k < G; k++) {
                double low = INF;
                for (int j = 2 * h; j <= 2 * h + 2; j++) low = std::min(low, work.best[j * G + k]);
                out[((size_t)q * H + h) * G + k] = low < cutoff ? low : INF;
            }
    }
    return 0;
}

// M problems (endpoints a0, a1 [M][H][13]) sharing one geometry and mapping; x [M][K][H][13], info [M][13].
static int solve_rows(bool pullback, const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, int count,
                      const double* a0, const double* a1, double* out, double* info) {
    Geometry g;
    fill_geometry(g, static_cast<const Atlas*>(atlas), AG_PASS);
    Mapping m = read_mapping(mapping);
    Options o = read_options(options);
    o.pullback = pullback;
    for (int k = 0; k < count; k++) {
        Info r;
        solve_pair(g, m, o, a0 + (size_t)k * H * C, a1 + (size_t)k * H * C, out + (size_t)k * o.knots * H * C, r);
        double* p = info + 16 * (size_t)k;
        p[0] = r.affected; p[1] = r.gap; p[2] = r.straight_energy; p[3] = r.energy; p[4] = r.gradient; p[5] = r.iterations; p[6] = r.evaluations;
        p[7] = r.status; p[8] = r.winner; p[9] = r.rounds; p[10] = r.unverified; p[11] = r.builds; p[12] = r.queries;
        p[13] = r.clusters; p[14] = r.spheres; p[15] = r.collect;
    }
    return 0;
}

int ag_solve(const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, int count,
             const double* a0, const double* a1, double* out, double* info) {
    return solve_rows(false, atlas, AG_PASS, mapping, options, count, a0, a1, out, info);
}

int ag_pullback_solve(const void* atlas, AG_GEOMETRY, const double* mapping, const double* options, int count,
                      const double* a0, const double* a1, double* out, double* info) {
    return solve_rows(true, atlas, AG_PASS, mapping, options, count, a0, a1, out, info);
}

}  // extern "C"
