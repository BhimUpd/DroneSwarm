"""
orca.py: 3D Optimal Reciprocal Collision Avoidance (ORCA) safety layer.

Takes each drone's desired velocity and returns the closest velocity that
avoids collisions with its neighbours over the next `time_horizon` seconds.
Follows RVO2-3D (van den Berg et al.): one half-space constraint per
neighbour, then a small 3D linear program (incremental / Seidel style) per drone.

Plugs into the simulator's safety-filter hook:

    from sim.swarm_env import SwarmEnv
    from sim.orca import ORCA3D
    env = SwarmEnv(n_agents=100, extent=50, safety_filter=ORCA3D(v_max=5.0))

Baselines from the paper (Sec. IV-C):
    ORCA-Only        Hungarian assignment + scripted fly-to-target + ORCA
    Rand + ORCA      random assignment    + scripted fly-to-target + ORCA

Usage:
    python sim/orca.py --stress                                   # 200 drones, two crossing tests
    python sim/orca.py --data data/smoke/test.npz --extent 50 --episodes 8
    python sim/orca.py --data data/smoke/test.npz --extent 50 --assignment random
    python sim/orca.py --data data/smoke/test.npz --extent 50 --no_orca   # same without ORCA

Notes / simplifications:
  * Every drone is a sphere of radius `radius` (default 0.95 m: two of them touch at 1.9 m,
    a 0.4 m margin over the 1.5 m collision distance; must stay below half the 2 m launch-grid spacing).
  * ORCA assumes velocities change instantly; the simulator limits acceleration, so the
    margin matters.
  * If the constraints for a drone are infeasible (very dense crowd), we fall back to
    the velocity with the smallest maximum constraint violation (bisection, as in RVO2-3D).
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

try:
    from numba import njit
except ImportError:                                    # works without numba, just much slower
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EPS = 1e-9


# --------------------------------------------------------------------------- numba kernels
@njit(cache=True)
def _make_plane(rp, rv, comb_r, horizon, contact_t, va):
    """ORCA half-space for one neighbour. Allowed velocities: (v - point) . normal >= 0."""
    dist_sq = rp[0] * rp[0] + rp[1] * rp[1] + rp[2] * rp[2]
    comb_sq = comb_r * comb_r
    dist = np.sqrt(dist_sq)
    away = -rp / max(dist, 1e-12)                       # fallback direction: away from neighbour
    if dist_sq > comb_sq:
        w = rv - rp / horizon
        w_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        dp = w[0] * rp[0] + w[1] * rp[1] + w[2] * rp[2]
        if dp < 0.0 and dp * dp > comb_sq * w_sq:       # project on the cut-off sphere
            w_len = np.sqrt(w_sq)
            unit = w / w_len if w_len > 1e-12 else away
            u = (comb_r / horizon - w_len) * unit
        else:                                            # project on the cone
            a = dist_sq
            b = rp[0] * rv[0] + rp[1] * rv[1] + rp[2] * rv[2]
            cx = rp[1] * rv[2] - rp[2] * rv[1]
            cy = rp[2] * rv[0] - rp[0] * rv[2]
            cz = rp[0] * rv[1] - rp[1] * rv[0]
            c = (rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]) - (cx * cx + cy * cy + cz * cz) / (dist_sq - comb_sq)
            t = (b + np.sqrt(max(b * b - a * c, 0.0))) / a
            ww = rv - t * rp
            ww_len = np.sqrt(ww[0] * ww[0] + ww[1] * ww[1] + ww[2] * ww[2])
            unit = ww / ww_len if ww_len > 1e-12 else away
            u = (comb_r * t - ww_len) * unit
    else:                                                # already overlapping: push apart within contact_t
        inv = 1.0 / contact_t
        w = rv - inv * rp
        w_len = np.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
        unit = w / w_len if w_len > 1e-12 else away
        u = (comb_r * inv - w_len) * unit
    return va + 0.5 * u, unit


@njit(cache=True)
def _solve_on_plane(i, P, N, pref, R, out):
    """Closest-to-pref velocity lying ON plane i, inside the speed sphere, satisfying planes 0..i-1."""
    ni = N[i]
    si = ni[0] * P[i, 0] + ni[1] * P[i, 1] + ni[2] * P[i, 2]
    dist = pref[0] * ni[0] + pref[1] * ni[1] + pref[2] * ni[2] - si
    q0 = pref - dist * ni                                # unconstrained optimum on the plane (kept fixed)
    q = q0.copy()
    c = si * ni                                          # plane point closest to the origin
    rr2 = R * R - si * si
    if rr2 < 0.0:
        return False
    rr = np.sqrt(rr2)
    d = q - c
    dl = np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if dl > rr:
        q = c + d * (rr / dl)
    for j in range(i):
        nj = N[j]
        sj = nj[0] * P[j, 0] + nj[1] * P[j, 1] + nj[2] * P[j, 2]
        if q[0] * nj[0] + q[1] * nj[1] + q[2] * nj[2] - sj >= -EPS:
            continue                                     # plane j already satisfied
        # violated: the optimum lies on the line plane_i ∩ plane_j
        cr = np.array([ni[1] * nj[2] - ni[2] * nj[1], ni[2] * nj[0] - ni[0] * nj[2], ni[0] * nj[1] - ni[1] * nj[0]])
        cn = np.sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
        if cn < 1e-9:
            return False                                 # parallel planes and q violates j
        dr = cr / cn
        cc = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2]
        den = 1.0 - cc * cc
        x0 = ((si - sj * cc) / den) * ni + ((sj - si * cc) / den) * nj
        b = x0[0] * dr[0] + x0[1] * dr[1] + x0[2] * dr[2]
        disc = b * b - (x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2] - R * R)
        if disc < 0.0:
            return False
        sq = np.sqrt(disc)
        tl, tr = -b - sq, -b + sq
        for k in range(j):
            nk = N[k]
            a = dr[0] * nk[0] + dr[1] * nk[1] + dr[2] * nk[2]
            e = (x0[0] - P[k, 0]) * nk[0] + (x0[1] - P[k, 1]) * nk[1] + (x0[2] - P[k, 2]) * nk[2]
            if abs(a) < 1e-9:
                if e < -EPS:
                    return False
                continue
            tb = -e / a
            if a > 0.0:
                if tb > tl:
                    tl = tb
            else:
                if tb < tr:
                    tr = tb
        if tl > tr + 1e-9:
            return False
        t = (q0[0] - x0[0]) * dr[0] + (q0[1] - x0[1]) * dr[1] + (q0[2] - x0[2]) * dr[2]   # closest to q0, not to q
        t = min(max(t, tl), tr)
        q = x0 + t * dr
    out[0], out[1], out[2] = q[0], q[1], q[2]
    return True


@njit(cache=True)
def _solve_exact(P, N, m, pref, R, out):
    """3D LP: velocity closest to pref inside the sphere |v| <= R and all m half-spaces. False if infeasible."""
    v = pref.copy()
    sp = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if sp > R:
        v *= R / sp
    tmp = np.zeros(3)
    for i in range(m):
        if v[0] * N[i, 0] + v[1] * N[i, 1] + v[2] * N[i, 2] - (P[i, 0] * N[i, 0] + P[i, 1] * N[i, 1] + P[i, 2] * N[i, 2]) >= -EPS:
            continue
        if not _solve_on_plane(i, P, N, pref, R, tmp):
            return False
        v = tmp.copy()
    out[0], out[1], out[2] = v[0], v[1], v[2]
    return True


@njit(cache=True)
def _solve(P, N, m, pref, R, out):
    """Exact LP if feasible; otherwise the velocity that violates the constraints least.

    Least violation (as in RVO2): find the smallest d such that every plane pushed back by d becomes
    feasible (bisection on d), and return the velocity closest to pref at that d.
    """
    if _solve_exact(P, N, m, pref, R, out):
        return True
    hi = 0.0
    for i in range(m):                                   # v = 0 is feasible once every plane is relaxed by hi
        h = P[i, 0] * N[i, 0] + P[i, 1] * N[i, 1] + P[i, 2] * N[i, 2]
        if h > hi:
            hi = h
    hi += 1e-6
    lo = 0.0
    best = np.zeros(3)
    P2 = np.empty((m, 3))
    tmp = np.zeros(3)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        for i in range(m):
            P2[i] = P[i] - mid * N[i]
        if _solve_exact(P2, N, m, pref, R, tmp):
            hi = mid
            best = tmp.copy()
        else:
            lo = mid
    out[0], out[1], out[2] = best[0], best[1], best[2]
    return False


@njit(cache=True)
def _orca_all(pos, vel, vpref, nbr, comb_r, horizon, contact_t, vmax, out, ok):
    n, K = nbr.shape
    P = np.empty((K, 3))
    N = np.empty((K, 3))
    res = np.zeros(3)
    for i in range(n):
        m = 0
        for kk in range(K):
            j = nbr[i, kk]
            if j < 0:
                break
            p, nrm = _make_plane(pos[j] - pos[i], vel[i] - vel[j], comb_r, horizon, contact_t, vel[i])
            P[m] = p
            N[m] = nrm
            m += 1
        ok[i] = _solve(P, N, m, vpref[i], vmax, res)
        out[i, 0], out[i, 1], out[i, 2] = res[0], res[1], res[2]


# --------------------------------------------------------------------------- public class
class ORCA3D:
    """Safety filter: f(pos, vel, v_cmd, dt) -> v_safe. Use as SwarmEnv(safety_filter=ORCA3D(...))."""

    def __init__(self, radius=0.95, time_horizon=5.0, contact_time=1.0,
                 neighbor_dist=15.0, max_neighbors=24, v_max=5.0, pref_noise=0.05, seed=0):
        self.radius, self.horizon, self.contact_time = radius, time_horizon, contact_time
        self.pref_noise = pref_noise                     # m/s of random jitter on v_pref: breaks exact head-on symmetry
        self.rng = np.random.default_rng(seed)
        self.neighbor_dist, self.max_neighbors, self.v_max = neighbor_dist, max_neighbors, v_max
        self.infeasible_total = 0                        # drone-steps where the LP had no exact solution
        self.calls = 0

    def __call__(self, pos, vel, v_cmd, dt=None):
        n = len(pos)
        if n < 2:
            return np.clip(v_cmd, -self.v_max, self.v_max)
        k = min(self.max_neighbors + 1, n)
        _, idx = cKDTree(pos).query(pos, k=k, distance_upper_bound=self.neighbor_dist)
        idx = idx[:, 1:]                                 # drop self; missing neighbours are index n
        nbr = np.where(idx < n, idx, -1).astype(np.int64)
        out = np.empty((n, 3))
        ok = np.empty(n, np.bool_)
        vpref = np.asarray(v_cmd, dtype=np.float64)
        if self.pref_noise > 0:
            vpref = vpref + self.rng.normal(scale=self.pref_noise, size=vpref.shape)
        _orca_all(np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(vel, dtype=np.float64),
                  np.ascontiguousarray(vpref), nbr, 2.0 * self.radius,
                  self.horizon, self.contact_time, self.v_max, out, ok)
        self.infeasible_total += int((~ok).sum())
        self.calls += 1
        return out


# --------------------------------------------------------------------------- experiments
def stress_test(kind="sphere", n=200, extent=50.0, use_orca=True, seed=0):
    """
    kind="sphere": every drone flies to its antipodal point; all paths cross the centre at once (extreme).
    kind="flows" : two groups of n/2 drones fly through each other on offset grids (head-on, 0.4 m offset).
    """
    from sim.swarm_env import SwarmEnv, fibonacci_sphere, scripted_actions

    orca = ORCA3D(v_max=5.0) if use_orca else None
    env = SwarmEnv(n_agents=n, extent=extent, end_on_success=True, safety_filter=orca, seed=seed)
    env.reset(seed=seed)
    centre = np.array([0.0, 0.0, env.alt])
    if kind == "sphere":
        pts = fibonacci_sphere(n, 1.0) * (0.44 * extent) + centre
        targets = 2 * centre - pts
    else:
        side = int(np.ceil(np.sqrt(n // 2)))
        g = (np.arange(side) - (side - 1) / 2) * 4.0
        yy, zz = np.meshgrid(g, g)
        yz = np.stack([yy.ravel(), zz.ravel()], axis=1)[: n // 2]
        a = np.column_stack([np.full(len(yz), -0.5 * extent), yz]) + [0, 0, env.alt]
        b = np.column_stack([np.full(len(yz), 0.5 * extent), yz + 0.4]) + [0, 0, env.alt]
        pts, targets = np.vstack([a, b]), np.vstack([b - [0, 0.4, 0.4], a + [0, 0.4, 0.4]])
    env.pos, env.targets = pts.copy(), targets
    env.vel[:] = 0.0
    env.unavoidable, env.prev_pairs = set(), set()
    done, info = False, {}
    while not done:
        _, _, term, trunc, info = env.step(scripted_actions(env))
        done = term or trunc
    m = info["metrics"]
    m["collisions"] = env.collision_events
    m["infeasible_drone_steps"] = orca.infeasible_total if orca else 0
    return m


def run_baseline(args):
    from sim.swarm_env import SwarmEnv, run_episode

    forms = np.load(args.data, allow_pickle=True)["points"] if args.data else None
    n = forms.shape[1] if forms is not None else args.n
    orca = None if args.no_orca else ORCA3D(v_max=5.0)
    env = SwarmEnv(n_agents=n, extent=args.extent, safety_filter=orca, seed=args.seed)
    allm = []
    for ep in range(args.episodes):
        f = forms[ep % len(forms)] if forms is not None else None
        m, _ = run_episode(env, "scripted", f, seed=args.seed + ep, assignment=args.assignment)
        allm.append(m)
        print(f"ep {ep}: FF {m['FF']:.4f}  CR {m['CR']:.2f}/100  CT {m['CT']:.1f}s  in-goal {m['final_frac_goal']:.2f}  "
              f"min-sep {m['min_separation']:.2f}m  unavoidable-pairs {m['n_unavoidable_pairs']}")
    print(f"mean over {len(allm)}: FF {np.mean([m['FF'] for m in allm]):.4f}  CR {np.mean([m['CR'] for m in allm]):.2f}  "
          f"CT {np.nanmean([m['CT'] for m in allm]):.1f}s  converged {np.mean([m['converged'] for m in allm]):.2f}"
          + (f"  infeasible drone-steps {orca.infeasible_total}" if orca else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stress", action="store_true", help="200-drone antipodal crossing test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--extent", type=float, default=50.0)
    ap.add_argument("--data", default="")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--assignment", choices=["hungarian", "random"], default="hungarian")
    ap.add_argument("--no_orca", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.stress:
        for kind in ("flows", "sphere"):
            for use in (False, True):
                m = stress_test(kind, n=200, extent=args.extent, use_orca=use, seed=args.seed)
                print(f"{kind:6s} {'ORCA   ' if use else 'no ORCA'}: collisions {m['collisions']:6d}  "
                      f"min-sep {m['min_separation']:.2f}m  CT {m['CT']:.1f}s  converged {m['converged']}  "
                      f"in-goal {m['final_frac_goal']:.2f}  infeasible drone-steps {m['infeasible_drone_steps']}")
    else:
        run_baseline(args)


if __name__ == "__main__":
    main()