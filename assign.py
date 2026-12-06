"""
assign.py: assign each drone to one target so total travel distance is minimal (Eq. 2).

Solved exactly with the Hungarian algorithm (scipy's linear_sum_assignment, O(N^3)).

    from assign import assign
    reordered = assign(starts, targets)   # reordered[i] is the target for drone i

Run the benchmark:
    python assign.py --sizes 50 100 200 500 --out runs/assign
"""
import argparse
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def assign_indices(starts, targets):
    """
    starts, targets: (N, 3) arrays (same N). Returns idx (N,) such that
    drone i flies to targets[idx[i]], minimizing the sum of Euclidean distances.
    """
    starts, targets = np.asarray(starts), np.asarray(targets)
    if starts.shape != targets.shape:
        raise ValueError(f"starts {starts.shape} and targets {targets.shape} must have the same shape")
    cost = cdist(starts, targets)                      # (N, N) Euclidean
    rows, cols = linear_sum_assignment(cost)           # rows is 0..N-1 in order
    return cols


def assign(starts, targets):
    """Return targets reordered so row i is drone i's target."""
    return np.asarray(targets)[assign_indices(starts, targets)]


def total_distance(starts, matched_targets):
    return float(np.linalg.norm(np.asarray(starts) - np.asarray(matched_targets), axis=1).sum())


def greedy_assign(starts, targets):
    """Baseline: each drone (in order) takes the nearest unclaimed target."""
    cost = cdist(starts, targets)
    taken = np.zeros(len(targets), bool)
    idx = np.empty(len(starts), int)
    for i in range(len(starts)):
        c = np.where(taken, np.inf, cost[i])
        idx[i] = c.argmin()
        taken[idx[i]] = True
    return idx


def ground_grid(n, spacing=2.0):
    """Drones start on a flat grid on the ground (z = 0), like a real launch pad."""
    side = int(np.ceil(np.sqrt(n)))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(side * side)], axis=1)[:n] * spacing
    return pts - pts.mean(0) * np.array([1, 1, 0])


def random_targets(n, rng, extent=25.0):
    """Stand-in for an encoder output scaled to metres (cube of +/- extent/2)."""
    return (rng.uniform(-1, 1, (n, 3)) * extent / 2) + np.array([0, 0, extent / 2])


def benchmark(sizes, repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        starts = ground_grid(n)
        t_hung, d_hung, d_rand, d_greedy = [], [], [], []
        for _ in range(repeats):
            targets = random_targets(n, rng)
            t0 = time.perf_counter()
            idx = assign_indices(starts, targets)
            t_hung.append(time.perf_counter() - t0)
            d_hung.append(total_distance(starts, targets[idx]))
            d_rand.append(total_distance(starts, targets[rng.permutation(n)]))
            d_greedy.append(total_distance(starts, targets[greedy_assign(starts, targets)]))
        rows.append((n, np.mean(t_hung), np.std(t_hung), np.mean(d_hung), np.mean(d_greedy), np.mean(d_rand)))
        print(f"N={n:4d}  time {rows[-1][1] * 1e3:8.2f} ms  "
              f"dist: hungarian {rows[-1][3]:9.1f}  greedy {rows[-1][4]:9.1f}  random {rows[-1][5]:9.1f}")
    return np.array(rows)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = rows[:, 0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.errorbar(n, rows[:, 1] * 1e3, yerr=rows[:, 2] * 1e3, marker="o", capsize=3)
    a.set_xlabel("number of drones N"); a.set_ylabel("solve time (ms)"); a.set_title("Hungarian runtime")
    a.grid(alpha=0.3)
    b.plot(n, rows[:, 3], marker="o", label="Hungarian (optimal)")
    b.plot(n, rows[:, 4], marker="s", label="Greedy nearest")
    b.plot(n, rows[:, 5], marker="^", label="Random")
    b.set_xlabel("number of drones N"); b.set_ylabel("total travel distance (m)")
    b.set_title("Total distance by method"); b.legend(); b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 500])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="runs/assign")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = benchmark(args.sizes, args.repeats)
    np.savetxt(os.path.join(args.out, "benchmark.csv"), rows, delimiter=",",
               header="n,hungarian_s,hungarian_std_s,dist_hungarian,dist_greedy,dist_random", comments="")
    plot(rows, os.path.join(args.out, "assign_benchmark.png"))
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()