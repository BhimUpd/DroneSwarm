"""
export_trajectories.py: run the swarm simulator and save the flights for the website (web/index.html).

For each shape: 100 drones start on a ground grid, are assigned to targets with the Hungarian algorithm
(assign.py), and fly there with the scripted controller plus the ORCA safety layer (sim/orca.py), i.e. the
"ORCA-Only" method. Positions are saved every 0.4 s as integers in decimetres (x, y, z with z up).

    python web/export_trajectories.py --out web/data.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.make_dataset import crescent, heart, mask_to_points, nepal_flag, person, star  # noqa: E402
from sim.orca import ORCA3D  # noqa: E402
from sim.swarm_env import SwarmEnv, scripted_actions  # noqa: E402

SHAPES = [("Star", star), ("Heart", heart), ("Crescent", crescent), ("Nepal flag", nepal_flag), ("Person", person)]


def dm(a):
    return np.round(np.asarray(a) * 10).astype(int).ravel().tolist()


def fly(name, fn, n, extent, depth, seed, t_max, every):
    rng = np.random.default_rng(seed)
    pts = mask_to_points(fn(128, rng), n, depth, rng)
    env = SwarmEnv(n_agents=n, extent=extent, t_max=t_max, safety_filter=ORCA3D(v_max=5.0, seed=seed), end_on_success=False, seed=seed)
    env.reset(seed=seed, formation=pts)
    frames, col = [dm(env.pos)], [0]
    done, step = False, 0
    while not done:
        _, _, term, trunc, info = env.step(scripted_actions(env))
        done = term or trunc or (env.ct is not None and env.t >= env.ct + 4.0)   # let the last drones settle
        step += 1
        if step % every == 0 or done:
            frames.append(dm(env.pos))
            col.append(int(env.collision_events))
    m = env.metrics()
    print(f"{name:11s} frames {len(frames):3d}  time {env.t:5.1f}s  CT {m['CT']:.1f}  contacts {env.collision_events}  "
          f"in-goal {m['final_frac_goal']:.2f}  unavoidable pairs {m['n_unavoidable_pairs']}")
    return {"name": name, "frames": frames, "col": col, "targets": dm(env.targets),
            "metrics": {"time_to_form": None if np.isnan(m["CT"]) else round(m["CT"], 1), "contacts": int(env.collision_events),
                        "final_in_position": round(m["final_frac_goal"], 2), "unavoidable_pairs": int(m["n_unavoidable_pairs"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--extent", type=float, default=50.0)
    ap.add_argument("--depth", type=float, default=0.12, help="how much the shape bulges in depth (0 = flat wall)")
    ap.add_argument("--t_max", type=float, default=45.0)
    ap.add_argument("--out", default="web/data.json")
    args = ap.parse_args()
    shapes = [fly(nm, fn, args.n, args.extent, args.depth, 7 + i, args.t_max, every=2) for i, (nm, fn) in enumerate(SHAPES)]
    data = {"version": 1, "n": args.n, "dt": 0.4, "extent": args.extent, "units": "decimetres, z up", "shapes": shapes}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"saved {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()