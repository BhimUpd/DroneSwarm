"""
evaluate.py: reproduce the paper's Table I (methods x swarm size) and Table II (ablations, N=100)
from real simulator runs, next to the numbers printed in the paper.

    python evaluate.py --qmix runs/qmix_orca_long/final.pt --iql runs/iql_orca/final.pt --episodes 10

Setup (read before comparing with the paper):
  * Simulator: our point-mass simulator (sim/swarm_env.py), NOT AirSim.
  * Formations: ground-truth point clouds from data/make_dataset.py, i.e. an ORACLE encoder.
    The trained encoder is evaluated separately (train_encoder.py), so "Full model" here means
    "perfect encoder + controller".
  * Swarm extent grows with sqrt(N) (35 / 50 / 71 m for N = 50 / 100 / 200) so that the closest
    targets stay about 1.8 m apart; at a fixed 25 m they would be closer than the 1.5 m collision radius.
  * FF is always measured against the GROUND-TRUTH formation (squared Chamfer, normalized, lower is better).
  * QMIX / IQL were trained on 16 drones only and are run unchanged on 50 / 100 / 200.
  * Table II "No encoder (Poisson)": targets are Poisson-disk samples of the image mask with no depth.
  * Table III (--encoder): targets from the trained encoder, N = 100, hybrid controller.
  * Paper CT shows "-" or ">90" where it did not report a usable time.
  * "Ours" = QMIX alone + ORCA. "QMIX+handoff" / "Full model + handoff" = the website mode (pipeline.HybridPolicy):
    QMIX flies, the scripted controller takes over within 15 m of the target.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines.astar_grid import AStarGridPolicy  # noqa: E402
from data.make_dataset import make_sample  # noqa: E402
from sim.orca import ORCA3D  # noqa: E402
from sim.swarm_env import SwarmEnv, chamfer_np, run_episode  # noqa: E402
from pipeline import HybridPolicy  # noqa: E402
from train_qmix import QMIXPolicy, load_agent  # noqa: E402

EXTENT = {50: 35.0, 100: 50.0, 200: 71.0}

# Numbers exactly as printed in the paper: (FF, CR per 100, CT seconds or text)
PAPER_T1 = {
    ("A*-Grid", 50): (0.0039, 29.687, "7.7"), ("ORCA-Only", 50): (0.0077, 7.234, "-"),
    ("Rand + ORCA", 50): (0.0077, 8.058, "-"), ("Ours", 50): (0.0050, 17.621, "-"),
    ("A*-Grid", 100): (0.0038, 37.722, "7.8"), ("ORCA-Only", 100): (0.0102, 5.736, "-"),
    ("Rand + ORCA", 100): (0.0102, 6.430, "-"), ("Ours", 100): (0.0073, 13.522, "-"),
    ("A*-Grid", 200): (0.0041, 99.123, "9.9"), ("ORCA-Only", 200): (0.0164, 4.252, "-"),
    ("Rand + ORCA", 200): (0.0161, 5.228, "-"), ("Ours", 200): (0.0138, 7.964, "-"),
}
PAPER_T2 = {
    "No encoder (Poisson)": (0.0038, 37.72, "7.8"), "No ORCA (MARL only)": (0.0102, 5.74, ">90"),
    "IQL instead of QMIX": (0.0102, 6.43, ">90"), "Full model": (0.0073, 13.52, ">90"),
}


# ----------------------------------------------------------------------------- helpers
def make_formations(n, episodes, size=128):
    out = []
    for e in range(episodes):
        rng = np.random.default_rng(1000 + 17 * e + n)
        img, pts, name = make_sample(e % 5, size, n, 0.4, rng)
        out.append((img, pts, name))
    return out


def poisson_targets(img, n, rng):
    """Poisson-disk-like samples of the image mask, flat (z = 0): what you get with no encoder."""
    s = img.shape[0]
    ys, xs = np.where(img[:, :, 0] > 127)
    cand = np.stack([xs, ys], axis=1).astype(float)
    r = 0.95 * np.sqrt(len(cand) / n)
    acc = np.empty((n, 2))
    for _ in range(40):
        c = 0
        for k in rng.permutation(len(cand)):
            p = cand[k]
            if c == 0 or ((acc[:c] - p) ** 2).sum(1).min() >= r * r:
                acc[c] = p
                c += 1
                if c == n:
                    break
        if c == n:
            break
        r *= 0.9
    if c < n:
        acc[c:] = cand[rng.integers(len(cand), size=n - c)]
    return np.stack([acc[:, 0] / (s - 1) * 2 - 1, -(acc[:, 1] / (s - 1) * 2 - 1), np.zeros(n)], axis=1)


def ff_vs_gt(env, gt):
    """Squared Chamfer between final drone positions and the ground-truth formation (normalized units)."""
    p = (env.pos - np.array([0.0, 0.0, env.alt])) / env.half
    return chamfer_np(p, gt[:, [0, 2, 1]])


def run_config(n, forms, policy_fn, orca, assignment="hungarian", targets="gt"):
    env = SwarmEnv(n_agents=n, extent=EXTENT[n], safety_filter=ORCA3D(v_max=5.0) if orca else None, seed=0)
    rows = []
    for e, (img, gt, _) in enumerate(forms):
        if isinstance(targets, (list, tuple)):          # precomputed targets, one array per episode
            tg = targets[e]
        else:
            tg = gt if targets == "gt" else poisson_targets(img, n, np.random.default_rng(e))
        m, _ = run_episode(env, policy_fn(), tg, seed=e, assignment=assignment)
        m["FF_gt"] = ff_vs_gt(env, gt)
        rows.append(m)
    conv = [m["CT"] for m in rows if m["converged"]]
    return {"FF": float(np.mean([m["FF_gt"] for m in rows])), "FF_std": float(np.std([m["FF_gt"] for m in rows])),
            "CR": float(np.mean([m["CR"] for m in rows])), "CR_std": float(np.std([m["CR"] for m in rows])),
            "CT": float(np.mean(conv)) if conv else float("nan"), "converged": len(conv), "episodes": len(rows),
            "min_sep": float(min(m["min_separation"] for m in rows)),
            "unavoidable": float(np.mean([m.get("n_unavoidable_pairs", 0) for m in rows]))}


def fp(x, d):
    return "-" if x != x else f"{x:.{d}f}"


def fmt_ct(r):
    return (f"{r['CT']:.1f} ({r['converged']}/{r['episodes']})" if r["converged"] else f"- (0/{r['episodes']})")


# ----------------------------------------------------------------------------- tables
def table1(args, agent):
    rows, md = {}, []
    md.append("| Method | N | FF↓ ours | CR↓ ours | CT s ours (converged) | FF paper | CR paper | CT paper |")
    md.append("|---|---|---|---|---|---|---|---|")
    for n in args.sizes:
        forms = make_formations(n, args.episodes)
        methods = [("A*-Grid", dict(policy_fn=lambda: AStarGridPolicy(), orca=False)),
                   ("ORCA-Only", dict(policy_fn=lambda: "scripted", orca=True)),
                   ("Rand + ORCA", dict(policy_fn=lambda: "scripted", orca=True, assignment="random"))]
        if agent is not None:
            methods.append(("Ours", dict(policy_fn=lambda: QMIXPolicy(agent), orca=True)))                 # QMIX alone + ORCA
            methods.append(("QMIX+handoff", dict(policy_fn=lambda: HybridPolicy(QMIXPolicy(agent)), orca=True)))  # website mode
        for name, kw in methods:
            t0 = time.time()
            r = run_config(n, forms, **kw)
            rows[f"{name}|{n}"] = r
            p = PAPER_T1.get((name, n), (float('nan'), float('nan'), '-'))
            md.append(f"| {name} | {n} | {r['FF']:.4f} | {r['CR']:.1f} | {fmt_ct(r)} | {fp(p[0], 4)} | {fp(p[1], 1)} | {p[2]} |")
            print(f"[T1] {name:12s} N={n:3d}  FF {r['FF']:.4f}  CR {r['CR']:7.1f}  CT {fmt_ct(r):14s} ({time.time() - t0:.0f}s)", flush=True)
    return rows, md


def table2(args, agent, iql):
    n = 100
    forms = make_formations(n, args.episodes)
    variants = [("No encoder (Poisson)", dict(policy_fn=lambda: QMIXPolicy(agent), orca=True, targets="poisson") if agent else None),
                ("No ORCA (MARL only)", dict(policy_fn=lambda: QMIXPolicy(agent), orca=False) if agent else None),
                ("IQL instead of QMIX", dict(policy_fn=lambda: QMIXPolicy(iql), orca=True) if iql else None),
                ("Full model", dict(policy_fn=lambda: QMIXPolicy(agent), orca=True) if agent else None),
                ("No encoder (Poisson) + handoff", dict(policy_fn=lambda: HybridPolicy(QMIXPolicy(agent)), orca=True, targets="poisson") if agent else None),
                ("Full model + handoff", dict(policy_fn=lambda: HybridPolicy(QMIXPolicy(agent)), orca=True) if agent else None)]
    rows = {}
    md = ["| Variant (N = 100) | FF↓ ours | CR↓ ours | CT s ours (converged) | FF paper | CR paper | CT paper |",
          "|---|---|---|---|---|---|---|"]
    for name, kw in variants:
        p = PAPER_T2.get(name, (float('nan'), float('nan'), '-'))
        if kw is None:
            md.append(f"| {name} | not run | not run | not run | {p[0]:.4f} | {p[1]:.2f} | {p[2]} |")
            continue
        t0 = time.time()
        r = run_config(n, forms, **kw)
        rows[name] = r
        md.append(f"| {name} | {r['FF']:.4f} | {r['CR']:.1f} | {fmt_ct(r)} | {fp(p[0], 4)} | {fp(p[1], 2)} | {p[2]} |")
        print(f"[T2] {name:22s} FF {r['FF']:.4f}  CR {r['CR']:7.1f}  CT {fmt_ct(r):14s} ({time.time() - t0:.0f}s)", flush=True)
    return rows, md


def table3(args, agent):
    """Does the TRAINED encoder give usable targets? N = 100, hybrid controller, FF measured against the ground truth."""
    import torch
    from models.encoder import FormationEncoder
    from train_encoder import MEAN, STD
    ck = torch.load(args.encoder, map_location="cpu")
    net = FormationEncoder(int(ck["n_points"]), pretrained=False)
    net.load_state_dict(ck["model"])
    net.eval()
    n = 100
    forms = []
    for e in range(args.episodes):                       # 224 px images, the size the encoder was trained on
        img, pts, name = make_sample(e % 5, 224, n, 0.4, np.random.default_rng(1000 + 17 * e + n))
        forms.append((img, pts, name))
    enc = []
    for img, gt, _ in forms:
        x = ((torch.from_numpy(img).permute(2, 0, 1).float() / 255.0 - MEAN) / STD)[None]
        with torch.no_grad():
            enc.append(net(x)[0].numpy())
    cd = float(np.mean([chamfer_np(p, g) for p, (_, g, _) in zip(enc, forms)]))
    policy = lambda: HybridPolicy(QMIXPolicy(agent)) if agent else "scripted"
    rows, md = {}, ["| Targets (N = 100, hybrid controller) | FF↓ | CR↓ | CT s (converged) | unavoidable pairs (mean) |", "|---|---|---|---|---|"]
    for name, tg in [("Ground truth (oracle)", "gt"), ("Trained encoder", enc), ("Poisson, flat (no encoder)", "poisson")]:
        r = run_config(n, forms, policy, True, targets=tg)
        rows[name] = r
        md.append(f"| {name} | {r['FF']:.4f} | {r['CR']:.1f} | {fmt_ct(r)} | {r['unavoidable']:.1f} |")
        print(f"[T3] {name:28s} FF {r['FF']:.4f}  CR {r['CR']:.1f}  CT {fmt_ct(r)}", flush=True)
    md.append("")
    md.append(f"Encoder targets vs ground truth before any flight: mean squared Chamfer {cd:.4f} (normalized units).")
    rows["encoder_target_chamfer"] = cd
    return rows, md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qmix", default="runs/qmix_orca_long/final.pt")
    ap.add_argument("--iql", default="")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--tables", choices=["1", "2", "3", "both"], default="both")
    ap.add_argument("--encoder", default="", help="encoder checkpoint (runs/encoder/best.pt); enables Table III with --tables 3 or both")
    ap.add_argument("--out", default="runs/eval")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    agent = load_agent(args.qmix) if args.qmix and os.path.exists(args.qmix) else None
    iql = load_agent(args.iql) if args.iql and os.path.exists(args.iql) else None

    results, text = {}, []
    if args.tables in ("1", "both"):
        r1, md1 = table1(args, agent)
        results["table1"] = r1
        text += ["## Table I: comparison across swarm sizes", ""] + md1 + [""]
    if args.tables in ("2", "both"):
        r2, md2 = table2(args, agent, iql)
        results["table2"] = r2
        text += ["## Table II: ablation (N = 100)", ""] + md2 + [""]
    if args.tables in ("3", "both") and args.encoder and os.path.exists(args.encoder):
        r3, md3 = table3(args, agent)
        results["table3"] = r3
        text += ["## Table III: trained encoder vs oracle targets (N = 100)", ""] + md3 + [""]
    text += [f"*{args.episodes} episodes per cell, our simulator, oracle encoder; see the header of evaluate.py for setup and caveats.*"]
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("\n".join(text) + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("\n".join(text))


if __name__ == "__main__":
    main()