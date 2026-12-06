"""
swarm_env.py: lightweight multi-drone simulator (point-mass drones, numpy only).

Fast stand-in for AirSim so the MARL controller can be trained and evaluated
cheaply. Gymnasium-style API, but no gymnasium dependency:

    env = SwarmEnv(n_agents=100)
    obs, info = env.reset(seed=0, formation=normalized_points)   # formation: (N, 3) in [-1, 1]
    obs, reward, terminated, truncated, info = env.step(actions)

Pipeline inside reset(): normalized formation -> scaled to metres -> Hungarian
assignment from the launch grid (assign.py) -> each drone gets one target.
Formation axes (x right, y up, z depth) are mapped to world (x, z up, y depth),
so the image hangs as a vertical wall above the launch grid.

From the paper (Sec. III-C, IV):
    state    own position and velocity + neighbours within distance r
    action   3D velocity, clipped to [-v_max, v_max]^3
    reward   r_t = alpha * R_fid - beta * 1[collision]
    collide  any pair closer than 1.5 m
    episode  120 s of simulated time
    FF       formation fidelity, smaller is better (here: normalized Chamfer distance)
    CR       collisions per 100 drones per episode
    CT       time until >= 95% of drones are within 0.5 m of their target

NOT given in the paper, so these are our assumptions (all configurable):
    v_max=5 m/s, a_max=3 m/s^2, dt=0.2 s, sense_radius=10 m, n_neighbors=5, alpha=beta=1,
    launch grid spacing 2 m, formation centred at altitude extent/2 + 2 m.

Action sets:
    "continuous"  (N, 3) floats in [-1, 1], scaled by v_max
    "axis7"       7 discrete actions: hold, +x, -x, +y, -y, +z, -z   (use with QMIX)
    "grid27"      27 discrete actions: every combination of {-1, 0, 1}^3 (diagonals normalized)

Safety-filter hook (for ORCA later): env.safety_filter = f(pos, vel, v_cmd, dt) -> v_safe.

Run the demo / baselines:
    python sim/swarm_env.py --n 100 --episodes 3 --policy scripted --plot runs/sim_demo.png
"""
import argparse
import itertools
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from assign import assign_indices  # noqa: E402


def fibonacci_sphere(n, radius=0.95):
    """Evenly spread fallback formation: points on a sphere, normalized units."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return radius * np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def ground_grid(n, spacing):
    """Drones start on a flat grid at z = 0, centred on the origin."""
    side = int(np.ceil(np.sqrt(n)))
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(side * side)], axis=1)[:n] * spacing
    pts[:, :2] -= pts[:, :2].mean(0)
    return pts


def chamfer_np(a, b):
    """Symmetric squared Chamfer distance, same definition as losses.chamfer."""
    d = cdist(a, b, "sqeuclidean")
    return float(d.min(1).mean() + d.min(0).mean())


class SwarmEnv:
    def __init__(self, n_agents=100, extent=25.0, v_max=5.0, a_max=3.0, dt=0.2, t_max=120.0,
                 collision_dist=1.5, goal_radius=0.5, success_frac=0.95,
                 sense_radius=10.0, n_neighbors=5, action_set="continuous",
                 alpha=1.0, beta=1.0, start_spacing=2.0, end_on_success=True,
                 safety_filter=None, seed=None):
        self.n = n_agents
        self.extent, self.half = extent, extent / 2.0
        self.alt = self.half + 2.0                       # formation centre height (min target z = 2 m)
        self.v_max, self.a_max, self.dt, self.t_max = v_max, a_max, dt, t_max
        self.collision_dist, self.goal_radius, self.success_frac = collision_dist, goal_radius, success_frac
        self.sense_radius, self.k = sense_radius, n_neighbors
        self.alpha, self.beta = alpha, beta
        self.start_spacing, self.end_on_success = start_spacing, end_on_success
        self.safety_filter = safety_filter
        self.rng = np.random.default_rng(seed)

        self.action_set = action_set
        self.discrete = action_set != "continuous"
        if action_set == "axis7":
            self.action_vecs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        elif action_set == "grid27":
            v = np.array(list(itertools.product([0, 1, -1], repeat=3)), float)   # first row is (0,0,0) = hold
            norm = np.linalg.norm(v, axis=1, keepdims=True)
            self.action_vecs = v / np.maximum(norm, 1.0)
        elif action_set != "continuous":
            raise ValueError("action_set must be 'continuous', 'axis7' or 'grid27'")
        self.n_actions = len(self.action_vecs) if self.discrete else 3
        self.obs_dim = 9 + 6 * self.k
        self.state_dim = 9 * self.n
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, formation=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if formation is None:
            formation = fibonacci_sphere(self.n)
        formation = np.asarray(formation, dtype=np.float64)
        if formation.shape != (self.n, 3):
            raise ValueError(f"formation must be ({self.n}, 3), got {formation.shape}")

        self.formation = formation
        # Formation axes are (x right, y up, z depth); world axes are (x, y, z up).
        # So the image hangs as a vertical wall: image-up -> world z, image-depth -> world y.
        targets = formation[:, [0, 2, 1]] * self.half + np.array([0.0, 0.0, self.alt])
        self.pos = ground_grid(self.n, self.start_spacing)
        self.vel = np.zeros((self.n, 3))
        self.targets = targets[assign_indices(self.pos, targets)]      # Hungarian, drone i -> targets[i]
        # Drone pairs whose own targets are closer than collision_dist cannot both be at goal without
        # "colliding", so no controller can avoid that. We do not count those pairs as collisions.
        self.unavoidable = cKDTree(self.targets).query_pairs(self.collision_dist)

        self.t, self.steps = 0.0, 0
        self.prev_pairs = set()
        self.collision_events = 0
        self.ct = None
        self.min_sep = np.inf
        tspace = cKDTree(self.targets).query(self.targets, k=2)[0][:, 1].min() if self.n > 1 else np.inf
        info = {"min_target_spacing": float(tspace), "n_unavoidable_pairs": len(self.unavoidable)}
        return self._observe(cKDTree(self.pos)), info

    # ------------------------------------------------------------------- step
    def _to_velocity(self, actions):
        a = np.asarray(actions)
        if self.discrete:
            return self.action_vecs[a.astype(int).reshape(self.n)] * self.v_max
        return np.clip(a.reshape(self.n, 3), -1.0, 1.0) * self.v_max

    def step(self, actions):
        v_cmd = self._to_velocity(actions)
        if self.safety_filter is not None:
            v_cmd = np.clip(self.safety_filter(self.pos, self.vel, v_cmd, self.dt), -self.v_max, self.v_max)

        dv = v_cmd - self.vel                                           # acceleration-limited velocity tracking
        scale = np.minimum(1.0, self.a_max * self.dt / (np.linalg.norm(dv, axis=1) + 1e-9))
        self.vel = self.vel + dv * scale[:, None]
        self.pos = self.pos + self.vel * self.dt
        under = self.pos[:, 2] < 0.0                                    # floor
        self.pos[under, 2] = 0.0
        self.vel[under, 2] = np.maximum(self.vel[under, 2], 0.0)
        self.t += self.dt
        self.steps += 1

        tree = cKDTree(self.pos)
        pairs = tree.query_pairs(self.collision_dist) - self.unavoidable  # pairs closer than 1.5 m
        new = pairs - self.prev_pairs                                   # count each contact once, when it starts
        self.collision_events += len(new)
        self.prev_pairs = pairs
        in_col = np.zeros(self.n, bool)
        for i, j in pairs:
            in_col[i] = in_col[j] = True
        if self.n > 1:
            self.min_sep = min(self.min_sep, float(tree.query(self.pos, k=2)[0][:, 1].min()))

        d = np.linalg.norm(self.pos - self.targets, axis=1)
        frac_goal = float((d <= self.goal_radius).mean())
        if self.ct is None and frac_goal >= self.success_frac:
            self.ct = self.t

        r_fid = 1.0 - float(np.minimum(d / self.extent, 1.0).mean())    # dense, in [0, 1]
        reward = self.alpha * r_fid - self.beta * float(in_col.mean())  # fraction of drones in collision

        terminated = bool(self.end_on_success and self.ct is not None)
        truncated = bool((not terminated) and self.t >= self.t_max - 1e-9)
        info = {"t": self.t, "frac_goal": frac_goal, "mean_dist": float(d.mean()), "r_fid": r_fid,
                "new_collisions": len(new), "collision_events": self.collision_events,
                "agent_collision": in_col}
        if terminated or truncated:
            info["metrics"] = self.metrics()
        return self._observe(tree), reward, terminated, truncated, info

    def set_assignment(self, order):
        """Re-assign targets: drone i gets targets[order[i]]. Returns fresh observations."""
        self.targets = self.targets[np.asarray(order)]
        self.unavoidable = cKDTree(self.targets).query_pairs(self.collision_dist)
        return self._observe(cKDTree(self.pos))

    # ----------------------------------------------------------- observations
    def _observe(self, tree):
        """(N, 9 + 6K): own pos, own vel, vector to target, K nearest neighbours (rel pos, rel vel); zero padded."""
        n, k = self.n, self.k
        nb = np.zeros((n, k, 6))
        kk = min(k + 1, n)
        if kk > 1:
            dist, idx = tree.query(self.pos, k=kk, distance_upper_bound=self.sense_radius)
            idx, dist = idx[:, 1:], dist[:, 1:]                         # drop self
            valid = idx < n
            safe = np.where(valid, idx, 0)
            relp = (self.pos[safe] - self.pos[:, None, :]) / self.sense_radius
            relv = (self.vel[safe] - self.vel[:, None, :]) / (2 * self.v_max)
            nb[:, :kk - 1, :3] = np.where(valid[..., None], relp, 0.0)
            nb[:, :kk - 1, 3:] = np.where(valid[..., None], relv, 0.0)
        own = np.concatenate([(self.pos - [0, 0, self.alt]) / self.half, self.vel / self.v_max,
                              (self.targets - self.pos) / self.extent], axis=1)
        return np.concatenate([own, nb.reshape(n, -1)], axis=1).astype(np.float32)

    def state(self):
        """Global state for the QMIX mixing network: every drone's pos, vel and target, normalized. (9N,)"""
        return np.concatenate([(self.pos - [0, 0, self.alt]) / self.half, self.vel / self.v_max,
                               (self.targets - [0, 0, self.alt]) / self.half], axis=1).ravel().astype(np.float32)

    # ---------------------------------------------------------------- metrics
    def metrics(self):
        """FF (lower is better), CR per 100 drones, CT in s (nan if not reached), plus extras."""
        ff = chamfer_np((self.pos - [0, 0, self.alt]) / self.half, (self.targets - [0, 0, self.alt]) / self.half)
        d = np.linalg.norm(self.pos - self.targets, axis=1)
        return {"FF": ff,
                "CR": 100.0 * self.collision_events / self.n,
                "CT": float(self.ct) if self.ct is not None else float("nan"),
                "converged": self.ct is not None,
                "final_frac_goal": float((d <= self.goal_radius).mean()),
                "min_separation": float(self.min_sep),
                "n_unavoidable_pairs": len(self.unavoidable),
                "episode_time": self.t}


# ------------------------------------------------------------ baseline policies
def scripted_actions(env, gain=1.0):
    """Fly straight to the assigned target, slowing down on arrival. No collision avoidance."""
    to_t = env.targets - env.pos
    dist = np.linalg.norm(to_t, axis=1, keepdims=True)
    v_des = to_t / np.maximum(dist, 1e-9) * np.minimum(env.v_max, gain * dist)
    if not env.discrete:
        return v_des / env.v_max
    act = (v_des @ env.action_vecs.T).argmax(1)                         # best-aligned discrete direction
    act[dist[:, 0] < 0.25] = 0                                          # hold when basically there
    return act


def random_actions(env, rng):
    if env.discrete:
        return rng.integers(env.n_actions, size=env.n)
    return rng.uniform(-1, 1, (env.n, 3))


def run_episode(env, policy="scripted", formation=None, seed=None, record_times=(), assignment="hungarian"):
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed, formation=formation)
    if assignment == "random":                                          # "Random Assignment" baseline
        obs = env.set_assignment(rng.permutation(env.n))
    snaps = {}
    done = False
    while not done:
        if policy == "scripted":
            a = scripted_actions(env)
        elif policy == "random":
            a = random_actions(env, rng)
        elif callable(policy):                                          # learned policy: f(env, obs) -> actions
            a = policy(env, obs)
        else:                                                           # "hold"
            a = np.zeros(env.n, int) if env.discrete else np.zeros((env.n, 3))
        obs, r, term, trunc, info = env.step(a)
        for tt in record_times:
            if tt not in snaps and env.t >= tt:
                snaps[tt] = env.pos.copy()
        done = term or trunc
    if record_times:
        snaps[env.t] = env.pos.copy()                                   # final state
    return info["metrics"], snaps


def plot_snapshots(env, snaps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = sorted(snaps)
    fig = plt.figure(figsize=(3.4 * len(times), 3.6))
    for i, tt in enumerate(times):
        ax = fig.add_subplot(1, len(times), i + 1, projection="3d")
        p = snaps[tt]
        ax.scatter(env.targets[:, 0], env.targets[:, 1], env.targets[:, 2], s=6, c="lightgray")
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=8, c="tab:orange")
        ax.set_title(f"t = {tt:.0f} s", fontsize=9)
        ax.set_xlim(-env.half, env.half); ax.set_ylim(-env.half, env.half); ax.set_zlim(0, env.extent + 4)
        ax.tick_params(labelsize=5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--policy", choices=["scripted", "random", "hold"], default="scripted")
    ap.add_argument("--action_set", choices=["continuous", "axis7", "grid27"], default="continuous")
    ap.add_argument("--extent", type=float, default=25.0)
    ap.add_argument("--data", default="", help="npz with 'points' (M, N, 3) to use as formations")
    ap.add_argument("--plot", default="", help="save snapshots of episode 1 to this png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    forms = None
    if args.data:
        forms = np.load(args.data, allow_pickle=True)["points"]
        args.n = forms.shape[1]
    env = SwarmEnv(n_agents=args.n, extent=args.extent, action_set=args.action_set, seed=args.seed)
    allm = []
    for ep in range(args.episodes):
        f = forms[ep % len(forms)] if forms is not None else None
        m, snaps = run_episode(env, args.policy, f, seed=args.seed + ep, record_times=(0.2, 1.4, 2.8, 4.2) if (args.plot and ep == 0) else ())
        allm.append(m)
        print(f"ep {ep}: FF {m['FF']:.4f}  CR {m['CR']:.2f}/100  CT {m['CT']:.1f}s  "
              f"in-goal {m['final_frac_goal']:.2f}  min-sep {m['min_separation']:.2f}m  "
              f"unavoidable-pairs {m['n_unavoidable_pairs']}  t {m['episode_time']:.0f}s")
        if args.plot and ep == 0:
            os.makedirs(os.path.dirname(args.plot) or ".", exist_ok=True)
            plot_snapshots(env, snaps, args.plot)
    print(f"mean over {len(allm)}: FF {np.mean([m['FF'] for m in allm]):.4f}  CR {np.mean([m['CR'] for m in allm]):.2f}  "
          f"converged {np.mean([m['converged'] for m in allm]):.2f}")


if __name__ == "__main__":
    main()