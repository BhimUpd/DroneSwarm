"""
train_qmix.py: QMIX controller for the drone swarm (Fig. 2 of the paper).

  * every drone runs the SAME small Q-network on its own local observation (decentralized execution)
  * a mixing network combines the per-drone Q-values into Q_tot using the global state, with
    non-negative weights so that argmax of Q_tot = each drone's own argmax (centralized training)
  * team reward = potential-based shaping of sim/swarm_env.py's alpha * R_fid - beta * 1[collision] (see collect_episode)
  * ORCA (sim/orca.py) can run as the safety layer inside the environment, as in the paper

Action space (our choice, the paper does not specify): 27 discrete HEADINGS
({-1,0,1}^3, diagonals normalized; index 0 = hold). The speed is set automatically to
min(v_max, gain * distance_to_target), so a drone slows down and stops on arrival. QMIX
therefore learns WHERE to go (including detours around other drones), not how to brake.

Training uses a small swarm (default 16 drones) because the mixer is tied to the swarm size; the
agent network is not, so the trained policy runs unchanged on any number of drones.

Usage:
    python train_qmix.py --episodes 400 --orca --out runs/qmix_orca
    python train_qmix.py --episodes 400 --out runs/qmix_noorca              # ablation: MARL only
    python train_qmix.py --eval runs/qmix_orca/final.pt --n 100 --extent 50 --data data/smoke/test.npz
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.make_dataset import CLASSES, make_sample  # noqa: E402
from sim.orca import ORCA3D  # noqa: E402
from sim.swarm_env import SwarmEnv, run_episode  # noqa: E402

_v = np.array(list(itertools.product([0, 1, -1], repeat=3)), dtype=np.float32)
ACTION_VECS = _v / np.maximum(np.linalg.norm(_v, axis=1, keepdims=True), 1.0)     # (27, 3); row 0 = hold
N_ACTIONS = len(ACTION_VECS)
OBS_CLIP = 5.0          # bound inputs: a drone that drifts far away must not feed the networks wild values


# ----------------------------------------------------------------------------- networks
class AgentNet(nn.Module):
    """Shared by all drones: local observation -> Q-value for each of the 27 headings."""

    def __init__(self, obs_dim, n_actions=N_ACTIONS, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class Mixer(nn.Module):
    """QMIX monotonic mixing network: Q_tot = f(Q_1..Q_N; state), dQ_tot/dQ_i >= 0."""

    def __init__(self, n_agents, state_dim, embed=32, hyper=64):
        super().__init__()
        self.n, self.e = n_agents, embed
        self.hw1 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, n_agents * embed))
        self.hb1 = nn.Linear(state_dim, embed)
        self.hw2 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, embed))
        self.hb2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):                              # q: (B, N), s: (B, S)
        b = q.shape[0]
        w1 = torch.abs(self.hw1(s)).view(b, self.n, self.e)
        h = F.elu(torch.bmm(q.view(b, 1, self.n), w1) + self.hb1(s).view(b, 1, self.e))
        w2 = torch.abs(self.hw2(s)).view(b, self.e, 1)
        return (torch.bmm(h, w2) + self.hb2(s).view(b, 1, 1)).view(b)


# ----------------------------------------------------------------------------- acting
def headings_to_command(env, idx, gain=1.0):
    """Heading indices (N,) -> continuous velocity command (N, 3) in [-1, 1] units (speed governed by distance)."""
    dist = np.linalg.norm(env.targets - env.pos, axis=1, keepdims=True)
    speed = np.minimum(env.v_max, gain * dist)
    return ACTION_VECS[idx] * speed / env.v_max


class QMIXPolicy:
    """Callable policy f(env, obs) -> command, usable with sim.swarm_env.run_episode."""

    def __init__(self, agent, eps=0.0, rng=None):
        self.agent, self.eps, self.rng = agent, eps, rng or np.random.default_rng(0)
        self.last_idx = None

    @torch.no_grad()
    def __call__(self, env, obs):
        q = self.agent(torch.as_tensor(np.clip(obs, -OBS_CLIP, OBS_CLIP)))
        idx = q.argmax(1).numpy()
        if self.eps > 0:
            rnd = self.rng.random(len(idx)) < self.eps
            idx = np.where(rnd, self.rng.integers(N_ACTIONS, size=len(idx)), idx)
        self.last_idx = idx
        return headings_to_command(env, idx)


# ----------------------------------------------------------------------------- replay
class EpisodeBuffer:
    """Fixed-length episodes; transition t uses obs[t], obs[t+1]. Time limit = bootstrap (no terminal flag)."""

    def __init__(self, capacity, T, n, obs_dim, state_dim):
        self.cap, self.T, self.size, self.ptr = capacity, T, 0, 0
        self.obs = np.zeros((capacity, T + 1, n, obs_dim), np.float32)
        self.state = np.zeros((capacity, T + 1, state_dim), np.float32)
        self.act = np.zeros((capacity, T, n), np.int64)
        self.rew = np.zeros((capacity, T), np.float32)

    def add(self, obs, state, act, rew):
        i = self.ptr
        self.obs[i], self.state[i], self.act[i], self.rew[i] = obs, state, act, rew
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch, rng):
        e = rng.integers(self.size, size=batch)
        t = rng.integers(self.T, size=batch)
        g = lambda a: torch.as_tensor(a)
        return (g(self.obs[e, t]), g(self.state[e, t]), g(self.act[e, t]), g(self.rew[e, t]),
                g(self.obs[e, t + 1]), g(self.state[e, t + 1]))


# ----------------------------------------------------------------------------- environment helpers
def sample_formation(rng, n_points, size=128):
    cls = int(rng.integers(len(CLASSES)))
    return make_sample(cls, size, n_points, 0.4, rng)[1]


def reset_episode(env, rng, random_assign_prob=0.5):
    obs, _ = env.reset(formation=sample_formation(rng, env.n))
    if rng.random() < random_assign_prob:                # random assignment forces more crossing paths
        obs = env.set_assignment(rng.permutation(env.n))
    return obs


def potential(env):
    """Shaping potential: minus the mean distance to target, in extents. Same ordering as the paper's R_fid,
    but NOT clipped: the clipped version is flat beyond one extent, so a drone that flees is never pulled back."""
    d = np.linalg.norm(env.pos - env.targets, axis=1)
    return -float(d.mean() / env.extent)


def collect_episode(env, agent, eps, rng, T, pen=5.0):
    """
    Reward used for learning (potential-based shaping of the paper's reward, optimal policy unchanged):
        r_t = K * (Phi(t) - Phi(t-1)),  Phi = -mean distance to target / extent - pen * (fraction of drones in collision)
    with K = extent / (v_max * dt), so one step of full-speed progress for every drone is worth +1.
    """
    obs = reset_episode(env, rng)
    k = env.extent / (env.v_max * env.dt)
    phi = potential(env)
    policy = QMIXPolicy(agent, eps, rng)
    O = np.zeros((T + 1, env.n, env.obs_dim), np.float32)
    S = np.zeros((T + 1, env.state_dim), np.float32)
    A = np.zeros((T, env.n), np.int64)
    R = np.zeros(T, np.float32)
    O[0], S[0] = np.clip(obs, -OBS_CLIP, OBS_CLIP), np.clip(env.state(), -OBS_CLIP, OBS_CLIP)
    for t in range(T):
        cmd = policy(env, obs)
        A[t] = policy.last_idx
        obs, _, _, _, info = env.step(cmd)
        phi_new = potential(env)
        R[t] = k * (phi_new - phi) - pen * float(info["agent_collision"].mean())
        phi = phi_new
        O[t + 1], S[t + 1] = np.clip(obs, -OBS_CLIP, OBS_CLIP), np.clip(env.state(), -OBS_CLIP, OBS_CLIP)
    m = env.metrics()
    m["return"] = float(R.sum())
    return O, S, A, R, m


# ----------------------------------------------------------------------------- training
def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    T = int(round(args.t_max / 0.2))
    orca = ORCA3D(v_max=5.0) if args.orca else None
    env = SwarmEnv(n_agents=args.n, extent=args.extent, t_max=args.t_max, end_on_success=False,
                   safety_filter=orca, seed=args.seed)
    agent, target_agent = AgentNet(env.obs_dim), AgentNet(env.obs_dim)
    mixer, target_mixer = Mixer(env.n, env.state_dim), Mixer(env.n, env.state_dim)
    target_agent.load_state_dict(agent.state_dict())
    target_mixer.load_state_dict(mixer.state_dict())
    opt = torch.optim.Adam(list(agent.parameters()) + list(mixer.parameters()), lr=args.lr)
    buf = EpisodeBuffer(args.buffer, T, env.n, env.obs_dim, env.state_dim)

    log, n_updates, t0 = [], 0, time.time()
    print(f"QMIX: n={env.n} extent={args.extent} T={T} steps/episode  orca={args.orca}  "
          f"params agent={sum(p.numel() for p in agent.parameters())} mixer={sum(p.numel() for p in mixer.parameters())}")
    for ep in range(1, args.episodes + 1):
        eps = max(args.eps_end, 1.0 - (1.0 - args.eps_end) * ep / (args.eps_decay * args.episodes))
        O, S, A, R, m = collect_episode(env, agent, eps, rng, T, args.collision_penalty)
        buf.add(O, S, A, R)

        loss_val = float("nan")
        if buf.size >= args.warmup:
            for _ in range(int(args.updates_per_step * T)):
                obs, s, act, r, obs2, s2 = buf.sample(args.batch, rng)
                b = obs.shape[0]
                q = agent(obs.view(-1, env.obs_dim)).view(b, env.n, N_ACTIONS).gather(2, act.unsqueeze(2)).squeeze(2)
                with torch.no_grad():                    # double Q-learning target
                    a2 = agent(obs2.view(-1, env.obs_dim)).view(b, env.n, N_ACTIONS).argmax(2, keepdim=True)
                    q2 = target_agent(obs2.view(-1, env.obs_dim)).view(b, env.n, N_ACTIONS).gather(2, a2).squeeze(2)
                    y = r + args.gamma * target_mixer(q2, s2)
                if args.algo == "iql":                   # independent Q-learning: every drone chases the team reward alone
                    loss = F.smooth_l1_loss(q, (r.unsqueeze(1) + args.gamma * q2))
                else:
                    loss = F.smooth_l1_loss(mixer(q, s), y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(agent.parameters()) + list(mixer.parameters()), 10.0)
                opt.step()
                n_updates += 1
                with torch.no_grad():
                    for tgt, src in ((target_agent, agent), (target_mixer, mixer)):
                        for pt, ps in zip(tgt.parameters(), src.parameters()):
                            pt.mul_(1 - args.tau).add_(args.tau * ps)
                loss_val = loss.item()

        log.append((ep, eps, m["return"], m["FF"], m["CR"], m["final_frac_goal"], loss_val))
        if ep % args.log_every == 0 or ep == 1:
            w = np.array(log[-args.log_every:])
            print(f"ep {ep:4d}  eps {eps:.2f}  return {w[:, 2].mean():7.2f}  FF {w[:, 3].mean():.4f}  "
                  f"CR {w[:, 4].mean():6.2f}  in-goal {w[:, 5].mean():.2f}  loss {np.nanmean(w[:, 6]):.4f}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        if ep % 50 == 0 or ep == args.episodes:
            torch.save({"agent": agent.state_dict(), "obs_dim": env.obs_dim, "args": vars(args)},
                       os.path.join(args.out, "final.pt"))

    np.savetxt(os.path.join(args.out, "log.csv"), np.array(log), delimiter=",",
               header="episode,eps,return,FF,CR,final_frac_goal,loss", comments="")
    print(f"saved {args.out}/final.pt")


# ----------------------------------------------------------------------------- evaluation
def load_agent(path):
    ck = torch.load(path, map_location="cpu")
    agent = AgentNet(ck["obs_dim"])
    agent.load_state_dict(ck["agent"])
    agent.eval()
    return agent


def evaluate(args):
    torch.set_num_threads(1)
    forms = np.load(args.data, allow_pickle=True)["points"] if args.data else None
    n = forms.shape[1] if forms is not None else args.n
    rng = np.random.default_rng(1234)
    agent = load_agent(args.eval) if args.eval else None

    def run(label, policy, use_orca, assignment="hungarian"):
        env = SwarmEnv(n_agents=n, extent=args.extent, safety_filter=ORCA3D(v_max=5.0) if use_orca else None, seed=0)
        ms = []
        for ep in range(args.episodes):
            f = forms[ep % len(forms)] if forms is not None else sample_formation(np.random.default_rng(1000 + ep), n)
            ms.append(run_episode(env, policy, f, seed=ep, assignment=assignment)[0])
        print(f"{label:34s} CR {np.mean([m['CR'] for m in ms]):7.2f}  FF {np.mean([m['FF'] for m in ms]):.4f}  "
              f"CT {np.nanmean([m['CT'] for m in ms]) if any(m['converged'] for m in ms) else float('nan'):5.1f}s  "
              f"conv {np.mean([m['converged'] for m in ms]):.2f}  minsep {min(m['min_separation'] for m in ms):.2f}m", flush=True)

    print(f"evaluation: N={n} extent={args.extent} episodes={args.episodes} "
          f"({'dataset formations' if forms is not None else 'generated formations'})")
    run("scripted, no ORCA", "scripted", False)
    run("ORCA-Only (scripted + ORCA)", "scripted", True)
    run("Rand + ORCA", "scripted", True, assignment="random")
    if agent is not None:
        run("QMIX + ORCA", QMIXPolicy(agent), True)
        run("QMIX only (no ORCA)", QMIXPolicy(agent), False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="", help="checkpoint to evaluate (skips training)")
    ap.add_argument("--compare", action="store_true", help="evaluate the scripted/ORCA baselines only (no checkpoint)")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--extent", type=float, default=30.0)
    ap.add_argument("--data", default="")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--t_max", type=float, default=30.0)
    ap.add_argument("--algo", choices=["qmix", "iql"], default="qmix", help="iql = ablation without the mixing network")
    ap.add_argument("--orca", action="store_true", help="ORCA safety layer inside the training environment")
    ap.add_argument("--out", default="runs/qmix")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--collision_penalty", type=float, default=5.0, help="per step, times the fraction of drones in collision")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--updates_per_step", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.01, help="soft target-network update rate")
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay", type=float, default=0.5, help="fraction of episodes over which eps decays")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.eval or args.compare:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()