"""
pipeline.py: everything the website backend does, as plain functions (no web code here).

    image bytes --preprocess--> 224x224 mask --encoder (or mask sampling)--> N x 3 targets
                --Hungarian (inside SwarmEnv.reset)--> QMIX or scripted controller + ORCA --> trajectories

Used by server.py and web/export_trajectories.py.
"""
import base64
import os

import cv2
import numpy as np

from data.make_dataset import mask_to_points
from sim.orca import ORCA3D
from sim.swarm_env import SwarmEnv, scripted_actions

SIZE = 224          # must match data/make_dataset.py --size, the size the encoder is trained on
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- image -> mask
def preprocess(data: bytes, size: int = SIZE, fill: bool = False) -> np.ndarray:
    """Any picture -> clean white-shape-on-black mask (uint8 0/255), cropped to the shape and centred.

    Polarity is guessed from the border: if the border is brighter than the middle the picture is
    a dark shape on a light page, so it is inverted. Transparent PNGs use their alpha channel.
    """
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("Could not read that file as an image.")
    if arr.ndim == 2:
        gray = arr
    elif arr.shape[2] == 4 and arr[:, :, 3].min() < 250:
        gray = arr[:, :, 3]                                         # transparent background: alpha is the shape
    else:
        gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    k = 512 / max(h, w)
    if k < 1:
        gray = cv2.resize(gray, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:                                         # white border -> shape is the dark part
        mask = 255 - mask
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if fill:                                                        # outline drawings (a ring, a star outline): fill the inside
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, cnts, -1, 255, thickness=cv2.FILLED)
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        raise ValueError("No shape found. Use a bold shape that clearly stands out from the background.")
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]        # crop, then pad to a square with a margin
    side = int(max(mask.shape) * 1.15)
    sq = np.zeros((side, side), np.uint8)
    y0, x0 = (side - mask.shape[0]) // 2, (side - mask.shape[1]) // 2
    sq[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
    out = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
    return ((out > 127) * 255).astype(np.uint8)


def mask_png_b64(mask) -> str:
    ok, buf = cv2.imencode(".png", mask)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


# ----------------------------------------------------------------------------- models
class Models:
    """Loads the optional checkpoints once. Missing files are fine: the pipeline falls back."""

    def __init__(self, encoder_path="runs/encoder/best.pt", qmix_path="runs/qmix_orca_long/final.pt"):
        import torch
        torch.set_num_threads(2)
        self.torch = torch
        self.encoder, self.encoder_n, self.encoder_path = None, None, encoder_path
        if os.path.exists(encoder_path):
            from models.encoder import FormationEncoder
            ck = torch.load(encoder_path, map_location="cpu")
            self.encoder_n = int(ck["n_points"])
            self.encoder = FormationEncoder(self.encoder_n, pretrained=False)
            self.encoder.load_state_dict(ck["model"])
            self.encoder.eval()
        self.agent = None
        if os.path.exists(qmix_path):
            from train_qmix import load_agent
            self.agent = load_agent(qmix_path)

    def status(self):
        return {"encoder": self.encoder is not None, "encoder_points": self.encoder_n, "qmix": self.agent is not None}

    def targets(self, mask, n, depth, seed, source="mask"):
        """Returns (N x 3 formation in [-1, 1], source). Encoder only if it was trained for exactly this N."""
        if source == "encoder" and self.encoder is not None and self.encoder_n == n:
            x = np.repeat(mask[:, :, None], 3, axis=2).astype(np.float32) / 255.0
            x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
            with self.torch.no_grad():
                p = self.encoder(self.torch.from_numpy(x))[0].numpy()
            return p.astype(np.float32), "encoder"
        rng = np.random.default_rng(seed)
        return mask_to_points(mask, n, depth, rng), "mask"


# ----------------------------------------------------------------------------- simulation
def extent_for(n: int) -> float:
    return 50.0 * np.sqrt(n / 100.0)          # keeps the closest targets ~1.8 m apart (see evaluate.py)


def dm(a):
    return np.round(np.asarray(a) * 10).astype(int).ravel().tolist()


class HybridPolicy:
    """QMIX for the flight and avoidance, scripted controller for the final approach.

    Why: a QMIX policy that picks one of 27 headings cannot settle on a point; alone it left 1% of
    drones in position and jittered ~2.7x more than ORCA-only (measured, N=100). Within `handoff`
    metres of its target a drone is steered by the scripted controller instead, and QMIX commands are
    low-pass filtered (`alpha`) to cut jitter. ORCA still runs on top of both.
    """

    def __init__(self, qmix, handoff=15.0, alpha=0.3):
        self.q, self.handoff, self.alpha, self.prev = qmix, handoff, alpha, None

    def __call__(self, env, obs):
        c = self.q(env, obs)
        if self.prev is not None:
            c = self.alpha * c + (1 - self.alpha) * self.prev
        self.prev = c
        near = np.linalg.norm(env.targets - env.pos, axis=1) < self.handoff
        if near.any():
            c = c.copy()
            c[near] = scripted_actions(env)[near]
        return c


def simulate(formation, controller="orca", agent=None, extent=None, seed=0, t_max=60.0, every=2, name="Upload"):
    """Fly one formation. controller: 'orca' (scripted + ORCA) or 'qmix' (learned headings + ORCA)."""
    from train_qmix import QMIXPolicy
    n = len(formation)
    extent = extent or extent_for(n)
    env = SwarmEnv(n_agents=n, extent=extent, t_max=t_max, safety_filter=ORCA3D(v_max=5.0, seed=seed),
                   end_on_success=False, seed=seed)
    obs, _ = env.reset(seed=seed, formation=formation)           # Hungarian assignment happens here
    policy = HybridPolicy(QMIXPolicy(agent)) if (controller == "qmix" and agent is not None) else None
    frames, col = [dm(env.pos)], [0]
    done, step = False, 0
    while not done:
        a = policy(env, obs) if policy else scripted_actions(env)
        obs, _, term, trunc, _ = env.step(a)
        done = term or trunc or (env.ct is not None and env.t >= env.ct + 4.0)
        step += 1
        if step % every == 0 or done:
            frames.append(dm(env.pos))
            col.append(int(env.collision_events))
    m = env.metrics()
    return {"name": name, "frames": frames, "col": col, "targets": dm(env.targets),
            "metrics": {"time_to_form": None if np.isnan(m["CT"]) else round(float(m["CT"]), 1),
                        "contacts": int(env.collision_events), "final_in_position": round(float(m["final_frac_goal"]), 2),
                        "unavoidable_pairs": int(m["n_unavoidable_pairs"])}}


def fly_image(models: Models, data: bytes, n=100, controller="orca", depth=0.12, seed=0, source="mask", fill=False):
    mask = preprocess(data, fill=fill)
    formation, source = models.targets(mask, n, depth, seed, source)
    used = "qmix" if (controller == "qmix" and models.agent is not None) else "orca"
    shape = simulate(formation, used, models.agent, seed=seed)
    return {"version": 1, "n": n, "dt": 0.4, "extent": extent_for(n), "units": "decimetres, z up", "shapes": [shape],
            "source": source, "controller": used, "preview": mask_png_b64(mask)}