"""
make_dataset.py: synthetic (image, 3D point cloud) pairs for the formation encoder.

Each sample:
    image  : (H, W, 3) uint8   white shape on black background
    points : (N, 3)    float32 in [-1, 1]   (x right, y up, z depth/bulge)
    label  : int                class id (see CLASSES)

Usage:
    python data/make_dataset.py --n_samples 5000 --n_points 100 --out data/processed --preview
"""
import argparse
import os

import cv2
import numpy as np

CLASSES = ["geometric", "flag", "religious", "text", "person"]


# --------------------------------------------------------------------------
# Shape drawers. Each takes (S, rng) and returns a uint8 mask (S, S), 0 or 255.
# Shapes are drawn centred and inside ~0.4*S so augmentation doesn't clip them.
# --------------------------------------------------------------------------
def _blank(S):
    return np.zeros((S, S), np.uint8)


def _fill(S, pts):
    m = _blank(S)
    cv2.fillPoly(m, [np.round(np.array(pts)).astype(np.int32)], 255)
    return m


def _regular_polygon(S, n, start_deg=-90.0):
    R = 0.38 * S
    a = np.deg2rad(start_deg + np.arange(n) * 360.0 / n)
    return np.stack([S / 2 + R * np.cos(a), S / 2 + R * np.sin(a)], axis=1)


def circle(S, rng):
    m = _blank(S)
    cv2.circle(m, (S // 2, S // 2), int(0.36 * S), 255, -1)
    return m


def triangle(S, rng):
    return _fill(S, _regular_polygon(S, 3))


def square(S, rng):
    return _fill(S, _regular_polygon(S, 4, start_deg=-45))


def pentagon(S, rng):
    return _fill(S, _regular_polygon(S, 5))


def hexagon(S, rng):
    return _fill(S, _regular_polygon(S, 6, start_deg=0))


def star(S, rng):
    R, r = 0.40 * S, 0.17 * S
    pts = []
    for i in range(10):
        rad = R if i % 2 == 0 else r
        a = np.deg2rad(-90 + i * 36)
        pts.append([S / 2 + rad * np.cos(a), S / 2 + rad * np.sin(a)])
    return _fill(S, pts)


def heart(S, rng):
    t = np.linspace(0, 2 * np.pi, 200)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    k = 0.38 * S / 17.0
    return _fill(S, np.stack([S / 2 + k * x, S / 2 - k * y - 0.02 * S], axis=1))


def arrow(S, rng):
    u = S / 100.0
    pts = [(10, 38), (55, 38), (55, 18), (92, 50), (55, 82), (55, 62), (10, 62)]
    return _fill(S, [(x * u, y * u) for x, y in pts])


def latin_cross(S, rng):
    u = S / 100.0
    m = _blank(S)
    cv2.rectangle(m, (int(43 * u), int(10 * u)), (int(57 * u), int(90 * u)), 255, -1)
    cv2.rectangle(m, (int(24 * u), int(30 * u)), (int(76 * u), int(44 * u)), 255, -1)
    return m


def crescent(S, rng):
    m = _blank(S)
    cv2.circle(m, (S // 2, S // 2), int(0.36 * S), 255, -1)
    cv2.circle(m, (int(S / 2 + 0.14 * S), S // 2), int(0.30 * S), 0, -1)
    return m


def star_of_david(S, rng):
    up = _regular_polygon(S, 3, start_deg=-90)
    down = _regular_polygon(S, 3, start_deg=90)
    return cv2.bitwise_or(_fill(S, up), _fill(S, down))


def dharma_wheel(S, rng):
    m = _blank(S)
    c, R = S // 2, int(0.38 * S)
    cv2.circle(m, (c, c), R, 255, max(3, int(0.05 * S)))
    cv2.circle(m, (c, c), int(0.07 * S), 255, -1)
    for k in range(8):
        a = k * np.pi / 4
        p2 = (int(c + R * np.cos(a)), int(c + R * np.sin(a)))
        cv2.line(m, (c, c), p2, 255, max(3, int(0.035 * S)))
    return m


def nepal_flag(S, rng):
    w, h = 0.55 * S, 0.70 * S
    x0, y0 = (S - w) / 2, (S - h) / 2
    unit = [(0, 0), (1.0, 0.46), (0.40, 0.46), (1.0, 1.0), (0, 1.0)]
    return _fill(S, [(x0 + px * w, y0 + py * h) for px, py in unit])


def wavy_flag(S, rng):
    w, h = 0.70 * S, 0.45 * S
    x0, y0 = (S - w) / 2 + 0.03 * S, (S - h) / 2
    xs = np.linspace(0, 1, 60)
    amp = 0.05 * S
    top = [(x0 + x * w, y0 + amp * np.sin(2 * np.pi * 1.5 * x)) for x in xs]
    bot = [(x0 + x * w, y0 + h + amp * np.sin(2 * np.pi * 1.5 * x)) for x in xs[::-1]]
    m = _fill(S, top + bot)
    cv2.line(m, (int(x0), int(y0 - 0.05 * S)), (int(x0), int(0.92 * S)), 255, max(3, int(0.03 * S)))
    return m


def pennant(S, rng):
    u = S / 100.0
    m = _fill(S, [(25 * u, 18 * u), (82 * u, 36 * u), (25 * u, 54 * u)])
    cv2.line(m, (int(25 * u), int(10 * u)), (int(25 * u), int(90 * u)), 255, max(3, int(0.03 * S)))
    return m


_FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def letter(S, rng):
    ch = _LETTERS[rng.integers(len(_LETTERS))]
    font = _FONTS[rng.integers(len(_FONTS))]
    thick = int(rng.integers(max(6, S // 28), max(8, S // 16)))
    (tw, th), base = cv2.getTextSize(ch, font, 1.0, thick)
    scale = 0.62 * S / max(tw, th)
    (tw, th), base = cv2.getTextSize(ch, font, scale, thick)
    m = _blank(S)
    cv2.putText(m, ch, (int((S - tw) / 2), int((S + th) / 2)), font, scale, 255, thick, cv2.LINE_AA)
    return m


def person(S, rng):
    """Thick stick-figure silhouette with random arm/leg angles."""
    m = _blank(S)
    t = max(5, int(0.055 * S))
    cx = S // 2
    head_r = int(0.075 * S)
    head_y = int(0.17 * S)
    neck_y = head_y + head_r
    hip_y = int(0.56 * S)
    sh_y = neck_y + int(0.05 * S)
    arm_len, leg_len = 0.24 * S, 0.30 * S

    cv2.circle(m, (cx, head_y), head_r, 255, -1)
    cv2.line(m, (cx, neck_y), (cx, hip_y), 255, int(t * 1.6))

    def limb(origin, length, ang_deg):
        a = np.deg2rad(ang_deg)
        end = (int(origin[0] + length * np.sin(a)), int(origin[1] + length * np.cos(a)))
        cv2.line(m, origin, end, 255, t)

    limb((cx, sh_y), arm_len, rng.uniform(25, 150))     # right arm (0 = straight down)
    limb((cx, sh_y), arm_len, -rng.uniform(25, 150))    # left arm
    limb((cx, hip_y), leg_len, rng.uniform(8, 28))
    limb((cx, hip_y), leg_len, -rng.uniform(8, 28))
    return m


SHAPES = {
    "geometric": [circle, triangle, square, pentagon, hexagon, star, heart, arrow],
    "flag": [nepal_flag, wavy_flag, pennant],
    "religious": [latin_cross, crescent, star_of_david, dharma_wheel],
    "text": [letter],
    "person": [person],
}


# --------------------------------------------------------------------------
# Augmentation, sampling, depth
# --------------------------------------------------------------------------
def augment(mask, rng):
    S = mask.shape[0]
    angle = rng.uniform(-20, 20)
    scale = rng.uniform(0.80, 1.15)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), angle, scale)
    M[:, 2] += rng.uniform(-0.06, 0.06, size=2) * S
    out = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_LINEAR)
    return ((out > 127) * 255).astype(np.uint8)


def farthest_point_sampling(xy, n, rng, max_candidates=4000):
    """Pick n well-spread points from candidate pixels (avoids clumps/gaps)."""
    if len(xy) > max_candidates:
        xy = xy[rng.choice(len(xy), max_candidates, replace=False)]
    f = xy.astype(np.float32)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(len(f))
    d = np.full(len(f), np.inf, dtype=np.float32)
    for i in range(1, n):
        d = np.minimum(d, ((f - f[idx[i - 1]]) ** 2).sum(1))
        idx[i] = d.argmax()
    return xy[idx]


def mask_to_points(mask, n_points, depth_scale, rng):
    """Mask -> (N, 3) points in [-1, 1]. z bulges toward the shape's centre."""
    S = mask.shape[0]
    ys, xs = np.where(mask > 0)
    xy = np.stack([xs, ys], axis=1)
    px = farthest_point_sampling(xy, n_points, rng)

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    d = dist[px[:, 1], px[:, 0]] / max(dist.max(), 1e-6)       # 0 (edge) .. 1 (centre)
    z = depth_scale * (2.0 * d - 1.0)

    x = px[:, 0] / (S - 1) * 2 - 1
    y = -(px[:, 1] / (S - 1) * 2 - 1)                          # flip: up is positive
    return np.stack([x, y, z], axis=1).astype(np.float32)


def make_sample(cls_id, S, n_points, depth_scale, rng):
    fns = SHAPES[CLASSES[cls_id]]
    while True:
        fn = fns[rng.integers(len(fns))]
        mask = augment(fn(S, rng), rng)
        if (mask > 0).sum() >= 3 * n_points:                    # enough pixels to sample from
            break
    pts = mask_to_points(mask, n_points, depth_scale, rng)
    img = np.repeat(mask[:, :, None], 3, axis=2)
    return img, pts, fn.__name__


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def save_preview(images, points, labels, names, path, k=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = min(k, len(images))
    S = images.shape[1]
    fig = plt.figure(figsize=(2.6 * k, 5.4))
    for i in range(k):
        ax = fig.add_subplot(2, k, i + 1)
        ax.imshow(images[i])
        px = (points[i, :, 0] + 1) / 2 * (S - 1)
        py = (1 - points[i, :, 1]) / 2 * (S - 1)
        ax.scatter(px, py, s=8, c="orange")
        ax.set_title(f"{CLASSES[labels[i]]}\n{names[i]}", fontsize=8)
        ax.axis("off")
        ax3 = fig.add_subplot(2, k, k + i + 1, projection="3d")
        ax3.scatter(points[i, :, 0], points[i, :, 2], points[i, :, 1], s=8, c=points[i, :, 2], cmap="viridis")
        ax3.set_xlim(-1, 1); ax3.set_ylim(-1, 1); ax3.set_zlim(-1, 1)
        ax3.set_xlabel("x"); ax3.set_ylabel("z"); ax3.set_zlabel("y")
        ax3.tick_params(labelsize=5)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=5000)
    ap.add_argument("--n_points", type=int, default=100)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--depth_scale", type=float, default=0.4, help="z range is +/- this value")
    ap.add_argument("--out", type=str, default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preview", action="store_true", help="save preview.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    images = np.empty((args.n_samples, args.size, args.size, 3), np.uint8)
    points = np.empty((args.n_samples, args.n_points, 3), np.float32)
    labels = np.empty(args.n_samples, np.int64)
    names = []

    for i in range(args.n_samples):
        c = i % len(CLASSES)                                    # balanced classes
        images[i], points[i], nm = make_sample(c, args.size, args.n_points, args.depth_scale, rng)
        labels[i] = c
        names.append(nm)
        if (i + 1) % 500 == 0:
            print(f"generated {i + 1}/{args.n_samples}")

    assert points.min() >= -1.0 and points.max() <= 1.0, "points out of [-1, 1]"

    perm = rng.permutation(args.n_samples)
    n_tr, n_va = int(0.70 * args.n_samples), int(0.15 * args.n_samples)
    splits = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    names = np.array(names)

    for split, idx in splits.items():
        np.savez_compressed(
            os.path.join(args.out, f"{split}.npz"),
            images=images[idx], points=points[idx], labels=labels[idx], shape_names=names[idx],
            classes=np.array(CLASSES),
        )
        print(f"{split}: {len(idx)} samples")

    if args.preview:
        idx = splits["train"][:6]
        save_preview(images[idx], points[idx], labels[idx], names[idx], os.path.join(args.out, "preview.png"))
        print("saved preview.png")


if __name__ == "__main__":
    main()