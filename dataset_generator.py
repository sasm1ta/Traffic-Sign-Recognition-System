"""
dataset_generator.py
---------------------
Procedurally generates a 12-class synthetic traffic-sign image dataset.

Why synthetic? The official GTSRB benchmark is hosted on a server that isn't
reachable from every environment, and this project needs *exact, repeatable
control* over how each test image is degraded (Section: degradation.py) —
which a self-generated, seeded dataset gives for free. Swap `make_dataset()`
for a real-image loader later; every other module is unaffected.
"""
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMG_SIZE = 64

CLASS_NAMES = [
    "Stop",
    "Speed Limit 30",
    "Speed Limit 60",
    "Speed Limit 90",
    "No Entry",
    "Yield",
    "No Parking",
    "Pedestrian Crossing",
    "Turn Right Ahead",
    "Turn Left Ahead",
    "Priority Road",
    "Roundabout",
]
NUM_CLASSES = len(CLASS_NAMES)


def _rand_bg(size):
    """Random road/sky-ish noisy background so the sign isn't on a blank canvas."""
    base = np.random.randint(60, 200, size=3)
    bg = np.ones((size, size, 3), dtype=np.uint8) * base
    noise = np.random.randint(-25, 25, (size, size, 3))
    bg = np.clip(bg.astype(int) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(bg)


def _draw_sign(cls_idx, size=IMG_SIZE):
    img = _rand_bg(size)
    d = ImageDraw.Draw(img)
    m = size // 8
    box = [m, m, size - m, size - m]
    cx, cy, r = size // 2, size // 2, size // 2 - m

    try:
        font = ImageFont.load_default(size=int(size * 0.32))
    except TypeError:
        font = ImageFont.load_default()

    def text_center(txt, fill="white"):
        bbox = d.textbbox((0, 0), txt, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text((cx - w / 2 - bbox[0], cy - h / 2 - bbox[1]), txt, fill=fill, font=font)

    name = CLASS_NAMES[cls_idx]

    if name == "Stop":
        pts = [(cx + r * np.cos(np.pi / 8 + i * np.pi / 4), cy + r * np.sin(np.pi / 8 + i * np.pi / 4)) for i in range(8)]
        d.polygon(pts, fill=(200, 20, 20), outline="white")
        text_center("STOP")

    elif name.startswith("Speed Limit"):
        d.ellipse(box, fill="white", outline=(200, 20, 20), width=max(2, size // 12))
        text_center(name.split()[-1], fill="black")

    elif name == "No Entry":
        d.ellipse(box, fill=(200, 20, 20), outline="white", width=2)
        d.rectangle([cx - r * 0.6, cy - r * 0.18, cx + r * 0.6, cy + r * 0.18], fill="white")

    elif name == "Yield":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill="white", outline=(200, 20, 20))
        d.polygon([(cx, cy - r * 0.55), (cx - r * 0.55, cy + r * 0.7), (cx + r * 0.55, cy + r * 0.7)], fill=(200, 20, 20))

    elif name == "No Parking":
        d.ellipse(box, fill=(40, 80, 200), outline=(200, 20, 20), width=max(2, size // 14))
        d.line([cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.6], fill=(200, 20, 20), width=max(2, size // 10))

    elif name == "Pedestrian Crossing":
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=(240, 210, 40), outline="black")
        hx, hy = cx, cy + r * 0.1
        d.ellipse([hx - 4, hy - 22, hx + 4, hy - 14], fill="black")
        d.line([hx, hy - 14, hx, hy + 6], fill="black", width=3)
        d.line([hx, hy - 8, hx - 10, hy], fill="black", width=3)
        d.line([hx, hy - 8, hx + 10, hy], fill="black", width=3)
        d.line([hx, hy + 6, hx - 8, hy + 20], fill="black", width=3)
        d.line([hx, hy + 6, hx + 8, hy + 20], fill="black", width=3)

    elif name in ("Turn Right Ahead", "Turn Left Ahead"):
        d.ellipse(box, fill=(40, 80, 200), outline="white", width=2)
        flip = -1 if "Left" in name else 1
        d.line([cx - flip * r * 0.5, cy, cx + flip * r * 0.3, cy], fill="white", width=max(3, size // 10))
        ax, ay = cx + flip * r * 0.3, cy
        d.polygon([(ax, ay - 10), (ax, ay + 10), (ax + flip * 14, ay)], fill="white")

    elif name == "Priority Road":
        d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=(240, 210, 40), outline="black")
        ir = r * 0.55
        d.polygon([(cx, cy - ir), (cx + ir, cy), (cx, cy + ir), (cx - ir, cy)], fill="white")

    elif name == "Roundabout":
        d.ellipse(box, fill=(40, 80, 200), outline="white", width=2)
        d.arc([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], 20, 300, fill="white", width=4)
        d.polygon([(cx + r * 0.55, cy - r * 0.1), (cx + r * 0.55, cy + r * 0.15), (cx + r * 0.75, cy + r * 0.02)], fill="white")

    # small random rotation + scale + brightness jitter for natural variability
    angle = random.uniform(-12, 12)
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=tuple(np.random.randint(60, 200, 3).tolist()))
    scale = random.uniform(0.9, 1.05)
    new_size = int(size * scale)
    img = img.resize((new_size, new_size)).resize((size, size))

    arr = np.array(img).astype(np.float32)
    arr *= random.uniform(0.85, 1.15)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_dataset(n_per_class_train=100, n_per_class_test=30, seed=42):
    """Returns (X_train, y_train), (X_test, y_test) as shuffled numpy arrays."""
    random.seed(seed)
    np.random.seed(seed)
    X_train, y_train, X_test, y_test = [], [], [], []
    for c in range(NUM_CLASSES):
        for _ in range(n_per_class_train):
            X_train.append(_draw_sign(c))
            y_train.append(c)
        for _ in range(n_per_class_test):
            X_test.append(_draw_sign(c))
            y_test.append(c)

    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)

    # shuffle: images are generated in class-major blocks, and several downstream
    # tools (e.g. Keras validation_split) take a contiguous tail slice, which
    # would otherwise skew the split toward the last classes only.
    tr_perm = np.random.permutation(len(X_train))
    X_train, y_train = X_train[tr_perm], y_train[tr_perm]
    te_perm = np.random.permutation(len(X_test))
    X_test, y_test = X_test[te_perm], y_test[te_perm]

    return (X_train, y_train), (X_test, y_test)
