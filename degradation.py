"""
degradation.py
---------------
Simulates real-world image-quality problems on demand:
  - Gaussian blur   -> camera defocus / motion blur
  - Low-light       -> gamma-style brightness reduction + sensor noise (dusk/night)
"""
import numpy as np
import cv2

BLUR_LEVELS = {"Mild Blur": 3, "Moderate Blur": 7, "Severe Blur": 13}
LOWLIGHT_LEVELS = {"Mild Low-Light": 0.55, "Moderate Low-Light": 0.32, "Severe Low-Light": 0.15}


def apply_blur(img, ksize):
    if ksize <= 1:
        return img
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def apply_low_light(img, factor, noise_std=6):
    dark = img.astype(np.float32) * factor
    noise = np.random.normal(0, noise_std, img.shape)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def degrade_batch(X, kind, level_value):
    """kind: 'blur' | 'lowlight' | None (returns X unchanged)."""
    if kind == "blur":
        return np.array([apply_blur(im, level_value) for im in X])
    elif kind == "lowlight":
        return np.array([apply_low_light(im, level_value) for im in X])
    return X
