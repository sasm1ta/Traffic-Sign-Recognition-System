"""
feature_extraction.py
----------------------
Converts raw RGB images into fixed-length numeric feature vectors that
classical ML algorithms (which do not consume raw pixels the way a CNN does)
can be trained on.

Two complementary, well-established handcrafted descriptors are combined:
  - HOG (Histogram of Oriented Gradients): captures shape/edge structure
    (octagon vs triangle vs circle vs diamond, digit/icon strokes).
  - Colour histogram (8x8x8 bins over RGB): captures the colour signature
    (red border, blue circle, yellow diamond) that HOG alone ignores.
"""
import numpy as np
import cv2
from skimage.feature import hog
from skimage.color import rgb2gray


def extract_features(X):
    """X: array of (H, W, 3) uint8 images -> array of shape (N, D) float features."""
    feats = []
    for img in X:
        gray = rgb2gray(img)
        hog_f = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(np.concatenate([hog_f, hist]))
    return np.array(feats)
