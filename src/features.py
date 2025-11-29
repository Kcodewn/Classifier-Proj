# features.py
# -------------------------------------------------------------------
# Feature extraction functions for digit and face images.
#
# Each image is a 2D numpy array of 0/1 values:
#   0 = background
#   1 = ink / edge
#
# We provide:
#   - digit_features_raw(image)
#   - digit_features_blocks(image)
#   - face_features_raw(image)
#   - face_features_regions(image)
#
# All functions return a 1D numpy array of features (0/1 or floats).
# -------------------------------------------------------------------

import numpy as np


# -------------------------------------------------------------------
# Helper: flatten image into a 1D vector
# -------------------------------------------------------------------
def flatten_image(image: np.ndarray) -> np.ndarray:
    """
    Convert a 2D image array of shape (H, W) into a 1D vector of length H*W.
    """
    return image.ravel().astype(np.int8)


# -------------------------------------------------------------------
# Helper: block-density features
# -------------------------------------------------------------------
def block_density_features(
    image: np.ndarray,
    num_rows: int,
    num_cols: int,
    threshold: float = 0.2,
) -> np.ndarray:
    """
    Split the image into a grid of (num_rows x num_cols) blocks.

    For each block:
        - compute the fraction of pixels that are ink (value 1)
        - if density > threshold -> feature = 1, else 0

    Returns:
        1D numpy array of length num_rows * num_cols with 0/1 features.
    """
    H, W = image.shape
    block_h = H // num_rows
    block_w = W // num_cols

    features = []

    for r in range(num_rows):
        for c in range(num_cols):
            start_row = r * block_h
            end_row = (r + 1) * block_h if r < num_rows - 1 else H

            start_col = c * block_w
            end_col = (c + 1) * block_w if c < num_cols - 1 else W

            block = image[start_row:end_row, start_col:end_col]
            total_pixels = block.size

            if total_pixels == 0:
                features.append(0)
                continue

            ink_pixels = np.sum(block)
            density = ink_pixels / total_pixels

            features.append(1 if density > threshold else 0)

    return np.array(features, dtype=np.int8)


# -------------------------------------------------------------------
# DIGIT FEATURES
# -------------------------------------------------------------------
def digit_features_raw(image: np.ndarray) -> np.ndarray:
    """
    Feature set 1 for digits: raw pixels (flattened).

    Input:
        image: 2D array (e.g., 28x28) with values 0/1.
    Output:
        1D vector of length H*W.
    """
    return flatten_image(image)


def digit_features_blocks(image: np.ndarray) -> np.ndarray:
    """
    Feature set 2 for digits: block-density features.

    Divide the image into a 4x4 grid (16 blocks) and mark each block as 1
    if its ink density is above a threshold, else 0.
    """
    num_rows = 4
    num_cols = 4
    return block_density_features(image, num_rows, num_cols, threshold=0.2)


# -------------------------------------------------------------------
# FACE FEATURES
# -------------------------------------------------------------------
def face_features_raw(image: np.ndarray) -> np.ndarray:
    """
    Feature set 1 for faces: raw pixels (flattened).

    Input:
        image: 2D array (e.g., 70x60) with values 0/1.
    Output:
        1D vector of length H*W.
    """
    return flatten_image(image)


def face_features_regions(image: np.ndarray) -> np.ndarray:
    """
    Feature set 2 for faces: large region features.

    We create 4 features based on ink density in:
        - upper half of the image
        - lower half of the image
        - left half of the image
        - right half of the image

    Each region's feature is 1 if its ink density > threshold, else 0.
    """
    H, W = image.shape
    mid_row = H // 2
    mid_col = W // 2

    upper = image[0:mid_row, :]
    lower = image[mid_row:H, :]
    left = image[:, 0:mid_col]
    right = image[:, mid_col:W]

    regions = [upper, lower, left, right]
    features = []
    threshold = 0.15

    for region in regions:
        total_pixels = region.size
        if total_pixels == 0:
            features.append(0)
            continue

        ink_pixels = np.sum(region)
        density = ink_pixels / total_pixels
        features.append(1 if density > threshold else 0)

    return np.array(features, dtype=np.int8)
