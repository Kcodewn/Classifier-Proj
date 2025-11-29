# main.py
# -------------------------------------------------------------------
# This script loads ONE ASCII image (digit or face),
# extracts features, loads a trained model from disk,
# and prints the predicted label.
#
# Usage:
#   python main.py <dataset> <feature_type> <image_file> <model_file>
#
#   <dataset>      : "digit" or "face"
#   <feature_type> : for digits -> "raw" or "blocks"
#                    for faces  -> "raw" or "regions"
#   <image_file>   : path to a text file containing ONE image
#   <model_file>   : path to a .pkl file with a trained model
# -------------------------------------------------------------------

import sys       # For reading command-line arguments
import pickle    # For loading the trained model from a .pkl file

import numpy as np

from data_loader import load_ascii_images
from features import (
    digit_features_raw,
    digit_features_blocks,
    face_features_raw,
    face_features_regions,
)

# -------------------------------------------------------------------
# Constants for image sizes (must match your datasets)
# -------------------------------------------------------------------
DIGIT_WIDTH = 28
DIGIT_HEIGHT = 28

FACE_WIDTH = 60
FACE_HEIGHT = 70


# -------------------------------------------------------------------
# Select the correct feature function based on dataset & name
# -------------------------------------------------------------------
def get_feature_function(dataset, feature_type):
    """
    Returns the appropriate feature extraction function
    based on the dataset ("digit" or "face") and the feature_type string.
    """

    if dataset == "digit":
        if feature_type == "raw":
            return digit_features_raw
        elif feature_type == "blocks":
            return digit_features_blocks
        else:
            raise ValueError("Unknown feature_type for digits: " + feature_type)

    elif dataset == "face":
        if feature_type == "raw":
            return face_features_raw
        elif feature_type == "regions":
            return face_features_regions
        else:
            raise ValueError("Unknown feature_type for faces: " + feature_type)

    else:
        raise ValueError("Unknown dataset: " + dataset)


# -------------------------------------------------------------------
# Load a single image (ASCII) as a 2D array
# -------------------------------------------------------------------
def load_single_image(image_file, dataset):
    """
    Loads ONE image from a text file, using the correct width/height
    depending on whether it's a digit or face.

    The image_file should contain exactly H lines of ASCII art,
    where H is the height for that dataset.
    """

    if dataset == "digit":
        width = DIGIT_WIDTH
        height = DIGIT_HEIGHT
    elif dataset == "face":
        width = FACE_WIDTH
        height = FACE_HEIGHT
    else:
        raise ValueError("Unknown dataset: " + dataset)

    # We call load_ascii_images with num_images=1
    images = load_ascii_images(
        image_file=image_file,
        num_images=1,
        width=width,
        height=height,
    )

    # images has shape (1, H, W); we return images[0] with shape (H, W)
    return images[0]


# -------------------------------------------------------------------
# Load a trained model from disk
# -------------------------------------------------------------------
def load_model(model_file):
    """
    Loads a trained model object (NaiveBayes or Perceptron)
    from a pickle file.
    """
    with open(model_file, "rb") as f:
        model = pickle.load(f)
    return model


# -------------------------------------------------------------------
# Classify a single image
# -------------------------------------------------------------------
def classify_image(dataset, feature_type, image_file, model_file):
    """
    High-level function that:
      - loads a single ASCII image,
      - extracts the chosen features,
      - loads the model,
      - computes the prediction,
      - and prints the result.
    """

    # 1. Pick the right feature function
    feature_func = get_feature_function(dataset, feature_type)

    # 2. Load the single image (2D array)
    image = load_single_image(image_file, dataset)

    # 3. Extract features -> 1D vector
    features = feature_func(image)      # shape (D,)
    X = np.array([features])           # shape (1, D) for model.predict

    # 4. Load trained model
    model = load_model(model_file)

    # 5. Predict label (model returns array of shape (1,))
    prediction = model.predict(X)[0]

    # 6. Print results nicely
    print("\n==============================")
    print("Dataset      :", dataset)
    print("Feature type :", feature_type)
    print("Image file   :", image_file)
    print("Model file   :", model_file)
    print("------------------------------")
    print("Predicted label:", prediction)
    print("==============================\n")


# -------------------------------------------------------------------
# Command-line entry point
# -------------------------------------------------------------------
if __name__ == "__main__":
    # We expect exactly 4 arguments after the script name:
    #   1. dataset
    #   2. feature_type
    #   3. image_file
    #   4. model_file
    if len(sys.argv) != 5:
        print("Usage: python main.py <dataset> <feature_type> <image_file> <model_file>")
        print("  <dataset>      : 'digit' or 'face'")
        print("  <feature_type> : digits -> 'raw' or 'blocks'; faces -> 'raw' or 'regions'")
        sys.exit(1)

    dataset = sys.argv[1]       # "digit" or "face"
    feature_type = sys.argv[2]  # e.g. "raw", "blocks", "regions"
    image_file = sys.argv[3]    # path to ASCII image file
    model_file = sys.argv[4]    # path to .pkl model file

    classify_image(dataset, feature_type, image_file, model_file)
