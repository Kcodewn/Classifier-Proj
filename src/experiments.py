import time               # To measure runtime
import numpy as np        # For arrays and math

from data_loader import load_images, load_labels
from features import (
    digit_features_raw,
    digit_features_blocks,
    face_features_raw,
    face_features_regions,
)
from naive_bayes import NaiveBayes
from perceptron import Perceptron


# -------------------------------------------------------------------
# 1. Helper: count how many labels are in a label file
# -------------------------------------------------------------------
def count_labels(label_file):
    """
    Count how many non-empty lines are in a label file.
    Each line corresponds to one example.

    This way we don't have to hard-code dataset sizes.
    """
    count = 0
    with open(label_file, 'r') as f:
        for line in f:
            if line.strip() != '':
                count += 1
    return count


# -------------------------------------------------------------------
# 2. Dataset loading wrappers
# -------------------------------------------------------------------
# These functions load TRAIN and TEST splits for digits and faces.
# Adjust the file paths if your directory structure is different.
# -------------------------------------------------------------------

# Constants for image sizes (from your dataset)
DIGIT_WIDTH = 28
DIGIT_HEIGHT = 28

FACE_WIDTH = 60
FACE_HEIGHT = 70


def load_digit_data():
    """
    Load digit training and test data (images + labels).

    Assumes files similar to:
        digitdata/trainingimages
        digitdata/traininglabels
        digitdata/testimages
        digitdata/testlabels

    Returns:
        (train_images, train_labels, test_images, test_labels)
    """
    # ---- Adjust these paths if needed ----
    train_images_file = "../digitdata/trainingimages"
    train_labels_file = "../digitdata/traininglabels"
    test_images_file  = "../digitdata/testimages"
    test_labels_file  = "../digitdata/testlabels"
    # --------------------------------------

    # Count how many training and test examples we have
    num_train = count_labels(train_labels_file)
    num_test = count_labels(test_labels_file)

    # Load training images and labels
    train_images = load_images(
        train_images_file,
        num_images=num_train,
        width=DIGIT_WIDTH,
        height=DIGIT_HEIGHT
    )
    train_labels = load_labels(train_labels_file, num_images=num_train)

    # Load test images and labels
    test_images = load_images(
        test_images_file,
        num_images=num_test,
        width=DIGIT_WIDTH,
        height=DIGIT_HEIGHT
    )
    test_labels = load_labels(test_labels_file, num_images=num_test)

    return train_images, train_labels, test_images, test_labels


def load_face_data():
    """
    Load face training and test data (images + labels).

    Assumes files similar to:
        facedata/facedatatrain
        facedata/facedatatrainlabels
        facedata/facedatatest
        facedata/facedatatestlabels

    Returns:
        (train_images, train_labels, test_images, test_labels)
    """
    # ---- Adjust these paths if needed ----
    train_images_file = "../facedata/facedatatrain"
    train_labels_file = "../facedata/facedatatrainlabels"
    test_images_file  = "../facedata/facedatatest"
    test_labels_file  = "../facedata/facedatatestlabels"
    # --------------------------------------

    num_train = count_labels(train_labels_file)
    num_test = count_labels(test_labels_file)

    train_images = load_images(
        train_images_file,
        num_images=num_train,
        width=FACE_WIDTH,
        height=FACE_HEIGHT
    )
    train_labels = load_labels(train_labels_file, num_images=num_train)

    test_images = load_images(
        test_images_file,
        num_images=num_test,
        width=FACE_WIDTH,
        height=FACE_HEIGHT
    )
    test_labels = load_labels(test_labels_file, num_images=num_test)

    return train_images, train_labels, test_images, test_labels


# -------------------------------------------------------------------
# 3. Feature extraction wrappers for entire datasets
# -------------------------------------------------------------------
# These functions apply a single feature extractor to ALL images
# and stack them into a 2D array X of shape (N, D).
# -------------------------------------------------------------------


def build_feature_matrix(images, feature_func):
    """
    Convert a list/array of 2D images into a 2D feature matrix
    using the given feature function.

    images      : array-like of shape (N, H, W)
    feature_func: function that maps a single image -> 1D feature array

    Returns:
        X : numpy array of shape (N, D)
    """
    feature_list = []
    for img in images:
        # Apply the feature function to each image
        feat = feature_func(img)
        feature_list.append(feat)

    # Stack into a 2D array
    X = np.array(feature_list, dtype=np.int8)
    return X


# -------------------------------------------------------------------
# 4. Core experiment function
# -------------------------------------------------------------------
def run_experiments(
    model_class,
    model_name,
    dataset_name,
    num_classes,
    train_images,
    train_labels,
    test_images,
    test_labels,
    feature_func,
    feature_name,
    fractions=None,
    num_runs=5,
    model_kwargs=None,
):
    """
    Run experiments for a given model, dataset, and feature set.

    Parameters:
        model_class   : class of the model (NaiveBayes or Perceptron)
        model_name    : string name for printing (e.g. "NaiveBayes")
        dataset_name  : string name of dataset ("Digits" / "Faces")
        num_classes   : number of classes (10 for digits, 2 for faces)
        train_images  : array of training images (N_train, H, W)
        train_labels  : array of training labels (N_train,)
        test_images   : array of test images (N_test, H, W)
        test_labels   : array of test labels (N_test,)
        feature_func  : function to convert a single image -> feature vector
        feature_name  : name of the feature set for printing
        fractions     : list of fractions of training data to use,
                        e.g. [0.1, 0.2, ..., 1.0]
        num_runs      : how many random repetitions per fraction (>= 5)
        model_kwargs  : dictionary of extra arguments to pass to the model
                        (e.g. max_epochs for Perceptron)
    """

    if fractions is None:
        # Default: 10%, 20%, ..., 100%
        fractions = [i / 10.0 for i in range(1, 11)]

    if model_kwargs is None:
        model_kwargs = {}

    # Number of training examples
    N_train = len(train_images)

    # 1. Precompute feature matrices for FULL train and test sets
    #    so we don't recompute features over and over.
    print(f"\n[{dataset_name} - {model_name} - {feature_name}]")
    print("Building feature matrices...")

    X_train_full = build_feature_matrix(train_images, feature_func)
    X_test_full = build_feature_matrix(test_images, feature_func)

    y_train_full = np.array(train_labels)
    y_test = np.array(test_labels)

    print("Train feature matrix shape:", X_train_full.shape)
    print("Test feature matrix shape :", X_test_full.shape)

    # 2. Loop over each fraction of training data
    for frac in fractions:
        # How many training examples to use for this fraction
        k = int(N_train * frac)

        # Avoid zero (in case frac is very small)
        if k < 1:
            k = 1

        print(f"\n--- Fraction: {frac:.1f} (using {k} examples) ---")

        # Store accuracies and runtimes over multiple runs
        accuracies = []
        runtimes = []

        # 3. Repeat experiment num_runs times with different random subsets
        for run in range(num_runs):
            # Start timer
            t0 = time.time()

            # Randomly choose k indices from the full training set
            indices = np.random.choice(N_train, size=k, replace=False)

            # Subset training features and labels
            X_train = X_train_full[indices]
            y_train = y_train_full[indices]

            # Create a NEW model for each run
            # Always pass num_classes; model_kwargs can add extras
            model = model_class(num_classes=num_classes, **model_kwargs)

            # Train the model
            model.fit(X_train, y_train)

            # Predict on the FULL test set
            y_pred = model.predict(X_test_full)

            # Compute accuracy: correct predictions / total
            accuracy = np.mean(y_pred == y_test)

            # Stop timer
            t1 = time.time()
            runtime = t1 - t0

            # Save metrics
            accuracies.append(accuracy)
            runtimes.append(runtime)

            print(
                f"Run {run+1}/{num_runs}: "
                f"accuracy = {accuracy:.4f}, time = {runtime:.3f} sec"
            )

        # 4. Compute mean and standard deviation over runs
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        mean_time = np.mean(runtimes)

        print(
            f"==> Fraction {frac:.1f}: "
            f"mean accuracy = {mean_acc:.4f}, "
            f"std = {std_acc:.4f}, "
            f"avg time = {mean_time:.3f} sec"
        )


# -------------------------------------------------------------------
# 5. Main section that calls all experiments
# -------------------------------------------------------------------
if __name__ == "__main__":
    # Set a random seed for reproducibility (optional)
    np.random.seed(42)

    # ---------------------------------------------------------------
    # Load datasets
    # ---------------------------------------------------------------
    print("Loading digit data...")
    digit_train_images, digit_train_labels, digit_test_images, digit_test_labels = load_digit_data()

    print("Loading face data...")
    face_train_images, face_train_labels, face_test_images, face_test_labels = load_face_data()

    # ---------------------------------------------------------------
    # Define fractions and number of runs as required by the project
    # ---------------------------------------------------------------
    fractions = [i / 10.0 for i in range(1, 11)]  # 0.1, 0.2, ..., 1.0
    num_runs = 5                                  # repeat 5 times

    # ---------------------------------------------------------------
    # 5.1. Naive Bayes on Digits
    # ---------------------------------------------------------------
    # Example with raw pixel features
    run_experiments(
        model_class=NaiveBayes,
        model_name="NaiveBayes",
        dataset_name="Digits",
        num_classes=10,  # digits 0..9
        train_images=digit_train_images,
        train_labels=digit_train_labels,
        test_images=digit_test_images,
        test_labels=digit_test_labels,
        feature_func=digit_features_raw,
        feature_name="RawPixels",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={"smoothing": 1.0},
    )

    # Example with block features (optional extra experiment)
    run_experiments(
        model_class=NaiveBayes,
        model_name="NaiveBayes",
        dataset_name="Digits",
        num_classes=10,
        train_images=digit_train_images,
        train_labels=digit_train_labels,
        test_images=digit_test_images,
        test_labels=digit_test_labels,
        feature_func=digit_features_blocks,
        feature_name="BlockFeatures",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={"smoothing": 1.0},
    )

    # ---------------------------------------------------------------
    # 5.2. Naive Bayes on Faces
    # ---------------------------------------------------------------
    run_experiments(
        model_class=NaiveBayes,
        model_name="NaiveBayes",
        dataset_name="Faces",
        num_classes=2,  # 0/1 for not-face/face
        train_images=face_train_images,
        train_labels=face_train_labels,
        test_images=face_test_images,
        test_labels=face_test_labels,
        feature_func=face_features_raw,
        feature_name="RawPixels",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={"smoothing": 1.0},
    )

    run_experiments(
        model_class=NaiveBayes,
        model_name="NaiveBayes",
        dataset_name="Faces",
        num_classes=2,
        train_images=face_train_images,
        train_labels=face_train_labels,
        test_images=face_test_images,
        test_labels=face_test_labels,
        feature_func=face_features_regions,
        feature_name="RegionFeatures",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={"smoothing": 1.0},
    )

    # ---------------------------------------------------------------
    # 5.3. Perceptron on Digits
    # ---------------------------------------------------------------
    run_experiments(
        model_class=Perceptron,
        model_name="Perceptron",
        dataset_name="Digits",
        num_classes=10,
        train_images=digit_train_images,
        train_labels=digit_train_labels,
        test_images=digit_test_images,
        test_labels=digit_test_labels,
        feature_func=digit_features_raw,
        feature_name="RawPixels",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={
            "max_epochs": 10,
            "learning_rate": 1.0,
            "shuffle": True
        },
    )

    run_experiments(
        model_class=Perceptron,
        model_name="Perceptron",
        dataset_name="Digits",
        num_classes=10,
        train_images=digit_train_images,
        train_labels=digit_train_labels,
        test_images=digit_test_images,
        test_labels=digit_test_labels,
        feature_func=digit_features_blocks,
        feature_name="BlockFeatures",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={
            "max_epochs": 10,
            "learning_rate": 1.0,
            "shuffle": True
        },
    )

    # ---------------------------------------------------------------
    # 5.4. Perceptron on Faces
    # ---------------------------------------------------------------
    run_experiments(
        model_class=Perceptron,
        model_name="Perceptron",
        dataset_name="Faces",
        num_classes=2,
        train_images=face_train_images,
        train_labels=face_train_labels,
        test_images=face_test_images,
        test_labels=face_test_labels,
        feature_func=face_features_raw,
        feature_name="RawPixels",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={
            "max_epochs": 10,
            "learning_rate": 1.0,
            "shuffle": True
        },
    )

    run_experiments(
        model_class=Perceptron,
        model_name="Perceptron",
        dataset_name="Faces",
        num_classes=2,
        train_images=face_train_images,
        train_labels=face_train_labels,
        test_images=face_test_images,
        test_labels=face_test_labels,
        feature_func=face_features_regions,
        feature_name="RegionFeatures",
        fractions=fractions,
        num_runs=num_runs,
        model_kwargs={
            "max_epochs": 10,
            "learning_rate": 1.0,
            "shuffle": True
        },
    )