# Implement a Perceptron classifier for digit recognition
import numpy as np

class Perceptron:
    """
    Multi-class Perceptron classifier.

    Attributes after training:
        num_classes   : number of classes (e.g., 10 for digits)
        num_features  : length of feature vector
        W             : weight matrix of shape (num_classes, num_features)
                        W[c] is the weight vector for class c
        b             : bias vector of shape (num_classes,)
                        b[c] is the bias term for class c
    """

    def __init__(self, num_classes, num_features=None,
                 max_epochs=10, learning_rate=1.0, shuffle=True):
        """
        Initialize the Perceptron.

        num_classes  : int
            Number of possible class labels (e.g., 10 or 2).
        num_features : int or None
            Length of feature vectors. If None, we'll infer it on fit().
        max_epochs   : int
            Number of passes (epochs) over the training data.
        learning_rate : float
            Step size for updates (often set to 1.0 for Perceptron).
        shuffle      : bool
            Whether to shuffle training data each epoch.
        """
        self.num_classes = num_classes
        self.num_features = num_features
        self.max_epochs = max_epochs
        self.learning_rate = learning_rate
        self.shuffle = shuffle

        # These will be initialized in fit() when we know num_features
        self.W = None  # weight matrix
        self.b = None  # bias vector

    # ----------------------------------------------------------------
    # Training
    # ----------------------------------------------------------------
    def fit(self, X, y):
        """
        Train the Perceptron on the given data.

        X : numpy array of shape (N, D)
            N = number of training examples
            D = number of features
        y : numpy array of shape (N,)
            Class labels (integers from 0 to num_classes-1)
        """
        # Ensure arrays
        X = np.asarray(X)
        y = np.asarray(y)

        N, D = X.shape

        # If num_features wasn't given in __init__, set it now
        if self.num_features is None:
            self.num_features = D

        # Initialize weights and biases to zeros if not already initialized
        if self.W is None:
            self.W = np.zeros((self.num_classes, self.num_features),
                              dtype=np.float64)
        if self.b is None:
            self.b = np.zeros(self.num_classes, dtype=np.float64)

        # Training loop over epochs
        for epoch in range(self.max_epochs):
            # Optionally shuffle the data order each epoch
            indices = np.arange(N)
            if self.shuffle:
                np.random.shuffle(indices)

            # Track how many mistakes we make (just for monitoring)
            num_updates = 0

            # Go through each training example
            for i in indices:
                x_i = X[i]   # feature vector of shape (D,)
                y_true = y[i]

                # Compute scores for each class:
                # score_c = W[c] dot x + b[c]
                scores = self.W.dot(x_i) + self.b

                # Predicted class is the one with highest score
                y_pred = np.argmax(scores)

                # If prediction is wrong, update weights
                if y_pred != y_true:
                    num_updates += 1

                    # Update rule:
                    # W[y_true] += lr * x
                    # W[y_pred] -= lr * x
                    # b[y_true] += lr
                    # b[y_pred] -= lr
                    lr = self.learning_rate

                    self.W[y_true] += lr * x_i
                    self.W[y_pred] -= lr * x_i

                    self.b[y_true] += lr
                    self.b[y_pred] -= lr

            # Optional: print progress (can comment out in final version)
            # print(f"Epoch {epoch+1}/{self.max_epochs}, updates: {num_updates}")
            # You could also implement early stopping if num_updates == 0

    # ----------------------------------------------------------------
    # Prediction
    # ----------------------------------------------------------------
    def predict(self, X):
        """
        Predict class labels for a batch of examples.

        X : numpy array of shape (N, D)
        Returns:
            preds : numpy array of shape (N,)
                    predicted class for each example.
        """
        X = np.asarray(X)
        N, D = X.shape

        # Compute scores: (N, D) dot (D, C)^T -> (N, C)
        # But we have W of shape (C, D), so we transpose it to (D, C).
        scores = X.dot(self.W.T) + self.b  # broadcasting bias over rows

        # Take argmax over classes
        preds = np.argmax(scores, axis=1)
        return preds

    def predict_one(self, x):
        """
        Predict the class label for a single example.

        x : 1D numpy array of length D
        Returns:
            int, predicted class label.
        """
        x = np.asarray(x).reshape(1, -1)  # shape (1, D)
        return int(self.predict(x)[0])