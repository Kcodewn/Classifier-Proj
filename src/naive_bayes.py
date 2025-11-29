# Goal: Implement a Naive Bayes classifier for digit recognition
import numpy as np

class NaiveBayes:
    """
    Bernoulli Naive Bayes classifier for binary features (0/1).

    Attributes after training:
        num_classes        : how many classes (e.g., 10 for digits)
        num_features       : length of feature vector
        class_log_prior_   : array of shape (num_classes,)
                             log P(class = c)
        feature_log_prob_  : array of shape (num_classes, num_features)
                             log P(feature_j = 1 | class = c)
        feature_log_neg_prob_ : same shape, for P(feature_j = 0 | class = c)
    """

    def __init__(self, num_classes, smoothing=1.0):
        """
        Initialize the model with the number of classes and
        Laplace smoothing parameter.

        num_classes : int
            Number of possible class labels.
            For digits, this would be 10.
            For faces, this would be 2.
        smoothing   : float
            Laplace smoothing constant (usually 1.0).
        """
        self.num_classes = num_classes
        self.smoothing = smoothing

        # These will be filled in after training (fit)
        self.num_features = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.feature_log_neg_prob_ = None

    
    def fit(self, X, y):
        """
        Learn the parameters of Naive Bayes from the training data.

        X : numpy array of shape (N, D)
            N = number of training examples
            D = number of features (each feature is 0 or 1)
        y : numpy array of shape (N,)
            Class labels (integers from 0 to num_classes-1)
        """

        # Ensure X is a numpy array
        X = np.asarray(X)
        y = np.asarray(y)

        # Number of examples (N) and number of features (D)
        N, D = X.shape
        self.num_features = D

        # Initialize arrays to hold counts
        # class_counts[c] will be how many examples are in class c
        class_counts = np.zeros(self.num_classes, dtype=np.float64)

        # feature_counts[c, j] will be how many times feature j = 1
        # among all examples belonging to class c
        feature_counts = np.zeros((self.num_classes, D), dtype=np.float64)

        # ------------------------------------------------------------
        # Count how many examples per class and how many times each
        # feature is 1 in each class.
        # ------------------------------------------------------------
        for i in range(N):
            # Current example's class
            c = y[i]

            # Increment count for this class
            class_counts[c] += 1.0

            # Add the feature vector to this class's feature counts
            # Since X[i] is 0/1, this effectively counts 1's per feature.
            feature_counts[c] += X[i]

        # ------------------------------------------------------------
        # Compute P(class = c) with Laplace smoothing:
        #
        #   P(c) = (class_counts[c] + smoothing) /
        #           (N + smoothing * num_classes)
        #
        # We then store log P(c) in class_log_prior_
        # ------------------------------------------------------------
        sm = self.smoothing
        self.class_log_prior_ = np.log(
            (class_counts + sm) / (N + sm * self.num_classes)
        )

        # ------------------------------------------------------------
        # Compute P(feature_j = 1 | class = c) with Laplace smoothing.
        #
        # For each class c and feature j:
        #
        #   P(feature_j = 1 | c) =
        #       (feature_counts[c, j] + sm) /
        #       (class_counts[c] + 2 * sm)
        #
        # Why +2*sm in the denominator?
        # Because feature_j can be 0 or 1, so there are 2 possible values.
        #
        # Also compute P(feature_j = 0 | c) = 1 - P(feature_j = 1 | c).
        #
        # We store log of these probabilities.
        # ------------------------------------------------------------
        # Add a small value in denominator to avoid division by zero
        denom = class_counts[:, np.newaxis] + 2.0 * sm

        # P(x_j = 1 | y = c)
        prob_one = (feature_counts + sm) / denom

        # P(x_j = 0 | y = c)
        prob_zero = 1.0 - prob_one

        # Take logs and store
        self.feature_log_prob_ = np.log(prob_one)
        self.feature_log_neg_prob_ = np.log(prob_zero)

    # ----------------------------------------------------------------
    # Predict log-probability scores for each class
    # ----------------------------------------------------------------
    def _joint_log_likelihood(self, X):
        """
        Compute the joint log-likelihood for each class, for each sample.

        X : numpy array of shape (N, D)
            N = number of examples
            D = number of features

        Returns:
            log_likelihoods : numpy array of shape (N, num_classes)
            where log_likelihoods[i, c] is the log-probability
            of class c for example i up to a constant factor.
        """
        X = np.asarray(X)
        N, D = X.shape

        # Initialize matrix for log-likelihoods
        # We'll fill log_likelihoods[i, c]
        log_likelihoods = np.zeros((N, self.num_classes), dtype=np.float64)

        # Loop over each class
        for c in range(self.num_classes):
            # Log prior for class c
            log_prior_c = self.class_log_prior_[c]

            # Log probabilities for features under class c
            # feature_log_prob_[c]    = log P(x_j = 1 | y = c)
            # feature_log_neg_prob_[c] = log P(x_j = 0 | y = c)
            log_prob_1 = self.feature_log_prob_[c]       # shape (D,)
            log_prob_0 = self.feature_log_neg_prob_[c]   # shape (D,)

            # For all samples, compute:
            # sum_j [ x_ij * log P(x_j=1|c) + (1 - x_ij) * log P(x_j=0|c) ]
            # We can do this with vectorized operations.
            #
            # term_for_ones   = X * log_prob_1
            # term_for_zeros  = (1 - X) * log_prob_0
            # sum over features j, then add log_prior_c
            term_for_ones = X * log_prob_1
            term_for_zeros = (1 - X) * log_prob_0

            # Sum across features axis=1 to get total log likelihood
            # for each sample for class c
            log_likelihoods[:, c] = log_prior_c + np.sum(
                term_for_ones + term_for_zeros, axis=1
            )

        return log_likelihoods

    # ----------------------------------------------------------------
    # Predict class labels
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

        # Get log-likelihoods for each class
        log_likelihoods = self._joint_log_likelihood(X)

        # Choose the class with the maximum log-likelihood
        # for each example
        preds = np.argmax(log_likelihoods, axis=1)
        return preds

    # ----------------------------------------------------------------
    # Convenience method to predict a single example
    # ----------------------------------------------------------------
    def predict_one(self, x):
        """
        Predict the class label for a single example.

        x : 1D numpy array of length D
        Returns:
            int, predicted class label.
        """
        x = np.asarray(x).reshape(1, -1)  # shape (1, D)
        return int(self.predict(x)[0])