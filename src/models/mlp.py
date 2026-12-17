"""
Minimal fully-connected neural network classifier implemented from scratch
in NumPy. Used as the target model for adversarial evasion attacks (FGSM, PGD).

Implemented from scratch (rather than with a deep learning framework) so that
the forward pass, the loss, and the gradient of the loss with respect to the
INPUT (needed by FGSM/PGD) are fully transparent and dependency-free.
"""
import numpy as np


def one_hot(y, num_classes):
    out = np.zeros((y.shape[0], num_classes))
    out[np.arange(y.shape[0]), y] = 1.0
    return out


class MLPClassifier:
    """Two-layer fully-connected network: Linear -> ReLU -> Linear -> Softmax."""

    def __init__(self, input_dim=64, hidden_dim=64, num_classes=10, seed=0):
        rng = np.random.default_rng(seed)
        limit1 = np.sqrt(6.0 / (input_dim + hidden_dim))
        limit2 = np.sqrt(6.0 / (hidden_dim + num_classes))
        self.W1 = rng.uniform(-limit1, limit1, size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.uniform(-limit2, limit2, size=(hidden_dim, num_classes))
        self.b2 = np.zeros(num_classes)
        self.num_classes = num_classes

    # ---- forward pass (also returns intermediate activations for backprop) ----
    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)                      # ReLU
        z2 = a1 @ self.W2 + self.b2
        z2_shift = z2 - z2.max(axis=1, keepdims=True)
        exp = np.exp(z2_shift)
        probs = exp / exp.sum(axis=1, keepdims=True)  # softmax
        cache = (X, z1, a1, z2, probs)
        return probs, cache

    def predict(self, X):
        probs, _ = self.forward(X)
        return np.argmax(probs, axis=1)

    def loss(self, X, y):
        probs, cache = self.forward(X)
        n = X.shape[0]
        log_likelihood = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))
        return log_likelihood.mean(), cache

    # ---- gradients w.r.t. parameters (for training) ----
    def backward_params(self, cache, y):
        X, z1, a1, z2, probs = cache
        n = X.shape[0]
        y_oh = one_hot(y, self.num_classes)
        dz2 = (probs - y_oh) / n                     # dL/dz2
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)                          # ReLU'
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)
        return dW1, db1, dW2, db2

    # ---- gradient w.r.t. the INPUT (needed by FGSM / PGD) ----
    def input_gradient(self, X, y):
        probs, cache = self.forward(X)
        _, z1, a1, z2, probs = cache
        n = X.shape[0]
        y_oh = one_hot(y, self.num_classes)
        dz2 = (probs - y_oh) / n
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dX = dz1 @ self.W1.T
        return dX

    def step(self, X, y, lr):
        _, cache = self.loss(X, y)
        dW1, db1, dW2, db2 = self.backward_params(cache, y)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def accuracy(self, X, y):
        preds = self.predict(X)
        return float((preds == y).mean())
