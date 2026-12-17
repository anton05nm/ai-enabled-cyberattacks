"""Baseline training loop (clean, non-adversarial training)."""
import numpy as np
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.mlp import MLPClassifier


def train_baseline(X_train, y_train, hidden_dim=64, epochs=60, lr=0.5, batch_size=32, seed=0):
    model = MLPClassifier(input_dim=X_train.shape[1], hidden_dim=hidden_dim, num_classes=10, seed=seed)
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    for epoch in range(epochs):
        idx = rng.permutation(n)
        X_shuf, y_shuf = X_train[idx], y_train[idx]
        for i in range(0, n, batch_size):
            xb = X_shuf[i:i + batch_size]
            yb = y_shuf[i:i + batch_size]
            model.step(xb, yb, lr)
    return model
