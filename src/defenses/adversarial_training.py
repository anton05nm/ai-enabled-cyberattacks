"""PGD-based adversarial training (Madry et al., 2018)."""
import numpy as np
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.mlp import MLPClassifier
from src.attacks.pgd import pgd_attack


def train_adversarial(X_train, y_train, hidden_dim=64, epochs=60, lr=0.5, batch_size=32,
                       epsilon=0.15, alpha=0.05, num_iter=7, seed=0):
    """Each minibatch is replaced by its PGD adversarial counterpart before the
    gradient step, following the standard adversarial-training formulation."""
    model = MLPClassifier(input_dim=X_train.shape[1], hidden_dim=hidden_dim, num_classes=10, seed=seed)
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    for epoch in range(epochs):
        idx = rng.permutation(n)
        X_shuf, y_shuf = X_train[idx], y_train[idx]
        for i in range(0, n, batch_size):
            xb = X_shuf[i:i + batch_size]
            yb = y_shuf[i:i + batch_size]
            xb_adv = pgd_attack(model, xb, yb, epsilon=epsilon, alpha=alpha,
                                 num_iter=num_iter, seed=seed + epoch + i)
            model.step(xb_adv, yb, lr)
    return model
