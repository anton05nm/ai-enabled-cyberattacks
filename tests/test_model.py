import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.models.mlp import MLPClassifier

def test_forward_output_shape():
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    X = np.random.default_rng(0).random((5, 64))
    probs, _ = model.forward(X)
    assert probs.shape == (5, 10)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.random((40, 64))
    y = rng.integers(0, 10, size=40)
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    loss0, _ = model.loss(X, y)
    for _ in range(50):
        model.step(X, y, lr=0.5)
    loss1, _ = model.loss(X, y)
    assert loss1 < loss0
