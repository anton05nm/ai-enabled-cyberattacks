import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.models.mlp import MLPClassifier
from src.attacks.fgsm import fgsm_attack

def test_fgsm_respects_linf_budget():
    rng = np.random.default_rng(0)
    X = rng.random((20, 64))
    y = rng.integers(0, 10, size=20)
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    eps = 0.1
    X_adv = fgsm_attack(model, X, y, epsilon=eps)
    assert np.max(np.abs(X_adv - X)) <= eps + 1e-9
    assert X_adv.min() >= 0.0 and X_adv.max() <= 1.0

def test_fgsm_degrades_accuracy_on_trained_model():
    rng = np.random.default_rng(0)
    X = rng.random((200, 64))
    y = rng.integers(0, 10, size=200)
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    for _ in range(300):
        model.step(X, y, lr=0.5)
    clean_acc = model.accuracy(X, y)
    X_adv = fgsm_attack(model, X, y, epsilon=0.2)
    adv_acc = model.accuracy(X_adv, y)
    assert adv_acc <= clean_acc
