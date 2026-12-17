import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.models.mlp import MLPClassifier
from src.attacks.pgd import pgd_attack

def test_pgd_respects_linf_budget():
    rng = np.random.default_rng(0)
    X = rng.random((15, 64))
    y = rng.integers(0, 10, size=15)
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    eps = 0.15
    X_adv = pgd_attack(model, X, y, epsilon=eps, alpha=0.05, num_iter=7, seed=0)
    assert np.max(np.abs(X_adv - X)) <= eps + 1e-9
    assert X_adv.min() >= 0.0 and X_adv.max() <= 1.0

def test_pgd_at_least_as_strong_as_fgsm():
    from src.attacks.fgsm import fgsm_attack
    rng = np.random.default_rng(1)
    X = rng.random((300, 64))
    y = rng.integers(0, 10, size=300)
    model = MLPClassifier(input_dim=64, hidden_dim=32, num_classes=10, seed=0)
    for _ in range(400):
        model.step(X, y, lr=0.5)
    eps = 0.15
    acc_fgsm = model.accuracy(fgsm_attack(model, X, y, epsilon=eps), y)
    acc_pgd = model.accuracy(pgd_attack(model, X, y, epsilon=eps, alpha=0.05, num_iter=10, seed=0), y)
    assert acc_pgd <= acc_fgsm + 0.05  # PGD should be at least comparably effective
