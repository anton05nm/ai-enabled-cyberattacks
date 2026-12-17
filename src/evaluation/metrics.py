"""Evaluation metrics for adversarial robustness benchmarking."""
import numpy as np


def clean_accuracy(model, X, y):
    return model.accuracy(X, y)


def adversarial_accuracy(model, X_adv, y):
    return model.accuracy(X_adv, y)


def attack_success_rate(model, X, X_adv, y):
    """ASR = (% of originally-correct samples that become misclassified after
    the attack) -- matches the definition used in X.6.3 of the chapter."""
    correct_before = model.predict(X) == y
    if correct_before.sum() == 0:
        return 0.0
    preds_after = model.predict(X_adv[correct_before])
    fooled = (preds_after != y[correct_before])
    return 100.0 * fooled.mean()


def linf_perturbation(X, X_adv):
    return float(np.max(np.abs(X_adv - X)))
