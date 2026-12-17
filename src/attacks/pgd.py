"""Projected Gradient Descent (Madry et al., 2018)."""
import numpy as np


def pgd_attack(model, X, y, epsilon, alpha, num_iter, clip_min=0.0, clip_max=1.0, random_start=True, seed=None):
    """
    Iterative multi-step evasion attack. At each step:
        x^{t+1} = Proj_{B_eps(x)} ( x^t + alpha * sign(grad_x L(theta, x^t, y)) )
    The projection keeps the perturbation within an L_inf ball of radius
    `epsilon` around the original input, and within the valid pixel range.
    """
    rng = np.random.default_rng(seed)
    if random_start:
        x_adv = X + rng.uniform(-epsilon, epsilon, size=X.shape)
        x_adv = np.clip(x_adv, clip_min, clip_max)
    else:
        x_adv = X.copy()

    for _ in range(num_iter):
        grad = model.input_gradient(x_adv, y)
        x_adv = x_adv + alpha * np.sign(grad)
        # project back into the L_inf ball around X
        x_adv = np.clip(x_adv, X - epsilon, X + epsilon)
        x_adv = np.clip(x_adv, clip_min, clip_max)
    return x_adv
