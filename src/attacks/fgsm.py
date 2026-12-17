"""Fast Gradient Sign Method (Goodfellow et al., 2015)."""
import numpy as np


def fgsm_attack(model, X, y, epsilon, clip_min=0.0, clip_max=1.0):
    """
    x_adv = x + epsilon * sign( grad_x L(theta, x, y) )
    Single-step, white-box, untargeted evasion attack.
    """
    grad = model.input_gradient(X, y)
    x_adv = X + epsilon * np.sign(grad)
    x_adv = np.clip(x_adv, clip_min, clip_max)
    return x_adv
