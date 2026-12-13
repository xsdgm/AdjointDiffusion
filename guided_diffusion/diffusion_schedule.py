"""Opt-in guidance continuation and differentiable material projection."""
import torch


def continuation(step, total, base_eta):
    progress = (step - 1) / max(total - 1, 1)
    if progress <= .30:
        eta = base_eta
    elif progress <= .70:
        eta = base_eta * (1 - .8 * (progress - .30) / .40)
    else:
        eta = base_eta * (.20 - .16 * (progress - .70) / .30)
    beta = 0.0 if progress <= .50 else 12.0 * (progress - .50) / .50
    return eta, beta


def project_density(density, beta):
    if beta == 0:
        return density
    b = density.new_tensor(beta)
    edge = torch.tanh(b / 2)
    return (edge + torch.tanh(b * (density - .5))) / (2 * edge)
