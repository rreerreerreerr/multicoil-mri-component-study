"""Complex-valued isotropic total variation baseline."""
import numpy as np

def _grad2d(x):
    # x: (H, W) complex
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :-1] = x[:, 1:] - x[:, :-1]
    gy[:-1, :] = x[1:, :] - x[:-1, :]
    return gx, gy


def _div2d(px, py):
    # div = -grad^H, so <grad(x), p> = -<x, div(p)>
    out = np.zeros_like(px)
    out[:, :-1] += px[:, :-1]
    out[:, 1:] -= px[:, :-1]
    out[:-1, :] += py[:-1, :]
    out[1:, :] -= py[:-1, :]
    return out


def _prox_tv(v, weight, n_inner=15):
    """Isotropic Total Variation proximal operator via Chambolle dual projection."""
    px = np.zeros_like(v)
    py = np.zeros_like(v)
    tau = 0.24
    inv_w = 1.0 / (weight + 1e-12)
    for _ in range(n_inner):
        div_p = _div2d(px, py)
        gx, gy = _grad2d(div_p + v * inv_w)
        px_new = px + tau * gx
        py_new = py + tau * gy
        norm = np.maximum(1.0, np.sqrt(np.abs(px_new) ** 2 + np.abs(py_new) ** 2))
        px = px_new / norm
        py = py_new / norm
    return v + weight * _div2d(px, py)


def recon_cs_tv(op, y, lam=0.005, n_iter=40):
    """FISTA solver for Compressed Sensing MRI with Isotropic TV."""
    x = op.adj(y)
    z = x.copy()
    t = 1.0
    step = 0.9  # ||A^H A|| <= 1 since coils normalized and mask in {0,1}
    ah_y = op.adj(y)
    for _ in range(n_iter):
        grad = op.normal(z) - ah_y
        x_next = _prox_tv(z - step * grad, step * lam, n_inner=12)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    return x


