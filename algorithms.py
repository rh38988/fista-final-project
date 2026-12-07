"""ISTA and FISTA for  min_x ||A x - b||^2 + lam * ||x||_1."""
import numpy as np


def soft_threshold(v, t):
    """Shrink every entry toward zero by t (entries smaller than t become exactly 0)."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def ista(A, AT, b, lam, L, x0, n_iter, objective=None, keep=()):
    """keep: iteration numbers whose iterate should be saved (returned in a dict)."""
    x = x0.copy()
    hist, saved = [], {}
    for k in range(1, n_iter + 1):
        grad = 2 * AT(A(x) - b)
        x = soft_threshold(x - grad / L, lam / L)
        if objective is not None:
            hist.append(objective(x))
        if k in keep:
            saved[k] = x.copy()
    return x, np.array(hist), saved


def fista(A, AT, b, lam, L, x0, n_iter, objective=None, keep=()):
    x = x0.copy()
    y = x.copy()
    t = 1.0
    hist, saved = [], {}
    for k in range(1, n_iter + 1):
        grad = 2 * AT(A(y) - b)
        x_new = soft_threshold(y - grad / L, lam / L)
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y = x_new + ((t - 1) / t_new) * (x_new - x)   # momentum step
        x, t = x_new, t_new
        if objective is not None:
            hist.append(objective(x))
        if k in keep:
            saved[k] = x.copy()
    return x, np.array(hist), saved
