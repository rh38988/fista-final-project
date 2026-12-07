"""Total variation (TV) tools for Phase 2: denoising (Chambolle, GP, FGP) and
TV deblurring (FISTA and MFISTA with an inner FGP or GP denoiser).

Notation follows Beck & Teboulle (2009, IEEE TIP):
  denoising:   min_x  ||x - b||^2 + 2*lam*TV(x),     x in C = [lo, hi]
  deblurring:  min_x  ||A x - b||^2 + 2*lam*TV(x),   x in C
TV is the isotropic TV with forward differences (reflexive/Neumann boundary).
"""
import numpy as np


# ---------------------------------------------------------------- finite differences
def grad(x):
    """Forward differences. gx[i,j] = x[i+1,j] - x[i,j] (0 on last row), same for gy along columns."""
    gx = np.zeros_like(x); gy = np.zeros_like(x)
    gx[:-1, :] = x[1:, :] - x[:-1, :]
    gy[:, :-1] = x[:, 1:] - x[:, :-1]
    return gx, gy


def div(px, py):
    """Discrete divergence = minus the adjoint of grad (so <grad x, p> = -<x, div p>)."""
    d = np.zeros_like(px)
    d[0, :] += px[0, :]; d[1:-1, :] += px[1:-1, :] - px[:-2, :]; d[-1, :] -= px[-2, :]
    d[:, 0] += py[:, 0]; d[:, 1:-1] += py[:, 1:-1] - py[:, :-2]; d[:, -1] -= py[:, -2]
    return d


def tv_norm(x):
    """Isotropic TV: sum over pixels of the length of the gradient vector."""
    gx, gy = grad(x)
    return np.sqrt(gx**2 + gy**2).sum()


def project_box(x, lo=-np.inf, hi=np.inf):
    """P_C: clip into [lo, hi]. With the defaults it does nothing (unconstrained)."""
    return np.clip(x, lo, hi)


def project_unit_ball(px, py):
    """P_P: at each pixel, shrink the vector (px, py) to length at most 1."""
    scale = np.maximum(1.0, np.sqrt(px**2 + py**2))
    return px / scale, py / scale


# ---------------------------------------------------------------- TV denoising
def denoise_objective(x, b, lam):
    return np.sum((x - b) ** 2) + 2 * lam * tv_norm(x)


def denoise_gp(b, lam, n_iter, lo=-np.inf, hi=np.inf, objective=False):
    """Gradient projection (GP) on the dual, step 1/(8 lam). In the unconstrained case
    the paper notes this is Chambolle's projection algorithm (Chambolle 2005 variant)."""
    px = np.zeros_like(b); py = np.zeros_like(b)
    hist = []
    for _ in range(n_iter):
        x = project_box(b - lam * div(px, py), lo, hi)
        gx, gy = grad(x)
        px, py = project_unit_ball(px - gx / (8 * lam), py - gy / (8 * lam))
        if objective:
            hist.append(denoise_objective(project_box(b - lam * div(px, py), lo, hi), b, lam))
    x = project_box(b - lam * div(px, py), lo, hi)
    return (x, np.array(hist)) if objective else x


def denoise_fgp(b, lam, n_iter, lo=-np.inf, hi=np.inf, objective=False):
    """Fast gradient projection (FGP): GP plus FISTA's momentum step on the dual."""
    px = np.zeros_like(b); py = np.zeros_like(b)
    rx, ry = px.copy(), py.copy()
    t = 1.0
    hist = []
    for _ in range(n_iter):
        x = project_box(b - lam * div(rx, ry), lo, hi)
        gx, gy = grad(x)
        px_new, py_new = project_unit_ball(rx - gx / (8 * lam), ry - gy / (8 * lam))
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        rx = px_new + ((t - 1) / t_new) * (px_new - px)
        ry = py_new + ((t - 1) / t_new) * (py_new - py)
        px, py, t = px_new, py_new, t_new
        if objective:
            hist.append(denoise_objective(project_box(b - lam * div(px, py), lo, hi), b, lam))
    x = project_box(b - lam * div(px, py), lo, hi)
    return (x, np.array(hist)) if objective else x


def denoise_chambolle2004(b, lam, n_iter, tau=0.125, objective=False):
    """Chambolle (2004) semi-implicit fixed-point algorithm (unconstrained only), tau <= 1/8.
    Solves the same problem: dividing ||x-b||^2 + 2 lam TV(x) by 2 lam gives Chambolle's form."""
    px = np.zeros_like(b); py = np.zeros_like(b)
    hist = []
    for _ in range(n_iter):
        gx, gy = grad(div(px, py) - b / lam)
        norm = np.sqrt(gx**2 + gy**2)
        px = (px + tau * gx) / (1 + tau * norm)
        py = (py + tau * gy) / (1 + tau * norm)
        if objective:
            hist.append(denoise_objective(b - lam * div(px, py), b, lam))
    x = b - lam * div(px, py)
    return (x, np.array(hist)) if objective else x


# ---------------------------------------------------------------- TV deblurring
def tv_deblur(A, AT, b, lam, L, x0, n_iter, inner="fgp", n_inner=10, monotone=True,
              lo=-np.inf, hi=np.inf, momentum=True):
    """FISTA (monotone=False) or MFISTA (monotone=True) for ||A x - b||^2 + 2 lam TV(x).
    momentum=False gives ISTA-TV (plain proximal gradient, no momentum step).
    A, AT can be any linear operator and its adjoint (blur, CT projector, ...).
    Each iteration solves a TV denoising subproblem approximately with n_inner steps of
    FGP or GP: z = D_C(y - (2/L) A^T(A y - b), 2 lam / L), L = 2 * lambda_max(A^T A)."""
    denoise = denoise_fgp if inner == "fgp" else denoise_gp
    F = lambda x: np.sum((A(x) - b) ** 2) + 2 * lam * tv_norm(x)
    x = x0.copy(); y = x.copy(); t = 1.0
    Fx = F(x)
    hist = []
    for _ in range(n_iter):
        v = y - (2 / L) * AT(A(y) - b)
        z = denoise(v, 2 * lam / L, n_inner, lo, hi)
        Fz = F(z)
        if not momentum:                                    # ISTA-TV
            x, Fx, y = z, Fz, z
            hist.append(Fx)
            continue
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        if monotone:
            x_new, Fx_new = (z, Fz) if Fz <= Fx else (x, Fx)      # never let F go up
            y = x_new + (t / t_new) * (z - x_new) + ((t - 1) / t_new) * (x_new - x)
        else:
            x_new, Fx_new = z, Fz
            y = x_new + ((t - 1) / t_new) * (x_new - x)
        x, Fx, t = x_new, Fx_new, t_new
        hist.append(Fx)
    return x, np.array(hist)
