"""Phase 2b: reproduce Beck & Teboulle (2009, IEEE TIP), TV deblurring: FISTA vs MFISTA
when each iteration's TV denoising step is solved only approximately.

Settings from the paper's deblurring example:
  - 64 x 64 image cut from the cameraman test image, pixels in [0, 1]
  - Gaussian blur 9 x 9, standard deviation 4 (the paper applies it with MATLAB's imfilter
    and does not state the boundary option; reflexive boundaries are used here)
  - Gaussian noise std 1e-2; the paper uses lambda = 1e-3 (all runs agree), then
    lambda = 0.01 (FISTA diverges); this script uses 0.01
  - inner denoising solved with N = 5, 10, 20 iterations of FGP or GP
  - first 100 outer iterations shown
  Paper claim: FISTA with inexact inner steps is erratic and can diverge;
  MFISTA is stable and monotone.
Unconstrained; starting point = the blurred image. The crop location is not given in the paper.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, transform
from skimage.metrics import peak_signal_noise_ratio as psnr

from operators import adjoint_test, lipschitz_constant, make_blur_operator
from tv import tv_deblur, tv_norm

NOISE_STD = 1e-2
LAM = 0.01
N_ITER = 100
INNER = (5, 10, 20)
CROP = (slice(40, 104), slice(96, 160))      # 64 x 64 around the head and camera
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
cam = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)
f_true = cam[CROP]
A, AT = make_blur_operator(9, 4.0)
b = A(f_true) + NOISE_STD * rng.standard_normal(f_true.shape)
print(f"adjoint test: {adjoint_test(A, AT, f_true.shape):.1e}")
L = lipschitz_constant(A, AT, f_true.shape)
F = lambda x: np.sum((A(x) - b) ** 2) + 2 * LAM * tv_norm(x)

t0 = time.time()
_, h_ref = tv_deblur(A, AT, b, LAM, L, b, 3000, inner="fgp", n_inner=100, monotone=True)
F_star = h_ref.min()
print(f"F* ~= {F_star:.6f}  (3000 MFISTA iterations, 100 inner FGP steps each, {time.time()-t0:.0f}s)\n")

runs = {}
for method, mono in (("FISTA", False), ("MFISTA", True)):
    for inner in ("gp", "fgp"):
        for N in INNER:
            x, h = tv_deblur(A, AT, b, LAM, L, b, N_ITER, inner=inner, n_inner=N, monotone=mono)
            runs[(method, inner, N)] = (x, h)
            ups = int((np.diff(h) > 1e-12).sum())
            print(f"{method:<6} inner {inner.upper():<3} N={N:<2}  F_100 - F* = {h[-1]-F_star:9.2e}   "
                  f"min F - F* = {h.min()-F_star:9.2e}   increases: {ups:>2}   "
                  f"PSNR {psnr(f_true, x, data_range=1):.2f} dB")
print(f"\nPSNR blurred input: {psnr(f_true, b, data_range=1):.2f} dB")

# ---- sensitivity: how big are FISTA's upward jumps, at the paper's lambda and at 10x lambda?
print("\nLargest single increase of F during FISTA, relative to F (0 for MFISTA by construction):")
for lam_s in (LAM, 10 * LAM):
    row = []
    for inner in ("gp", "fgp"):
        for N in INNER:
            _, h = tv_deblur(A, AT, b, lam_s, L, b, N_ITER, inner=inner, n_inner=N, monotone=False)
            row.append(f"{inner.upper()} N={N}: {max(np.diff(h).max(), 0) / h[-1]:.1e}")
    print(f"  lambda = {lam_s:g}:  " + " | ".join(row))

# ---- figure: F(x_k) - F* for FISTA and MFISTA, one curve per inner solver and N
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
colors = {5: "#2a78d6", 10: "#eb6834", 20: "#1baf7a"}
k = np.arange(1, N_ITER + 1)
for ax, method in zip(axs, ("FISTA", "MFISTA")):
    for inner, ls in (("fgp", "-"), ("gp", "--")):
        for N in INNER:
            h = runs[(method, inner, N)][1]
            ax.semilogy(k, np.maximum(h - F_star, 1e-12), ls, color=colors[N], label=f"{inner.upper()}, N={N}")
    ax.set_title(method); ax.set_xlabel("outer iteration k")
axs[0].set_ylabel("F(x_k) - F*"); axs[1].legend(ncol=2, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "phase2_deblur_convergence.png", dpi=120)

# ---- figure: images
fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
shows = [(f_true, "True 64 x 64 crop"), (b, "Blurred + noisy"),
         (runs[("FISTA", "gp", 10)][0], "FISTA, GP N=10"), (runs[("MFISTA", "fgp", 10)][0], "MFISTA, FGP N=10")]
for ax, (img, title) in zip(axs, shows):
    ax.imshow(np.clip(img, 0, 1), cmap="gray", interpolation="nearest"); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / "phase2_deblur_images.png", dpi=120)
print(f"saved {OUT / 'phase2_deblur_convergence.png'} and {OUT / 'phase2_deblur_images.png'}")
plt.show()
