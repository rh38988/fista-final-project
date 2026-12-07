"""Phase 2c: FISTA vs MFISTA for TV deblurring at a 10x larger lambda (0.1 instead of 0.01).

Same problem as phase2_deblur.py (64 x 64 cameraman crop, 9 x 9 Gaussian blur with std 4,
noise std 1e-2, start from the blurred image, 100 outer iterations, N = 5, 10, 20 inner GP or
FGP steps). At lambda = 0.01 FISTA was only slightly non-monotone; this script checks whether
the divergence the paper reports appears at a larger lambda. It also repeats the runs with
the [0, 1] box constraint of the paper's constrained model.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, transform

from operators import lipschitz_constant, make_blur_operator
from tv import tv_deblur

LAM = 0.1
N_ITER = 100
INNER = (5, 10, 20)
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
cam = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)
f_true = cam[40:104, 96:160]
A, AT = make_blur_operator(9, 4.0)
b = A(f_true) + 1e-2 * rng.standard_normal(f_true.shape)
L = lipschitz_constant(A, AT, f_true.shape)

from skimage.metrics import peak_signal_noise_ratio as psnr
from tv import tv_norm

_, h_ref = tv_deblur(A, AT, b, LAM, L, b, 3000, inner="fgp", n_inner=100, monotone=True)
F_star = h_ref.min()
F_x0 = np.sum((A(b) - b) ** 2) + 2 * LAM * tv_norm(b)
print(f"lambda = {LAM}: F* ~= {F_star:.5f};  starting point (blurred image): F(x_0) - F* = {F_x0 - F_star:.3f}")
print(f"PSNR of the blurred input: {psnr(f_true, b, data_range=1):.2f} dB\n")

runs = {}
for method, mono in (("FISTA", False), ("MFISTA", True)):
    for inner in ("gp", "fgp"):
        for N in INNER:
            x, h = tv_deblur(A, AT, b, LAM, L, b, N_ITER, inner=inner, n_inner=N, monotone=mono)
            runs[(method, inner, N)] = h
            print(f"{method:<6} {inner.upper():<3} N={N:<2}  F_1 - F* = {h[0]-F_star:8.3f}   "
                  f"min F - F* = {h.min()-F_star:8.3f} (k = {np.argmin(h)+1:>3})   F_100 - F* = {h[-1]-F_star:8.3f}   "
                  f"increases: {int((np.diff(h) > 1e-12).sum()):>2}   PSNR {psnr(f_true, x, data_range=1):.2f} dB")

# robustness: does FISTA end above its own first iterate, over 10 noise draws x 3 crops, at both lambdas?
print("\nRobustness, N = 5, FISTA, 10 noise draws x 3 crops (rows 40/100/150, columns 96/60/150):")
CROPS = ((40, 96), (100, 60), (150, 150))
for lam_r in (0.01, LAM):
    for inner in ("gp", "fgp"):
        above_first = 0; above_min = 0; worst = 0.0
        for (r0, c0) in CROPS:
            f_c = cam[r0:r0 + 64, c0:c0 + 64]
            for seed in range(10):
                b_c = A(f_c) + 1e-2 * np.random.default_rng(seed).standard_normal(f_c.shape)
                _, h = tv_deblur(A, AT, b_c, lam_r, L, b_c, N_ITER, inner=inner, n_inner=5, monotone=False)
                above_first += h[-1] > h[0]; above_min += h[-1] > h.min() * (1 + 1e-9)
                worst = max(worst, h[-1] / h[0] - 1)
        print(f"  lambda {lam_r:<5} {inner.upper():<3}: F_100 above first iterate in {above_first}/30 runs, "
              f"above the run's minimum in {above_min}/30, largest F_100/F_1 - 1 = {worst:.1e}")

print("\nSame FISTA runs with the [0, 1] box constraint (F_100 - F*):")
for inner in ("gp", "fgp"):
    for N in INNER:
        _, h = tv_deblur(A, AT, b, LAM, L, b, N_ITER, inner=inner, n_inner=N, monotone=False, lo=0.0, hi=1.0)
        print(f"  FISTA {inner.upper():<3} N={N:<2}  {h[-1]-F_star:8.3f}")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
colors = {5: "#2a78d6", 10: "#eb6834", 20: "#1baf7a"}
k = np.arange(1, N_ITER + 1)
for ax, method in zip(axs, ("FISTA", "MFISTA")):
    for inner, ls in (("fgp", "-"), ("gp", "--")):
        for N in INNER:
            ax.semilogy(k, runs[(method, inner, N)] - F_star, ls, color=colors[N], label=f"{inner.upper()}, N={N}")
    ax.set_title(f"{method}, lambda = {LAM}"); ax.set_xlabel("outer iteration k")
axs[0].set_ylabel("F(x_k) - F*"); axs[1].legend(ncol=2, fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "phase2_deblur_lambda01.png", dpi=120)
print(f"\nsaved {OUT / 'phase2_deblur_lambda01.png'}")
