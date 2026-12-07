"""Phase 1: reproduce Beck & Teboulle (2009), Section 5.1 (cameraman example).

Settings from the paper (checked against Section 5.1):
  - 256x256 cameraman, pixels scaled to [0, 1]
  - Gaussian blur, 9x9, standard deviation 4, reflexive (Neumann) boundary conditions
  - additive zero-mean white Gaussian noise, standard deviation 1e-3
  - W = inverse of a three-stage Haar wavelet transform
  - lambda = 2e-5
  - initial image = the blurred image
  - results reported at iterations 100 and 200 (Figure 2), function values also at 1000

Known difference: the paper uses MATLAB's 256x256 cameraman.tif; scikit-image's
cameraman is a different (512x512) scan, resized here. Expect objective values in the
same ballpark as the paper, not identical.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, transform
from skimage.metrics import peak_signal_noise_ratio as psnr

from algorithms import fista, ista
from operators import adjoint_test, lipschitz_constant, make_blur_operator, make_wavelet

# ---- paper settings (Section 5.1)
BLUR_SIZE, BLUR_SIGMA = 9, 4.0
NOISE_STD = 1e-3
LAM = 2e-5
SHOW_AT = (100, 200)      # iterations shown as images (paper Figure 2)
N_ITER = 1000             # paper also reports function values after 1000 iterations
N_REF = 5000              # long FISTA run used to estimate F* (the lowest objective value)

# Function values reported in the paper (Figure 2 and text), for comparison
PAPER_F = {"ISTA": {100: 5.44e-1, 200: 3.60e-1, 1000: 2.45e-1},
           "FISTA": {100: 2.40e-1, 200: 2.28e-1, 1000: 2.23e-1}}

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

# ---- data: g = R f + n
rng = np.random.default_rng(0)
f_true = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)
R, RT = make_blur_operator(BLUR_SIZE, BLUR_SIGMA)
g = R(f_true) + NOISE_STD * rng.standard_normal(f_true.shape)

# ---- unknown = wavelet coefficients theta; operator A = R W^T
W, WT = make_wavelet(f_true.shape, "haar", 3)
A = lambda th: R(WT(th))
AT = lambda r: W(RT(r))

print(f"adjoint test: {adjoint_test(A, AT, f_true.shape):.1e}  (should be ~1e-15)")
L = lipschitz_constant(A, AT, f_true.shape)
print(f"Lipschitz constant L = {L:.4f}")

F = lambda th: np.sum((A(th) - g) ** 2) + LAM * np.abs(th).sum()
x0 = W(g)                 # start from the blurred image, as in the paper

t0 = time.time(); th_i, h_i, snap_i = ista(A, AT, g, LAM, L, x0, N_ITER, F, keep=SHOW_AT)
print(f"ISTA  {N_ITER} its: {time.time()-t0:.0f}s")
t0 = time.time(); th_f, h_f, snap_f = fista(A, AT, g, LAM, L, x0, N_ITER, F, keep=SHOW_AT)
print(f"FISTA {N_ITER} its: {time.time()-t0:.0f}s")
print(f"computing reference F* with {N_REF} FISTA iterations (a few minutes)...")
_, h_ref, _ = fista(A, AT, g, LAM, L, x0, N_REF, F)
F_star = min(h_ref.min(), h_i.min(), h_f.min())
print(f"F* ~= {F_star:.4e}\n")

# ---- comparison table with the paper
print(f"{'':>6} {'iter':>5} | {'ours F':>9} {'paper F':>9} | {'ours F-F*':>10}")
for name, h in (("ISTA", h_i), ("FISTA", h_f)):
    for k in (100, 200, 1000):
        print(f"{name:>6} {k:>5} | {h[k-1]:9.3e} {PAPER_F[name][k]:9.3e} | {h[k-1]-F_star:10.3e}")
print()
print(f"PSNR  blurred input: {psnr(f_true, g, data_range=1):.2f} dB")
for k in SHOW_AT:
    print(f"PSNR  iter {k}: ISTA {psnr(f_true, WT(snap_i[k]), data_range=1):.2f} dB | "
          f"FISTA {psnr(f_true, WT(snap_f[k]), data_range=1):.2f} dB")

# ---- figure 1: images like the paper's Figure 2
fig, axs = plt.subplots(2, 2, figsize=(8, 8.4))
for row, (name, snaps, h) in enumerate((("ISTA", snap_i, h_i), ("FISTA", snap_f, h_f))):
    for col, k in enumerate(SHOW_AT):
        ax = axs[row, col]
        ax.imshow(np.clip(WT(snaps[k]), 0, 1), cmap="gray")
        ax.set_title(f"{name}: F{k} = {h[k-1]:.2e}")
        ax.axis("off")
plt.tight_layout()
plt.savefig(OUT / "phase1_images.png", dpi=120)

# ---- figure 2: convergence
fig, ax = plt.subplots(figsize=(6, 4.2))
k = np.arange(1, N_ITER + 1)
ax.semilogy(k, h_i - F_star, label="ISTA")
ax.semilogy(k, h_f - F_star, "--", label="FISTA")
ax.set_xlabel("iteration k"); ax.set_ylabel("F(f_k) - F*"); ax.legend()
plt.tight_layout()
plt.savefig(OUT / "phase1_convergence.png", dpi=120)
print(f"\nsaved {OUT / 'phase1_images.png'} and {OUT / 'phase1_convergence.png'}")
plt.show()
