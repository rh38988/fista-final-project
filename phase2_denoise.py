"""Phase 2a: reproduce Beck & Teboulle (2009, IEEE TIP), TV denoising: FGP vs GP (= Chambolle).

Settings from the paper's denoising examples:
  - small example: 10 x 10 corner of the cameraman image, pixels in [0, 1],
    Gaussian noise std 0.1, lambda = 0.1, 100 iterations, exact F* (small problem)
    Paper claim: after 100 iterations FGP is far more accurate than GP
    (authors' book-chapter version of this example: FGP ~1e-5, GP ~10^-2.5).
  - full example: 256 x 256 cameraman, noise std 0.1, lambda = 0.1 (see note below)
Unconstrained (C = all images). GP in the unconstrained case is the method of Chambolle (2005);
Chambolle's original 2004 fixed-point algorithm is included as a second baseline.

Note: in the paper's PDF text the 256 x 256 example's lambda is unreadable; the next example says
"again chosen as 0.1", so 0.1 is used here. Check this against your copy of the paper.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import data, transform
from skimage.metrics import peak_signal_noise_ratio as psnr

from tv import denoise_chambolle2004, denoise_fgp, denoise_gp, denoise_objective

NOISE_STD = 0.1
LAM = 0.1
N_ITER = 100
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

rng = np.random.default_rng(0)
cam = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)
METHODS = {"GP (Chambolle 2005)": denoise_gp, "Chambolle 2004": denoise_chambolle2004, "FGP": denoise_fgp}
STYLE = {"GP (Chambolle 2005)": "-", "Chambolle 2004": ":", "FGP": "--"}


def run(f_true, n_iter, n_ref, label):
    b = f_true + NOISE_STD * rng.standard_normal(f_true.shape)
    t0 = time.time()
    x_ref = denoise_fgp(b, LAM, n_ref)
    F_star = denoise_objective(x_ref, b, LAM)
    hists = {name: fn(b, LAM, n_iter, objective=True)[1] for name, fn in METHODS.items()}
    F_star = min(F_star, *[h.min() for h in hists.values()])
    print(f"\n[{label}]  F* = {F_star:.8f}  (reference: {n_ref} FGP iterations, {time.time()-t0:.0f}s)")
    for name, h in hists.items():
        print(f"  {name:<20}  F_{n_iter} - F* = {h[-1] - F_star:.2e}")
    fgp100 = hists["FGP"][-1]
    k_gp = np.argmax(hists["GP (Chambolle 2005)"] <= fgp100) + 1 if (hists["GP (Chambolle 2005)"] <= fgp100).any() else None
    k_fgp = int(np.argmax(hists["FGP"] <= hists["GP (Chambolle 2005)"][-1])) + 1
    print(f"  FGP matches GP's iteration-{n_iter} value after {k_fgp} iterations; "
          f"GP {'reaches FGP value at ' + str(k_gp) if k_gp else 'never reaches FGP value'} within {n_iter}")
    return b, x_ref, F_star, hists


# ---- small example: 10 x 10 corner, exact solution by a very long run
b_s, _, Fs_s, h_s = run(cam[:10, :10], N_ITER, 200_000, "10 x 10 corner")
# ---- full image
b_f, x_f, Fs_f, h_f = run(cam, N_ITER, 20_000, "256 x 256 cameraman")
x_fgp100 = denoise_fgp(b_f, LAM, N_ITER)
x_gp100 = denoise_gp(b_f, LAM, N_ITER)
print(f"\nPSNR noisy {psnr(cam, b_f, data_range=1):.2f} dB | GP 100 its {psnr(cam, x_gp100, data_range=1):.2f} dB"
      f" | FGP 100 its {psnr(cam, x_fgp100, data_range=1):.2f} dB | converged {psnr(cam, x_f, data_range=1):.2f} dB")

# ---- figure: convergence for both examples
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
k = np.arange(1, N_ITER + 1)
for ax, hists, F_star, title in ((axs[0], h_s, Fs_s, "10 x 10 corner"), (axs[1], h_f, Fs_f, "256 x 256 cameraman")):
    for name, h in hists.items():
        ax.semilogy(k, np.maximum(h - F_star, 1e-16), STYLE[name], label=name)
    ax.set_title(title); ax.set_xlabel("iteration k"); ax.set_ylabel("F(x_k) - F*"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "phase2_denoise_convergence.png", dpi=120)

# ---- figure: images
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, img, title in zip(axs, [b_f, x_gp100, x_fgp100],
                          ["Noisy (std 0.1)", f"GP, {N_ITER} its", f"FGP, {N_ITER} its"]):
    ax.imshow(np.clip(img, 0, 1), cmap="gray"); ax.set_title(title); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT / "phase2_denoise_images.png", dpi=120)
print(f"saved {OUT / 'phase2_denoise_convergence.png'} and {OUT / 'phase2_denoise_images.png'}")
plt.show()
