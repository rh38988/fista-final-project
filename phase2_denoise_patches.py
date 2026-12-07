"""Phase 2a checks: is FGP's accuracy gap on the 10 x 10 patch a fluke of one noise draw or one patch?

Same settings as phase2_denoise.py (noise std 0.1, lambda = 0.1, 100 iterations, F* from 200,000 FGP
iterations), repeated
  1. over 10 noise realizations (seeds 0 to 9) on the 10 x 10 corner used in the paper, and
  2. over 8 patch locations with seed 0.
Seed 0 on the corner is the same draw as the main run in phase2_denoise.py.
"""
import numpy as np
from skimage import data, transform

from tv import denoise_fgp, denoise_gp, denoise_objective

LAM = 0.1
cam = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)

# ---- 1. 10 noise realizations on the 10 x 10 corner
f = cam[:10, :10]
gp_err, fgp_err = [], []
print("10 x 10 corner, 10 noise draws")
print("seed | GP F100-F* | FGP F100-F*")
for seed in range(10):
    b = f + 0.1 * np.random.default_rng(seed).standard_normal(f.shape)
    x_ref = denoise_fgp(b, LAM, 200000)
    _, h_gp = denoise_gp(b, LAM, 100, objective=True)
    _, h_fgp = denoise_fgp(b, LAM, 100, objective=True)
    F_star = min(denoise_objective(x_ref, b, LAM), h_gp.min(), h_fgp.min())
    gp_err.append(h_gp[-1] - F_star); fgp_err.append(h_fgp[-1] - F_star)
    print(f"  {seed}  | {gp_err[-1]:9.2e}  | {fgp_err[-1]:9.2e}")
print(f"FGP median {np.median(fgp_err):.1e} (range {min(fgp_err):.1e} to {max(fgp_err):.1e}); "
      f"GP median {np.median(gp_err):.1e}")

# ---- 2. 8 patch locations, seed 0
print("\n8 patch locations, seed 0")
print("patch (row, col) | patch std | GP F100-F* | FGP F100-F* | FGP iterations to match GP at 100")
for r0, c0 in [(0, 0), (100, 100), (60, 120), (150, 60), (200, 200), (120, 30), (30, 180), (180, 140)]:
    f = cam[r0:r0 + 10, c0:c0 + 10]
    b = f + 0.1 * np.random.default_rng(0).standard_normal(f.shape)
    _, h_ref = denoise_fgp(b, LAM, 200000, objective=True)
    F_star = h_ref.min()
    _, h_gp = denoise_gp(b, LAM, 100, objective=True)
    _, h_fgp = denoise_fgp(b, LAM, 100, objective=True)
    hit = np.nonzero(h_fgp <= h_gp[-1])[0]
    k = int(hit[0]) + 1 if len(hit) else None
    print(f"  ({r0:>3}, {c0:>3})        | {f.std():.3f}     | {h_gp[-1]-F_star:9.2e} | {h_fgp[-1]-F_star:9.2e}  | {k}")
