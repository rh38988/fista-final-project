"""Phase 2a check: does the location of the 10 x 10 patch explain the FGP accuracy gap?

Same settings as phase2_denoise.py (noise std 0.1 added to the patch, seed 0, lambda = 0.1,
100 iterations, F* from 200,000 FGP iterations), repeated for 8 patch locations.
"""
import numpy as np
from skimage import data, transform

from tv import denoise_fgp, denoise_gp

LAM = 0.1
cam = transform.resize(data.camera().astype(float) / 255.0, (256, 256), anti_aliasing=True)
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
