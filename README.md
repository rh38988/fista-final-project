# FISTA final project (BME 383J / CSE 397)

Reproducing Beck & Teboulle (2009) FISTA and FISTA-TV, with a sparse-view CT extension.

## First-time setup
In Terminal, run once:

```bash
cd ~/aiimaging/fista-final-project && bash setup.sh && open -a "Visual Studio Code" .
```

This creates `.venv/` here, installs everything in `requirements.txt`, checks it, and opens the folder in VS Code.
VS Code picks up `.venv` automatically (bottom-right of the window shows the Python version; if not, click it and choose `.venv`).

## Files
| File | What it is |
|---|---|
| `operators.py` | Forward operators H and their adjoints: blur, Haar wavelet, CT projector, adjoint test, Lipschitz constant |
| `algorithms.py` | ISTA and FISTA |
| `phase1_deblur.py` | Phase 1: reproduce paper 1 (convergence plot + images saved to `results/`) |
| `tv.py` | TV tools: gradient/divergence, TV denoising (Chambolle 2004, GP, FGP), TV deblurring (FISTA, MFISTA) |
| `phase2_denoise.py` | Phase 2a: FGP vs GP/Chambolle for TV denoising (about 1 minute) |
| `phase2_deblur.py` | Phase 2b: FISTA vs MFISTA for TV deblurring with N = 5, 10, 20 inner steps (about 1 minute) |
| `ct.py` | CT tools: FBP matched to the sparse projector, null-space projection, LoDoPaB slice loader |
| `phase3_ct.py` | Phase 3: sparse-view CT (30/60/120 views), FBP vs wavelet-l1 vs TV, lambda sweep, convergence, null space (about 20 minutes; cached in `results/phase3_cache.npz`, delete it to recompute) |
| `check_setup.py` | Confirms packages import and operators pass the adjoint test |
| `data/` | `ground_truth_test_000.hdf5` from LoDoPaB-CT (Zenodo record 3384092, test ground truth); not committed to git |
| `results/` | Figures and tables produced by the scripts |

## Plan
1. Phase 1: paper 1, ISTA vs FISTA on wavelet deblurring
2. Phase 2: paper 2, FGP vs Chambolle for TV denoising, MFISTA for TV deblurring
3. Phase 3: sparse-view CT (30/60/120 views), TV vs wavelet-l1, lambda by oracle PSNR sweep, null-space comparison
4. Stretch: learned (unrolled) baseline
