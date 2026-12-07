# Reproducing FISTA and FISTA-TV, with a sparse-view CT extension

Final project for BME 383J / CSE 397, AI Methods in Medical Imaging (Fall 2026). This is a reproducibility study of two papers:

1. A. Beck and M. Teboulle, "A fast iterative shrinkage-thresholding algorithm for linear inverse problems," *SIAM Journal on Imaging Sciences*, 2(1):183–202, 2009.
2. A. Beck and M. Teboulle, "Fast gradient-based algorithms for constrained total variation image denoising and deblurring problems," *IEEE Transactions on Image Processing*, 18(11):2419–2434, 2009.

The study is extended to sparse-view CT on LoDoPaB-CT (30, 60 and 120 views).

## Setup

On macOS, run once from this folder:

```bash
bash setup.sh
```

This creates `.venv/`, installs `requirements.txt` and runs `check_setup.py`, which confirms the packages import and every operator passes the adjoint test. To do the same by hand:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python check_setup.py
```

**Data.** Experiments 1 and 2 use scikit-image's cameraman image, so they need no download. Experiment 3 needs `ground_truth_test_000.hdf5` from LoDoPaB-CT ([Zenodo record 3384092](https://zenodo.org/records/3384092), test ground truth), placed in `data/`. The data file is not committed to git.

## Reproducing the report

Run each script from this folder with `.venv` active. Numbers print to the terminal and figures are saved to `results/`.

| Command | Report section | Produces |
|---|---|---|
| `python phase1_deblur.py` | 5.1, Experiment 1: ISTA vs FISTA, wavelet deblurring | Table 2, Figure 1 |
| `python phase2_denoise.py` | 5.2, Experiment 2a: GP, Chambolle and FGP for TV denoising | Table 3, Figure 2 |
| `python phase2_denoise_patches.py` | 5.2: is FGP's accuracy gap a fluke of one noise draw or one patch? | FGP and GP accuracy over 10 noise draws and 8 patch locations (about 2 minutes) |
| `python phase2_deblur.py` | 5.3, Experiment 2b at λ = 0.01: FISTA-TV vs MFISTA, N = 5, 10, 20 inner steps | Table 4, Figure 3 |
| `python phase2_deblur_lambda.py` | 5.3, Experiment 2b at λ = 0.1 | Table 5, Figure 4, the 10-draw × 3-crop robustness counts, and the box-constraint check |
| `python phase3_ct.py` | 5.4 to 5.7, Experiment 3: sparse-view CT | Tables 6 to 9, Figures 5 to 10 |

Experiment 3 takes about 20 minutes on an Apple Silicon laptop, and the other scripts take a few minutes each. `phase3_ct.py` caches its results in `results/phase3_cache.npz`; delete that file to recompute from scratch.

**Settings.**

- Noise uses NumPy's default generator. Experiments 1 and 2 use seed 0, and the robustness runs use seeds 0 to 9. Experiment 3 uses seed 1000·s + V for slice index s and V views.
- In Experiment 3, λ and the Hann cutoff are tuned on slice 1 by best PSNR, and slices 2 and 3 are held out.
- Morozov's discrepancy principle is reported as a practical check on λ: it takes the largest λ whose residual ‖Hx − g‖ is at most σ√M.

## Code

| File | What it is |
|---|---|
| `operators.py` | Forward operators and their adjoints (Gaussian blur, Haar wavelet, sparse parallel-beam CT projector), adjoint test, power iteration for the Lipschitz constant |
| `algorithms.py` | ISTA and FISTA |
| `tv.py` | TV tools: gradient and divergence, TV denoising (Chambolle 2004, GP, FGP), TV deblurring and reconstruction (ISTA-TV, FISTA-TV, MFISTA) |
| `ct.py` | FBP matched to the projector (Ram-Lak or Hann window with adjustable cutoff), null-space projection via LSQR, LoDoPaB slice loader |
| `check_setup.py` | Import check and adjoint tests |
| `setup.sh` | Creates `.venv` and installs `requirements.txt` |
