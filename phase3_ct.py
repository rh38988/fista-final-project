"""Phase 3: sparse-view CT reconstruction with FBP, wavelet-l1 (FISTA) and TV (MFISTA + FGP).

  1. lambda chosen by an oracle sweep (best PSNR against the true image) on the first slice,
     for each number of views and each regularizer; Morozov's choice is reported alongside
  2. PSNR / SSIM table on all slices with those lambdas (slices 2 and 3 are held out)
  3. convergence at 60 views: ISTA-TV vs FISTA-TV vs MFISTA (proposal question 3)
  4. null-space comparison at 30 views: P_null of the true image vs the TV and wavelet results

Setup: LoDoPaB-CT ground-truth slices resized to 256 x 256 (values in [0, 1]), parallel-beam
projector over 180 degrees (operators.build_ct_matrix), Gaussian noise on the sinogram with
standard deviation 1% of the sinogram's maximum. All runs start from the FBP image.
Run time: roughly 15 to 30 minutes on a laptop. Results are cached in results/phase3_cache.npz;
delete that file to recompute.
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from algorithms import fista
from ct import fbp, load_slices, null_part
from operators import adjoint_test, build_ct_matrix, lipschitz_constant, make_wavelet
from tv import tv_deblur, tv_norm

N = 256
VIEWS = (30, 60, 120)
NOISE_REL = 0.01
ITERS = 200                          # iterations per reconstruction
N_INNER = 20                         # FGP steps inside each MFISTA iteration (Phase 2 lesson)
LAM_GRID = {"TV": np.logspace(-0.5, 1.5, 9), "Wavelet": np.logspace(0, 2, 9)}
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
CACHE = OUT / "phase3_cache.npz"


def psnr(f, x):
    return peak_signal_noise_ratio(f, x, data_range=f.max() - f.min())


def ssim(f, x):
    return structural_similarity(f, x, data_range=f.max() - f.min())


slices, source = load_slices(N)
print(f"data: {source}")
W, WT = make_wavelet((N, N), "haar", 3)
problems = {}
for na in VIEWS:
    H = build_ct_matrix(N, na).astype(np.float64)
    A = lambda x, H=H: H @ x.ravel()
    AT = lambda r, H=H: (H.T @ r).reshape(N, N)
    L = lipschitz_constant(A, AT, (N, N))
    print(f"{na:>3} views: adjoint test {adjoint_test(A, AT, (N, N)):.1e}, L = {L:.0f}")
    problems[na] = dict(H=H, A=A, AT=AT, L=L)


def make_data(f, na, seed):
    g0 = problems[na]["H"] @ f.ravel()
    sigma = NOISE_REL * g0.max()
    return g0 + sigma * np.random.default_rng(seed).standard_normal(g0.shape), sigma


def recon(method, g, na, lam, iters=ITERS):
    p = problems[na]
    x_fbp = fbp(p["H"], g, N, na)
    if method == "FBP":
        return x_fbp
    if method == "TV":
        x, _ = tv_deblur(p["A"], p["AT"], g, lam, p["L"], x_fbp, iters, inner="fgp", n_inner=N_INNER, monotone=True)
        return x
    Aw = lambda th: p["A"](WT(th)); ATw = lambda r: W(p["AT"](r))
    th, _, _ = fista(Aw, ATw, g, lam, p["L"], W(x_fbp), iters)
    return WT(th)


cache = dict(np.load(CACHE, allow_pickle=True)) if CACHE.exists() else {}
f0 = slices[0]

# ---------------------------------------------------------------- 1. lambda sweep (slice 1)
if "sweep" not in cache:
    t0 = time.time(); sweep = {}
    for na in VIEWS:
        g, sigma = make_data(f0, na, seed=na)
        noise_norm = sigma * np.sqrt(g.size)
        for reg, grid in LAM_GRID.items():
            rows = []
            for lam in grid:
                x = recon(reg, g, na, lam)
                rows.append((lam, psnr(f0, x), ssim(f0, x), np.linalg.norm(problems[na]["A"](x) - g) / noise_norm))
            sweep[(na, reg)] = np.array(rows)
            print(f"  sweep {na:>3} views {reg:<7} done ({time.time()-t0:.0f}s)")
    cache["sweep"] = np.array(sweep, dtype=object)
    np.savez(CACHE, **cache)
sweep = cache["sweep"].item()

best_lam = {}; morozov = {}
print("\nLambda choice on slice 1 (oracle = best PSNR; Morozov (Lecture 06) = the largest lambda whose")
print("residual ||Hx - g|| is at most the noise level delta = sigma * sqrt(M)):")
for na in VIEWS:
    for reg in LAM_GRID:
        s = sweep[(na, reg)]
        i_or = int(np.argmax(s[:, 1]))
        ok = np.where(s[:, 3] <= 1.0)[0]
        i_mo = int(ok[np.argmax(s[ok, 0])]) if len(ok) else int(np.argmin(s[:, 3]))
        best_lam[(na, reg)] = s[i_or, 0]; morozov[(na, reg)] = i_mo
        edge = "  (at the edge of the grid: widen it)" if i_or in (0, len(s) - 1) else ""
        print(f"  {na:>3} views {reg:<7}  oracle lam {s[i_or,0]:7.3g} -> PSNR {s[i_or,1]:.2f} dB | "
              f"Morozov lam {s[i_mo,0]:7.3g} -> PSNR {s[i_mo,1]:.2f} dB{edge}")

# ---------------------------------------------------------------- 2. table on all slices
if "table" not in cache:
    t0 = time.time(); table = {}; recons = {}
    for si, f in enumerate(slices):
        for na in VIEWS:
            g, _ = make_data(f, na, seed=1000 * si + na)
            for method in ("FBP", "Wavelet", "TV"):
                x = recon(method, g, na, best_lam.get((na, method)))
                table[(si, na, method)] = (psnr(f, x), ssim(f, x))
                if si == 0:
                    recons[(na, method)] = x
        print(f"  slice {si+1} done ({time.time()-t0:.0f}s)")
    cache["table"] = np.array(table, dtype=object); cache["recons"] = np.array(recons, dtype=object)
    np.savez(CACHE, **cache)
table = cache["table"].item(); recons = cache["recons"].item()

# FBP with a Hann-windowed ramp filter: the fair classical baseline. Its cutoff is tuned on
# slice 1 exactly like lambda (oracle = best PSNR on a 9-point grid), so every method is tuned.
CUTOFFS = np.round(np.arange(1.0, 0.15, -0.1), 1)
best_cut = {}
print("\nHann FBP cutoff tuned on slice 1 (fraction of Nyquist, oracle = best PSNR):")
for na in VIEWS:
    g, _ = make_data(f0, na, seed=na)
    scores = [psnr(f0, fbp(problems[na]["H"], g, N, na, window="hann", cutoff=c)) for c in CUTOFFS]
    best_cut[na] = CUTOFFS[int(np.argmax(scores))]
    print(f"  {na:>3} views: cutoff {best_cut[na]:.1f} -> {max(scores):.2f} dB (Nyquist cutoff: {scores[0]:.2f} dB)")

fbp_hann = {}
for si, f in enumerate(slices):
    for na in VIEWS:
        g, _ = make_data(f, na, seed=1000 * si + na)
        x = fbp(problems[na]["H"], g, N, na, window="hann", cutoff=best_cut[na])
        table[(si, na, "FBP-Hann")] = (psnr(f, x), ssim(f, x))
        x_ny = fbp(problems[na]["H"], g, N, na, window="hann")
        table[(si, na, "FBP-Hann-Nyquist")] = (psnr(f, x_ny), ssim(f, x_ny))
        if si == 0:
            fbp_hann[na] = x
METHODS = ("FBP", "FBP-Hann", "Wavelet", "TV")

print(f"\nPSNR (dB) / SSIM, mean +- sample SD over {len(slices)} slices (slice 1 was used for tuning):")
print(f"{'views':>6} | {'FBP (Ram-Lak)':>24} | {'FBP (Hann, tuned)':>24} | {'Wavelet-l1':>24} | {'TV':>24}")
for na in VIEWS:
    cells = []
    for m in METHODS:
        v = np.array([table[(si, na, m)] for si in range(len(slices))])
        cells.append(f"{v[:,0].mean():5.2f}+-{v[:,0].std(ddof=1):.2f} / {v[:,1].mean():.3f}+-{v[:,1].std(ddof=1):.3f}")
    print(f"{na:>6} | " + " | ".join(cells))
if len(slices) > 1:
    print("held-out slices only (2 and 3), PSNR / SSIM:")
    for na in VIEWS:
        cells = []
        for m in METHODS + ("FBP-Hann-Nyquist",):
            v = np.array([table[(si, na, m)] for si in range(1, len(slices))])
            cells.append(f"{m} {v[:,0].mean():.2f} / {v[:,1].mean():.3f}")
        print(f"{na:>6} | " + " | ".join(cells))
    from scipy.stats import t as student_t
    tq = student_t.ppf(0.975, len(slices) - 1)
    print(f"paired PSNR differences over the {len(slices)} slices, mean with 95% t-interval (dB):")
    for na in VIEWS:
        row = []
        for other in ("FBP-Hann", "Wavelet"):
            d = np.array([table[(si, na, "TV")][0] - table[(si, na, other)][0] for si in range(len(slices))])
            row.append(f"TV - {other}: {d.mean():.2f} +- {tq * d.std(ddof=1) / np.sqrt(len(d)):.2f} (min {d.min():.2f})")
        d = np.array([table[(si, na, "FBP-Hann")][0] - table[(si, na, "Wavelet")][0] for si in range(len(slices))])
        row.append(f"Hann - Wavelet: {d.mean():.2f} +- {tq * d.std(ddof=1) / np.sqrt(len(d)):.2f}")
        print(f"  {na:>3} views | " + " | ".join(row))

# ---------------------------------------------------------------- 3. convergence at 60 views
if "conv" not in cache:
    t0 = time.time()
    na = 60; p = problems[na]; lam = best_lam[(na, "TV")]
    g, _ = make_data(f0, na, seed=na)
    x0 = fbp(p["H"], g, N, na)
    conv = {}
    for name, kw in (("ISTA-TV", dict(momentum=False)), ("FISTA-TV", dict(monotone=False)), ("MFISTA-TV", dict(monotone=True))):
        conv[name] = tv_deblur(p["A"], p["AT"], g, lam, p["L"], x0, 300, inner="fgp", n_inner=N_INNER, **kw)[1]
    _, h_ref = tv_deblur(p["A"], p["AT"], g, lam, p["L"], x0, 1500, inner="fgp", n_inner=50, monotone=True)
    conv["F*"] = min(h_ref.min(), *[h.min() for h in conv.values()])
    cache["conv"] = np.array(conv, dtype=object); np.savez(CACHE, **cache)
    print(f"  convergence runs done ({time.time()-t0:.0f}s)")
conv = cache["conv"].item()
F_star = conv["F*"]
print(f"\nConvergence at 60 views (TV, lam = {best_lam[(60,'TV')]:.3g}), F(x_k) - F*:")
for name in ("ISTA-TV", "FISTA-TV", "MFISTA-TV"):
    h = conv[name]
    print(f"  {name:<10} k=50 {h[49]-F_star:9.3e}   k=100 {h[99]-F_star:9.3e}   k=300 {h[299]-F_star:9.3e}")

# ---------------------------------------------------------------- 4. null space at 30 views
if "null" not in cache:
    H30 = problems[30]["H"]
    nulls = {"True image": null_part(H30, f0), "TV": null_part(H30, recons[(30, "TV")]),
             "Wavelet-l1": null_part(H30, recons[(30, "Wavelet")]), "FBP": null_part(H30, recons[(30, "FBP")])}
    cache["null"] = np.array(nulls, dtype=object); np.savez(CACHE, **cache)
nulls = cache["null"].item()
ref = nulls["True image"]
print("\nNull space at 30 views (slice 1):")
print(f"  ||H P_null f_true|| / ||H f_true|| = "
      f"{np.linalg.norm(problems[30]['H'] @ ref.ravel()) / np.linalg.norm(problems[30]['H'] @ f0.ravel()):.1e}  (should be ~0)")
print(f"  ||P_null f_true|| / ||f_true|| = {np.linalg.norm(ref)/np.linalg.norm(f0):.3f}  (share of the image the scanner cannot see)")
for k in ("FBP", "Wavelet-l1", "TV"):
    err = np.linalg.norm(nulls[k] - ref) / np.linalg.norm(ref)
    corr = np.vdot(nulls[k], ref) / (np.linalg.norm(nulls[k]) * np.linalg.norm(ref))
    print(f"  {k:<10} relative error vs true null part {err:.3f}   correlation {corr:.3f}")

# where does each method's error live? split e = x - f into its null-space part and its measured part
if "errsplit" not in cache or cache["errsplit"].item().get("cutoff") != best_cut[30]:
    H30 = problems[30]["H"]; split = {"cutoff": best_cut[30]}
    for k, x in (("FBP-Hann", fbp_hann[30]), ("Wavelet", recons[(30, "Wavelet")]), ("TV", recons[(30, "TV")])):
        e = x - f0; e_null = null_part(H30, e)
        split[k] = (np.sum(e ** 2), np.sum(e_null ** 2), np.sum((e - e_null) ** 2))
    cache["errsplit"] = np.array(split, dtype=object); np.savez(CACHE, **cache)
split = cache["errsplit"].item()
print("\nSquared error split at 30 views (slice 1): total = null-space part + measured part")
for k in ("FBP-Hann", "Wavelet", "TV"):
    tot, nul, rng = split[k]
    print(f"  {k:<9} total {tot:8.2f}   null space {nul:8.2f}   measured {rng:8.2f}")
for other in ("FBP-Hann", "Wavelet"):
    d_tot = split[other][0] - split["TV"][0]; d_null = split[other][1] - split["TV"][1]
    print(f"  TV's reduction vs {other}: {d_tot:.2f}, of which {100 * d_null / d_tot:.0f}% in the null space")

# ---------------------------------------------------------------- figures
vmax = f0.max()
zy, zx = slice(60, 156), slice(30, 126)                     # zoom region on the left side of the image
CBAR_LABEL = "attenuation (normalized), same range in every panel"
COLS = [("True", None), ("FBP (Ram-Lak)", "FBP"), ("FBP (Hann, tuned)", "Hann"), ("Wavelet-l1 (Haar)", "Wavelet"), ("TV", "TV")]
def panel_image(key, na):
    return {None: f0, "FBP": recons[(na, "FBP")], "Hann": fbp_hann[na],
            "Wavelet": recons[(na, "Wavelet")], "TV": recons[(na, "TV")]}[key]
fig, axs = plt.subplots(len(VIEWS), 5, figsize=(16, 3.3 * len(VIEWS)), constrained_layout=True)
for r, na in enumerate(VIEWS):
    for c, (title, key) in enumerate(COLS):
        img = panel_image(key, na)
        ax = axs[r, c]; im = ax.imshow(np.clip(img, 0, vmax), cmap="gray", vmin=0, vmax=vmax)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title if key is None else f"{title}\n{psnr(f0, img):.1f} dB", fontsize=14)
    axs[r, 0].set_ylabel(f"{na} views", fontsize=15)
axs[0, 0].add_patch(plt.Rectangle((zx.start, zy.start), zx.stop - zx.start, zy.stop - zy.start,
                                  fill=False, edgecolor="#eb6834", lw=2))
cb = fig.colorbar(im, ax=axs, shrink=0.6); cb.set_label(CBAR_LABEL, fontsize=14); cb.ax.tick_params(labelsize=12)
plt.savefig(OUT / "phase3_recons.png", dpi=150)

fig, axs = plt.subplots(1, 5, figsize=(16, 3.9), constrained_layout=True)
for ax, (title, key) in zip(axs, COLS):
    im = ax.imshow(np.clip(panel_image(key, 30)[zy, zx], 0, vmax), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=14); ax.axis("off")
cb = fig.colorbar(im, ax=axs, shrink=0.9); cb.set_label("attenuation (normalized)", fontsize=13)
plt.savefig(OUT / "phase3_zoom30.png", dpi=150)

# failure case: what TV gets wrong at 30 views (absolute error, same scale for TV and wavelet)
err_tv = np.abs(recons[(30, "TV")] - f0); err_wav = np.abs(recons[(30, "Wavelet")] - f0)
emax = np.percentile(np.concatenate([err_tv.ravel(), err_wav.ravel()]), 99.5)
fig, axs = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
axs[0].imshow(f0, cmap="gray", vmin=0, vmax=vmax); axs[0].set_title("True slice", fontsize=12)
im = axs[1].imshow(err_wav, cmap="magma", vmin=0, vmax=emax); axs[1].set_title("|Wavelet-l1 - true|, 30 views", fontsize=12)
axs[2].imshow(err_tv, cmap="magma", vmin=0, vmax=emax); axs[2].set_title("|TV - true|, 30 views", fontsize=12)
for ax in axs: ax.axis("off")
fig.colorbar(im, ax=axs[1:], shrink=0.8, label="absolute error (same scale; clipped at the 99.5th percentile)")
plt.savefig(OUT / "phase3_failure30.png", dpi=150)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
colors = {"TV": "#2a78d6", "Wavelet": "#eb6834"}; styles = {30: ":", 60: "--", 120: "-"}
for na in VIEWS:
    for reg in LAM_GRID:
        s = sweep[(na, reg)]; i_or = int(np.argmax(s[:, 1])); i_mo = morozov[(na, reg)]
        axs[0].semilogx(s[:, 0], s[:, 1], styles[na], marker="o", ms=3, color=colors[reg], label=f"{reg}, {na} views")
        axs[1].semilogx(s[:, 0], s[:, 3], styles[na], marker="o", ms=3, color=colors[reg])
        axs[0].plot(s[i_or, 0], s[i_or, 1], "*", ms=13, color=colors[reg], mec="k", mew=0.6)
        axs[1].plot(s[i_mo, 0], s[i_mo, 3], "s", ms=8, mfc="none", mec=colors[reg], mew=1.6)
axs[0].plot([], [], "k*", ms=11, label="oracle pick"); axs[1].plot([], [], "ks", ms=7, mfc="none", label="Morozov pick")
axs[0].set_xlabel(r"$\lambda$"); axs[0].set_ylabel("PSNR (dB), slice 1")
axs[1].axhline(1, color="gray", lw=1); axs[1].set_xlabel(r"$\lambda$"); axs[1].set_ylabel(r"$\|Hx-g\| \,/\, \sigma\sqrt{M}$")
axs[1].set_title(r"Morozov: largest $\lambda$ at or below the line", fontsize=10); axs[1].legend(loc="upper left", fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.14, 1, 1)); plt.savefig(OUT / "phase3_lambda_sweep.png", dpi=110)

fig, ax = plt.subplots(figsize=(6, 4.2))
for name, ls in (("ISTA-TV", "-"), ("FISTA-TV", "--"), ("MFISTA-TV", ":")):
    h = conv[name]; ax.semilogy(np.arange(1, len(h) + 1), np.maximum(h - F_star, 1e-12), ls, label=name)
ax.set_xlabel("iteration k"); ax.set_ylabel(r"$F(x_k) - F^*$"); ax.set_title("TV reconstruction, 60 views", fontsize=10); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "phase3_convergence.png", dpi=110)

lim = np.abs(ref).max()
fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))
for ax, k in zip(axs, ("True image", "Wavelet-l1", "TV")):
    im = ax.imshow(nulls[k], cmap="RdBu_r", vmin=-lim, vmax=lim); ax.axis("off")
    ax.set_title(f"P_null of {k}" + ("" if k == "True image" else " reconstruction"), fontsize=11)
fig.colorbar(im, ax=axs, shrink=0.8, label="null-space component (attenuation, normalized)")
plt.savefig(OUT / "phase3_nullspace.png", dpi=110, bbox_inches="tight")
print(f"\nsaved figures to {OUT}")
plt.show()
