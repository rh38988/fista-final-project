"""CT tools for Phase 3: filtered backprojection (FBP) matched to the sparse-matrix projector,
the null-space projection, and data loading (LoDoPaB-CT slices or a phantom fallback)."""
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import lsqr


# ---------------------------------------------------------------- FBP
def ramp_filter(sino, n_det, window="ramlak", cutoff=1.0):
    """Filter each projection (row) with the Ram-Lak ramp filter (detector spacing 1 pixel).
    The filter is built from its exact spatial-domain kernel, which avoids a DC offset.
    window="hann" multiplies it by a Hann window that reaches zero at `cutoff` x Nyquist
    (cutoff=1.0 is the standard Hann window; smaller values smooth more). The sinogram is
    zero-padded to the next power of two at least twice the detector length."""
    n_pad = int(2 ** np.ceil(np.log2(2 * n_det)))
    k = np.arange(-n_pad // 2, n_pad // 2)
    h = np.zeros(n_pad)
    h[n_pad // 2] = 0.25
    odd = (k % 2) == 1
    h[odd] = -1.0 / (np.pi * k[odd]) ** 2
    Hf = np.real(np.fft.fft(np.fft.ifftshift(h)))
    if window == "hann":
        freq = np.fft.fftfreq(n_pad)                      # cycles per sample, Nyquist = 0.5
        fc = 0.5 * cutoff
        Hf *= np.where(np.abs(freq) <= fc, 0.5 * (1 + np.cos(np.pi * freq / fc)), 0.0)
    S = np.fft.fft(sino, n=n_pad, axis=1)
    return np.real(np.fft.ifft(S * Hf, axis=1))[:, :n_det]


def fbp(H, g, n, n_angles, window="ramlak", cutoff=1.0):
    """FBP that uses the same geometry as H: ramp-filter the sinogram, backproject with H^T."""
    n_det = H.shape[0] // n_angles
    q = ramp_filter(g.reshape(n_angles, n_det), n_det, window, cutoff)
    return (np.pi / n_angles) * (H.T @ q.ravel()).reshape(n, n)


# ---------------------------------------------------------------- null space
def null_part(H, f, iters=1000):
    """P_null f: the part of image f the scanner cannot see (H applied to it is ~0).
    measured part z = minimum-norm image with the same sinogram as f (least squares, from 0)."""
    z = lsqr(H, H @ f.ravel(), atol=1e-10, btol=1e-10, iter_lim=iters)[0]
    return f - z.reshape(f.shape)


# ---------------------------------------------------------------- data
def load_slices(n=256, indices=(18, 36, 72), data_dir=Path(__file__).parent / "data"):
    """LoDoPaB-CT ground-truth slices (values in [0, 1]) resized to n x n, if a
    ground_truth_*.hdf5 file is in data/; otherwise the Shepp-Logan phantom."""
    from skimage.transform import resize
    files = sorted(Path(data_dir).glob("ground_truth_*.hdf5"))
    if files:
        import h5py
        with h5py.File(files[0], "r") as fh:
            d = fh["data"]
            slices = [resize(d[i].astype(float), (n, n), anti_aliasing=True) for i in indices]
        return slices, f"LoDoPaB-CT {files[0].name}, slices {list(indices)}"
    from skimage.data import shepp_logan_phantom
    return [resize(shepp_logan_phantom(), (n, n), anti_aliasing=True)], "Shepp-Logan phantom (no LoDoPaB file in data/)"
