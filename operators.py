"""Forward operators H (what the 'scanner' does) and their adjoints H^T.

Every operator here comes with an adjoint, because FISTA uses both in every iteration.
"""
import numpy as np
import pywt
import scipy.sparse as sp
from scipy.ndimage import correlate


# ---------------------------------------------------------------- blur (papers 1 and 2)
def gaussian_psf(size=9, sigma=4.0):
    """The paper's blur kernel: size x size Gaussian with standard deviation sigma."""
    ax = np.arange(size) - size // 2
    g = np.exp(-ax**2 / (2 * sigma**2))
    psf = np.outer(g, g)
    return psf / psf.sum()


def make_blur_operator(size=9, sigma=4.0):
    """Returns (R, RT). Symmetric kernel + reflexive boundary => R is its own adjoint."""
    psf = gaussian_psf(size, sigma)
    R = lambda img: correlate(img, psf, mode="reflect")
    return R, R


# ---------------------------------------------------------------- orthogonal Haar wavelet
def make_wavelet(shape, wavelet="haar", level=3):
    """Returns (W, WT): W turns an image into wavelet coefficients, WT turns them back.
    Haar with 'periodization' is orthogonal, so WT is both the adjoint and the inverse of W."""
    _, slices = pywt.coeffs_to_array(pywt.wavedec2(np.zeros(shape), wavelet, level=level, mode="periodization"))

    def W(img):
        arr, _ = pywt.coeffs_to_array(pywt.wavedec2(img, wavelet, level=level, mode="periodization"))
        return arr

    def WT(arr):
        coeffs = pywt.array_to_coeffs(arr, slices, output_format="wavedec2")
        return pywt.waverec2(coeffs, wavelet, mode="periodization")

    return W, WT


# ---------------------------------------------------------------- CT projector (Phase 3)
def build_ct_matrix(n, n_angles, n_det=None):
    """Parallel-beam CT projector for an n x n image, as a sparse matrix H.
    H @ image.ravel() gives the sinogram; H.T is the exact adjoint (backprojection)."""
    n_det = n_det or int(np.ceil(n * np.sqrt(2))) + 1
    c = np.arange(n) - (n - 1) / 2
    X, Y = np.meshgrid(c, -c)
    X, Y = X.ravel(), Y.ravel()
    pix = np.arange(n * n)
    rows, cols, vals = [], [], []
    for a, th in enumerate(np.linspace(0, np.pi, n_angles, endpoint=False)):
        s = X * np.cos(th) + Y * np.sin(th) + (n_det - 1) / 2
        i0 = np.floor(s).astype(int)
        w1 = s - i0
        for idx, w in ((i0, 1 - w1), (i0 + 1, w1)):
            ok = (idx >= 0) & (idx < n_det)
            rows.append(a * n_det + idx[ok]); cols.append(pix[ok]); vals.append(w[ok])
    return sp.csr_matrix(
        (np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_angles * n_det, n * n),
    )


# ---------------------------------------------------------------- checks
def adjoint_test(A, AT, shape, seed=0):
    """Relative error of <A u, v> vs <u, A^T v> for random u, v. Should be ~0."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(shape)
    Au = A(u)
    v = rng.standard_normal(np.shape(Au))
    lhs, rhs = np.vdot(Au, v), np.vdot(u, AT(v))
    return abs(lhs - rhs) / abs(lhs)


def lipschitz_constant(A, AT, shape, n_iter=50, seed=0):
    """L = 2 * largest eigenvalue of A^T A (power iteration), for f(x) = ||A x - b||^2."""
    z = np.random.default_rng(seed).standard_normal(shape)
    s = 1.0
    for _ in range(n_iter):
        z = AT(A(z))
        s = np.linalg.norm(z)
        z /= s
    return 2 * s
