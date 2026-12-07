"""Quick sanity check that every package imports and the operators pass their tests."""
import sys
import numpy as np

print(f"Python {sys.version.split()[0]} at {sys.executable}")
for name in ["numpy", "scipy", "skimage", "matplotlib", "pywt", "h5py"]:
    mod = __import__(name)
    print(f"  OK  {name:<11} {mod.__version__}")

from operators import make_blur_operator, build_ct_matrix, adjoint_test

R, RT = make_blur_operator()
print(f"  blur adjoint test (should be ~1e-15): {adjoint_test(R, RT, (256, 256)):.1e}")

H = build_ct_matrix(64, 30)
err = adjoint_test(lambda x: H @ x.ravel(), lambda y: (H.T @ y).reshape(64, 64), (64, 64))
print(f"  CT adjoint test   (should be ~1e-7):  {err:.1e}")
print("\nSetup complete. Next: open phase1_deblur.py and press the Run button.")
