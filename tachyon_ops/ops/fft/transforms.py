"""FFT transform and frequency-shift operators (CUDA + CANN lowering).

Test matrix (small sizes, N in 4..16, norm=None plus forward/ortho coverage):
  * full complex transforms: fft_fft/fft2/fftn, ifft_ifft/ifft2/ifftn (complex64)
  * real->onesided-complex: rfft/rfft2/rfftn, ihfft/ihfft2/ihfftn (float32 -> complex64)
  * onesided-complex->real: irfft/irfft2/irfftn, hfft/hfft2/hfftn (complex64 -> float32)
  * shifts: fft_fftshift (all dims, odd length), fft_ifftshift (dims (0,2))
"""

from ._common import _register_shift, _register_transform

TRANSFORMS = [
    (
        "tachyon_fft_fft", "fft",
        {"in_shape": [2, 8], "in_dtype": "complex64", "dim": -1, "n": None, "norm": None},
        "1-D complex FFT along dim=-1 on (2,8), N=8, norm=None.",
    ),
    (
        "tachyon_fft_ifft", "ifft",
        {"in_shape": [2, 8], "in_dtype": "complex64", "dim": -1, "n": None, "norm": None},
        "1-D complex IFFT along dim=-1 on (2,8), N=8, norm=None (1/N scaling).",
    ),
    (
        "tachyon_fft_rfft", "rfft",
        {"in_shape": [2, 8], "in_dtype": "float32", "dim": -1, "n": None, "norm": None},
        "1-D real-to-complex FFT on (2,8): onesided output (2,5), norm=None.",
    ),
    (
        "tachyon_fft_irfft", "irfft",
        {"in_shape": [2, 5], "in_dtype": "complex64", "dim": -1, "n": None, "norm": None},
        "1-D onesided-complex-to-real inverse FFT on (2,5): default output length 2*(5-1)=8, norm=None.",
    ),
    (
        "tachyon_fft_hfft", "hfft",
        {"in_shape": [2, 5], "in_dtype": "complex64", "dim": -1, "n": None, "norm": None},
        "1-D Hermitian-to-real FFT on (2,5): default output length 2*(5-1)=8, norm=None.",
    ),
    (
        "tachyon_fft_ihfft", "ihfft",
        {"in_shape": [2, 8], "in_dtype": "float32", "dim": -1, "n": None, "norm": None},
        "1-D real-to-onesided-complex inverse FFT on (2,8): output (2,5), norm=None.",
    ),
    (
        "tachyon_fft_fft2", "fft2",
        {"in_shape": [2, 4, 8], "in_dtype": "complex64", "dims": [-2, -1], "s": None, "norm": None},
        "2-D complex FFT over dims (-2,-1) on (2,4,8) with a leading batch dim, s=None, norm=None.",
    ),
    (
        "tachyon_fft_ifft2", "ifft2",
        {"in_shape": [2, 4, 8], "in_dtype": "complex64", "dims": [-2, -1], "s": None, "norm": "ortho"},
        "2-D complex IFFT over dims (-2,-1) on (2,4,8), norm='ortho' (1/sqrt(32)).",
    ),
    (
        "tachyon_fft_fftn", "fftn",
        {"in_shape": [2, 4, 8], "in_dtype": "complex64", "dims": None, "s": None, "norm": None},
        "3-D complex FFT over all dims of (2,4,8), s=None, dim=None, norm=None.",
    ),
    (
        "tachyon_fft_ifftn", "ifftn",
        {"in_shape": [2, 4, 8], "in_dtype": "complex64", "dims": None, "s": None, "norm": "forward"},
        "3-D complex IFFT over all dims of (2,4,8), norm='forward' (unnormalised inverse).",
    ),
    (
        "tachyon_fft_rfft2", "rfft2",
        {"in_shape": [2, 4, 8], "in_dtype": "float32", "dims": [-2, -1], "s": None, "norm": None},
        "2-D real FFT over dims (-2,-1) on (2,4,8): onesided (2,4,5), norm=None.",
    ),
    (
        "tachyon_fft_irfft2", "irfft2",
        {"in_shape": [2, 4, 5], "in_dtype": "complex64", "dims": [-2, -1], "s": None, "norm": None},
        "2-D inverse real FFT over dims (-2,-1) from onesided (2,4,5) to (2,4,8), norm=None.",
    ),
    (
        "tachyon_fft_rfftn", "rfftn",
        {"in_shape": [2, 4, 8], "in_dtype": "float32", "dims": None, "s": None, "norm": "ortho"},
        "3-D real FFT over all dims of (2,4,8): onesided (2,4,5), norm='ortho'.",
    ),
    (
        "tachyon_fft_irfftn", "irfftn",
        {"in_shape": [2, 4, 5], "in_dtype": "complex64", "dims": None, "s": None, "norm": None},
        "3-D inverse real FFT over all dims from onesided (2,4,5) to (2,4,8), norm=None.",
    ),
    (
        "tachyon_fft_hfft2", "hfft2",
        {"in_shape": [2, 4, 5], "in_dtype": "complex64", "dims": [-2, -1], "s": None, "norm": None},
        "2-D Hermitian-to-real FFT over dims (-2,-1): (2,4,5) -> (2,4,8), norm=None.",
    ),
    (
        "tachyon_fft_ihfft2", "ihfft2",
        {"in_shape": [2, 4, 8], "in_dtype": "float32", "dims": [-2, -1], "s": None, "norm": None},
        "2-D real-to-Hermitian inverse FFT over dims (-2,-1): (2,4,8) -> (2,4,5), norm=None.",
    ),
    (
        "tachyon_fft_hfftn", "hfftn",
        {"in_shape": [2, 4, 5], "in_dtype": "complex64", "dims": None, "s": None, "norm": None},
        "3-D Hermitian-to-real FFT over all dims: (2,4,5) -> (2,4,8), norm=None.",
    ),
    (
        "tachyon_fft_ihfftn", "ihfftn",
        {"in_shape": [2, 4, 8], "in_dtype": "float32", "dims": None, "s": None, "norm": "backward"},
        "3-D real-to-Hermitian inverse FFT over all dims: (2,4,8) -> (2,4,5), norm='backward'.",
    ),
]

for _name, _kind, _cfg, _note in TRANSFORMS:
    _register_transform(_name, _kind, _cfg, notes=_note)

_register_shift(
    "tachyon_fft_fftshift",
    {"in_shape": [2, 5], "in_dtype": "complex64", "dims": None, "roll": "right"},
    notes="aten::fft_fftshift primary overload on complex64 (2,5) with dims=None (shift both dims; odd length 5).",
)
_register_shift(
    "tachyon_fft_ifftshift",
    {"in_shape": [3, 4, 5], "in_dtype": "complex64", "dims": [0, 2], "roll": "left"},
    notes="aten::fft_ifftshift primary overload on complex64 (3,4,5) with dims=[0,2] (roll left by N//2 on dims 0 and 2).",
)

__all__ = []
