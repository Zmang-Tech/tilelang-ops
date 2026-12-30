"""Spatial operator family: convolution, pooling, padding, grid sampling and upsampling."""

from . import _conv, _grid, _pad, _pool, _unfold, _upsample


def register_all():
    _conv.register_all()
    _pool.register_all()
    _pad.register_all()
    _unfold.register_all()
    _upsample.register_all()
    _grid.register_all()


register_all()
