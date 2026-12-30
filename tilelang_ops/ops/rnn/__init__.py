"""RNN operator family: ATen RNNs, vendor RNN layers and quantized RNNs."""

from .core import register_aten_rnns
from .vendor import register_all as _register_vendor

register_aten_rnns()
_register_vendor()
