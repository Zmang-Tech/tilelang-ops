# TachyonOps Operator Catalog — 超光算子库 v0.2.0 (`ops-v001`)
This catalog lists every ATen base operator in `docs/OPS.md` under its canonical TachyonOps name (`tachyon_<op>`), its family, whether it is implemented with a TileLang device kernel or host/meta semantics, and the canonical test case exercised by `test_ops.sh` (see each module's `notes`/docstrings for details).
- Total operators: **705**
- TileLang device-kernel operators: **656**
- Host/meta operators (no device kernel needed): **49**

## Host/meta operators

These operators are pure metadata/view operations (shape/stride/dtype inspection, views, memory pinning) whose semantics are identical on CUDA and CANN and are executed host-side, exactly as in ATen's meta kernels:

`tachyon_alias`, `tachyon_as_strided`, `tachyon_as_strided_`, `tachyon_broadcast_tensors`, `tachyon_dense_dim`, `tachyon_detach`, `tachyon_diagonal`, `tachyon_dim`, `tachyon_expand`, `tachyon_is_coalesced`, `tachyon_is_complex`, `tachyon_is_contiguous`, `tachyon_is_non_overlapping_and_dense`, `tachyon_is_pinned`, `tachyon_is_same_size`, `tachyon_is_strides_like_format`, `tachyon_item`, `tachyon_lift`, `tachyon_lift_fresh`, `tachyon_meshgrid`, `tachyon_name`, `tachyon_narrow`, `tachyon_numel`, `tachyon_permute`, `tachyon_pin_memory`, `tachyon_reshape`, `tachyon_select`, `tachyon_set_`, `tachyon_size`, `tachyon_slice`, `tachyon_sparse_dim`, `tachyon_squeeze`, `tachyon_storage_offset`, `tachyon_stride`, `tachyon_sym_constrain_range`, `tachyon_sym_constrain_range_for_size`, `tachyon_sym_numel`, `tachyon_sym_size`, `tachyon_sym_storage_offset`, `tachyon_sym_stride`, `tachyon_t`, `tachyon_t_`, `tachyon_transpose`, `tachyon_transpose_`, `tachyon_unsqueeze`, `tachyon_unsqueeze_`, `tachyon_view`, `tachyon_view_as_complex`, `tachyon_view_as_real`

## Per-group counts

| Group | Ops | Device kernels | Host/meta |
| :--- | ---: | ---: | ---: |
| `elementwise` | 251 | 251 | 0 |
| `fft` | 22 | 22 | 0 |
| `indexing` | 66 | 62 | 4 |
| `linalg` | 21 | 21 | 0 |
| `matmul` | 17 | 17 | 0 |
| `meta` | 87 | 42 | 45 |
| `nn` | 37 | 37 | 0 |
| `random` | 31 | 31 | 0 |
| `reduction` | 48 | 48 | 0 |
| `rnn` | 9 | 9 | 0 |
| `spatial` | 53 | 53 | 0 |
| `special` | 63 | 63 | 0 |

## Full operator list

| Operator | Group | Implementation | In-place | Canonical test case / notes |
| :--- | :--- | :--- | :---: | :--- |
| `tachyon_abs` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_abs_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_absolute` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_absolute_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_acos` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_acos_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_acosh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_acosh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_adaptive_max_pool2d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 5, 6], "out_shape": [1, 2, 3, 3], "output_size": [3, 3]} |
| `tachyon_adaptive_max_pool2d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 5, 6], "out_shape": [1, 2, 3, 3], "output_size": [3, 3]} |
| `tachyon_adaptive_max_pool3d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 4, 5, 5], "out_shape": [1, 2, 2, 3, 3], "output_size": [2, 3, 3]} |
| `tachyon_adaptive_max_pool3d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 4, 5, 5], "out_shape": [1, 2, 2, 3, 3], "output_size": [2, 3, 3]} |
| `tachyon_add` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_add_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_addbmm` | matmul | TileLang kernel |  | config: {"a_seed": 0, "alpha": 0.7, "b": 2, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_addbmm_` | matmul | TileLang kernel | yes | config: {"a_seed": 0, "alpha": 0.7, "b": 2, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_addcdiv` | elementwise | TileLang kernel |  | config: {"arity": 3, "gens": ["normal", "normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1], [1, 8, 1]], ... |
| `tachyon_addcdiv_` | elementwise | TileLang kernel | yes | config: {"arity": 3, "gens": ["normal", "normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1], [1, 8, 1]], ... |
| `tachyon_addcmul` | elementwise | TileLang kernel |  | config: {"arity": 3, "gens": ["normal", "normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1], [1, 8, 1]... |
| `tachyon_addcmul_` | elementwise | TileLang kernel | yes | config: {"arity": 3, "gens": ["normal", "normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1], [1, 8, 1]... |
| `tachyon_addmm` | matmul | TileLang kernel |  | config: {"a_seed": 0, "alpha": 0.7, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_addmm_` | matmul | TileLang kernel | yes | config: {"a_seed": 0, "alpha": 0.7, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_addmv` | matmul | TileLang kernel |  | config: {"a_seed": 0, "alpha": 0.8, "b_seed": 1, "beta": 0.4, "c_seed": 2, "k": 5, "m": 4, "threads": 64} |
| `tachyon_addmv_` | matmul | TileLang kernel | yes | config: {"a_seed": 0, "alpha": 0.8, "b_seed": 1, "beta": 0.4, "c_seed": 2, "k": 5, "m": 4, "threads": 64} |
| `tachyon_addr` | matmul | TileLang kernel |  | config: {"a_seed": 0, "alpha": 0.7, "b_seed": 1, "beta": 0.5, "c_seed": 2, "m": 4, "n": 5, "threads": 64} |
| `tachyon_affine_grid_generator` | spatial | TileLang kernel |  | config: {"align_corners": false, "size": [2, 3, 4, 5], "theta_shape": [2, 2, 3]} |
| `tachyon_alias` | meta | host/meta |  | aten::alias primary overload; tested on a transposed (4,3) view with stride (1,4). |
| `tachyon_alias_copy` | meta | TileLang kernel |  | Transposed (4,3) input is materialised into a contiguous (4,3) tensor. |
| `tachyon_all` | reduction | TileLang kernel |  | Full reduction (default overload); input forces a False element so all() is False. |
| `tachyon_alpha_dropout` | random | TileLang kernel |  | ATen CUDA formula: a=1/sqrt((alpha^2*p+1)*(1-p)); keep=a*(x-alpha*p), drop=alpha*a*(1-p), alpha=-1.7580993408473766 |
| `tachyon_amax` | reduction | TileLang kernel |  | Canonical overload with dim=[1], keepdim=False. |
| `tachyon_amin` | reduction | TileLang kernel |  | Canonical overload with dim=[1], keepdim=False. |
| `tachyon_aminmax` | reduction | TileLang kernel |  | Default full reduction (dim=None) returning (min, max) as two 0-d tensors. |
| `tachyon_angle` | special | TileLang kernel |  | complex64 -> float32 atan2(imag, real); re,im ~ N(0,1). |
| `tachyon_any` | reduction | TileLang kernel |  | Full reduction (default overload); input forces a True element so any() is True. |
| `tachyon_arange` | meta | TileLang kernel |  | Primary overload arange(Scalar end=8); int64 output [0..7] via TileLang index kernel. |
| `tachyon_arccos` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_arccos_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_arccosh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_arccosh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_arcsin` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_arcsin_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_arcsinh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_arcsinh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_arctan` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_arctan2` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_arctan2_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_arctan_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_arctanh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_arctanh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_argmax` | reduction | TileLang kernel |  | dim=1 keepdim=False; continuous random input avoids ties (first index on ties). |
| `tachyon_argmin` | reduction | TileLang kernel |  | dim=1 keepdim=False; continuous random input avoids ties (first index on ties). |
| `tachyon_as_strided` | meta | host/meta |  | aten::as_strided primary overload; size [2,3], stride [2,1], storage_offset 1. |
| `tachyon_as_strided_` | meta | host/meta | yes | In-place metadata update; runner compares the returned tensor and mutated input. |
| `tachyon_as_strided_copy` | meta | TileLang kernel |  | as_strided view (size [2,3], stride [2,1], offset 1) materialised into contiguous (2,3). |
| `tachyon_as_strided_scatter` | meta | TileLang kernel |  | Two TileLang kernels: copy self -> out, then scatter src into the as_strided region (size [2,2], stride [2,1], storage_offset 1); cf. PyTorch reference output. |
| `tachyon_asin` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_asin_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_asinh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_asinh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_atan` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_atan2` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_atan2_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_atan_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_atanh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_atanh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_avg_pool2d` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "count_include_pad": false, "dilation": [1, 1], "divisor_override": null, "input_shape": [1, 2, 5, 6], "kernel": [3, 2], "out_shape": [1, 2, 3, 4], "... |
| `tachyon_avg_pool2d_backward` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "count_include_pad": false, "dilation": [1, 1], "divisor_override": null, "input_shape": [1, 2, 5, 6], "kernel": [3, 2], "out_shape": [1, 2, 3, 4], "... |
| `tachyon_avg_pool3d` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "count_include_pad": false, "dilation": [1, 1, 1], "divisor_override": null, "input_shape": [1, 2, 4, 5, 5], "kernel": [2, 2, 2], "out_shape": [1, 2,... |
| `tachyon_avg_pool3d_backward` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "count_include_pad": false, "dilation": [1, 1, 1], "divisor_override": null, "input_shape": [1, 2, 4, 5, 5], "kernel": [2, 2, 2], "out_shape": [1, 2,... |
| `tachyon_baddbmm` | matmul | TileLang kernel |  | config: {"a_seed": 0, "alpha": 0.7, "b": 2, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_baddbmm_` | matmul | TileLang kernel | yes | config: {"a_seed": 0, "alpha": 0.7, "b": 2, "b_seed": 1, "beta": 0.5, "c_seed": 2, "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_batch_norm_backward` | nn | TileLang kernel |  | train formula with supplied save stats (observed ATen composite behavior); update=True, reserve empty uint8 metadata |
| `tachyon_bernoulli` | random | TileLang kernel |  | aten::bernoulli (primary overload); p values are self; float32 tested |
| `tachyon_bernoulli_` | random | TileLang kernel |  | aten::bernoulli_.Tensor (primary overload); self modified in place; runner inplace=False because compare is property-based |
| `tachyon_binary_cross_entropy` | nn | TileLang kernel |  | weight is same-shape; reduction=1 (mean); self in [0.05,0.95] to stay interior |
| `tachyon_binary_cross_entropy_backward` | nn | TileLang kernel |  | grad_output is a 0-d scalar tensor because reduction=1; mean grad scales by 1/numel |
| `tachyon_binary_cross_entropy_with_logits` | nn | TileLang kernel |  | weight and pos_weight are same-shape broadcastable tensors |
| `tachyon_bincount` | reduction | TileLang kernel |  | Canonical weights=None, minlength=6 with values in [0,5]; output length max(minlength, max+1)=6 is host shape metadata. |
| `tachyon_bitwise_and` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_bitwise_and_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_bitwise_left_shift` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["int", "int_pos"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": [... |
| `tachyon_bitwise_left_shift_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["int", "int_pos"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": [... |
| `tachyon_bitwise_not` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["int"], "in_dtype": "int32", "in_dtypes": ["int32"], "in_shapes": [[1024]], "out_dtype": "int32", "out_dtypes": ["int32"], "out_shape": [1024], "pa... |
| `tachyon_bitwise_not_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["int"], "in_dtype": "int32", "in_dtypes": ["int32"], "in_shapes": [[1024]], "out_dtype": "int32", "out_dtypes": ["int32"], "out_shape": [1024], "pa... |
| `tachyon_bitwise_or` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_bitwise_or_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_bitwise_right_shift` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["int", "int_pos"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": [... |
| `tachyon_bitwise_right_shift_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["int", "int_pos"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": [... |
| `tachyon_bitwise_xor` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_bitwise_xor_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["int", "int"], "in_dtype": "int32", "in_dtypes": ["int32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "int32", "out_dtypes": ["int... |
| `tachyon_block_diag` | indexing | TileLang kernel |  | test: shapes [[2,2],[1,2],[2]] (1-D treated as 1xN block like torch) |
| `tachyon_bmm` | matmul | TileLang kernel |  | config: {"a_seed": 0, "b": 2, "b_seed": 1, "dtype": "float32", "k": 4, "m": 3, "n": 5, "threads": 64} |
| `tachyon_broadcast_tensors` | meta | host/meta |  | aten::broadcast_tensors primary overload; returns expanded views (strides (1,0)/(0,1)). |
| `tachyon_bucketize` | reduction | TileLang kernel |  | Canonical Tensor overload: right=False, out_int32=False (int64 output); boundaries are a sorted 7-element float tensor, input is (3,4,5). |
| `tachyon_cat` | indexing | TileLang kernel |  | test: shapes [[2,3],[2,1],[2,2]], dim=1 |
| `tachyon_cauchy` | random | TileLang kernel |  | inverse-CDF tan(pi*(u-0.5)); property check median/IQR/quantile masses |
| `tachyon_cauchy_` | random | TileLang kernel | yes | inverse-CDF tan(pi*(u-0.5)); property check median/IQR/quantile masses |
| `tachyon_ceil` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_ceil_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_celu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_celu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_channel_shuffle` | spatial | TileLang kernel |  | config: {"groups": 3, "input_shape": [2, 6, 3, 4]} |
| `tachyon_cholesky` | linalg | TileLang kernel |  | config: {"n": 4, "seed": 0, "shift": 4.0, "upper": false} |
| `tachyon_cholesky_inverse` | linalg | TileLang kernel |  | config: {"n": 4, "seed": 0, "shift": 4.0, "upper": true} |
| `tachyon_cholesky_solve` | linalg | TileLang kernel |  | config: {"b_seed": 5, "k": 3, "n": 4, "seed": 0, "shift": 4.0, "upper": true} |
| `tachyon_clamp` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clamp_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clamp_max` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clamp_max_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clamp_min` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clamp_min_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clip` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clip_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_clone` | meta | TileLang kernel |  | Primary clone overload; out-of-place contiguous copy through a TileLang copy kernel. |
| `tachyon_col2im` | spatial | TileLang kernel |  | col2im adjoint of im2col (scatter-add over sliding windows) |
| `tachyon_complex` | special | TileLang kernel |  | real, imag in [-2, 2] float32 -> complex64. |
| `tachyon_conj` | special | TileLang kernel |  | complex64 conjugate (physical output values). |
| `tachyon_conj_physical` | special | TileLang kernel |  | complex64 physical conjugate. |
| `tachyon_conj_physical_` | special | TileLang kernel | yes | in-place complex64 physical conjugate. |
| `tachyon_constant_pad_nd` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4], "pad": [1, 2, 1, 2], "value": 0.5} |
| `tachyon_conv2d` | spatial | TileLang kernel |  | 2D convolution (dense, stride/padding/dilation/groups supported; bias required) |
| `tachyon_convolution` | spatial | TileLang kernel |  | 2D convolution (dense, stride/padding/dilation/groups supported; bias required) |
| `tachyon_convolution_backward` | spatial | TileLang kernel |  | Dense 2D convolution backward -> (grad_input, grad_weight, grad_bias), output_mask all true |
| `tachyon_copy` | meta | TileLang kernel |  | Primary overload copy(self, src); src (3,) is broadcast to self (2,3) by a TileLang copy kernel. |
| `tachyon_copy_` | meta | TileLang kernel | yes | Primary overload copy_.default(self, src); in-place broadcast copy kernel. |
| `tachyon_copysign` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_copysign_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_cos` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_cos_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_cosh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_cosh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_count_nonzero` | reduction | TileLang kernel |  | Canonical dim_IntList overload (dim=[1]); input contains ~38% exact zeros. |
| `tachyon_cudnn_batch_norm` | nn | TileLang kernel |  | training=True; save_var holds invstd (as returned by cuDNN here); reserveSpace is empty uint8 metadata shape (0,) |
| `tachyon_cudnn_batch_norm_backward` | nn | TileLang kernel |  | save_var=invstd, reserveSpace empty uint8 metadata; output_mask all true |
| `tachyon_cummax` | reduction | TileLang kernel |  | dim=1 on (3,4,5); returns (values, indices), first occurrence on ties. |
| `tachyon_cummin` | reduction | TileLang kernel |  | dim=1 on (3,4,5); returns (values, indices), first occurrence on ties. |
| `tachyon_cumprod` | reduction | TileLang kernel |  | Canonical cumsum/cumprod along dim=1 of (3,4,5). |
| `tachyon_cumprod_` | reduction | TileLang kernel | yes | In-place variant along dim=1; kernel writes back into the input slot. |
| `tachyon_cumsum` | reduction | TileLang kernel |  | Canonical cumsum/cumprod along dim=1 of (3,4,5). |
| `tachyon_cumsum_` | reduction | TileLang kernel | yes | In-place variant along dim=1; kernel writes back into the input slot. |
| `tachyon_deg2rad` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_deg2rad_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_dense_dim` | meta | host/meta |  | config: {"in_shape": [2, 3]} |
| `tachyon_detach` | meta | host/meta |  | config: {"base_shape": [3, 4]} |
| `tachyon_diag` | indexing | TileLang kernel |  | test: shape [3,4], diagonal=1 (2-D extraction); 1-D embedding also implemented |
| `tachyon_diag_embed` | indexing | TileLang kernel |  | test: shape [2,3], offset=1, dim1=-2, dim2=-1 |
| `tachyon_diagonal` | indexing | host/meta |  | host view; test case: shape [2,3,4], offset=-1, dim1=1, dim2=2 |
| `tachyon_diagonal_backward` | indexing | TileLang kernel |  | test: input_sizes [2,3,4], offset=-1, dim1=1, dim2=2, grad shape [2,2] |
| `tachyon_diagonal_copy` | indexing | TileLang kernel |  | test: shape [2,3,4], offset=-1, dim1=1, dim2=2 -> out [2,2] |
| `tachyon_diagonal_scatter` | indexing | TileLang kernel |  | test: shape [3,4], src [3], offset=1, dim1=0, dim2=1 |
| `tachyon_digamma` | special | TileLang kernel |  | digamma x ~ U[0.1, 6]; shift-to-8 + asymptotic series. |
| `tachyon_digamma_` | special | TileLang kernel | yes | in-place digamma x ~ U[0.1, 6]. |
| `tachyon_dim` | meta | host/meta |  | config: {"in_shape": [2, 3, 4]} |
| `tachyon_dist` | reduction | TileLang kernel |  | Default p=2 full-tensor distance on two (3,4,5) tensors; returns a 0-d tensor. |
| `tachyon_div` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_div_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_divide` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_divide_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_dot` | matmul | TileLang kernel |  | config: {"a_seed": 0, "b_seed": 1, "dtype": "float32", "n": 7} |
| `tachyon_dropout` | random | TileLang kernel |  | training=True p=0.4 stochastic property check; train=False/p=0/p=1 branches handled in kernel |
| `tachyon_elu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_elu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_elu_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_embedding` | nn | TileLang kernel |  | padding_idx=-1, sparse=False, scale_grad_by_freq=False; ATen embedding forward ignores padding_idx (gather only) |
| `tachyon_embedding_dense_backward` | nn | TileLang kernel |  | padding_idx=-1, scale_grad_by_freq=False; accumulation kernel handles duplicates and optional padding/scale |
| `tachyon_empty` | meta | TileLang kernel |  | Primary overload empty.memory_format(size); uninitialised allocation compared on shape/dtype/stride only (TileLang zero-fill kernel on fresh storage). |
| `tachyon_empty_like` | meta | TileLang kernel |  | Transposed (4,3) input with stride (1,4): empty_like preserves the non-contiguous strides; compared on shape/dtype/stride only. |
| `tachyon_empty_permuted` | meta | TileLang kernel |  | physical_layout [2,0,1] on size (2,3,4) gives stride (3,1,6); allocated by a flat TileLang zero-fill kernel and viewed with as_strided; compared on shape/dtype/stride only. |
| `tachyon_empty_strided` | meta | TileLang kernel |  | Column-major strided (3,4) layout with stride (1,3); compared on shape/dtype/stride only. |
| `tachyon_eq` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_eq_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_erf` | special | TileLang kernel |  | erf x ~ U[-4, 4] via T.erf. |
| `tachyon_erf_` | special | TileLang kernel | yes | in-place erf x ~ U[-4, 4] via T.erf. |
| `tachyon_erfc` | special | TileLang kernel |  | erfc x ~ U[-5, 5] via Numerical Recipes approximation. |
| `tachyon_erfc_` | special | TileLang kernel | yes | in-place erfc x ~ U[-5, 5]. |
| `tachyon_erfinv` | special | TileLang kernel |  | erfinv x ~ U[-0.95, 0.95]; Winitzki guess + 5 Newton steps. |
| `tachyon_erfinv_` | special | TileLang kernel | yes | in-place erfinv x ~ U[-0.95, 0.95]. |
| `tachyon_exp` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_exp2` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_exp2_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_exp_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_expand` | meta | host/meta |  | aten::expand primary overload; test expands (3,1) to (3,4) (stride (1,0)). |
| `tachyon_expand_copy` | meta | TileLang kernel |  | (3,1) expanded to (3,4) and materialised contiguously by a TileLang gather kernel. |
| `tachyon_expm1` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_expm1_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_exponential` | random | TileLang kernel |  | inverse CDF -log(u)/lambda; property check mean/std/P(x<1/lambda) |
| `tachyon_exponential_` | random | TileLang kernel | yes | inverse CDF -log(u)/lambda; property check mean/std/P(x<1/lambda) |
| `tachyon_eye` | meta | TileLang kernel |  | Primary overload eye(n=4); identity built by an index-comparison TileLang kernel. |
| `tachyon_fft_fft` | fft | TileLang kernel |  | 1-D complex FFT along dim=-1 on (2,8), N=8, norm=None. |
| `tachyon_fft_fft2` | fft | TileLang kernel |  | 2-D complex FFT over dims (-2,-1) on (2,4,8) with a leading batch dim, s=None, norm=None. |
| `tachyon_fft_fftn` | fft | TileLang kernel |  | 3-D complex FFT over all dims of (2,4,8), s=None, dim=None, norm=None. |
| `tachyon_fft_fftshift` | fft | TileLang kernel |  | aten::fft_fftshift primary overload on complex64 (2,5) with dims=None (shift both dims; odd length 5). |
| `tachyon_fft_hfft` | fft | TileLang kernel |  | 1-D Hermitian-to-real FFT on (2,5): default output length 2*(5-1)=8, norm=None. |
| `tachyon_fft_hfft2` | fft | TileLang kernel |  | 2-D Hermitian-to-real FFT over dims (-2,-1): (2,4,5) -> (2,4,8), norm=None. |
| `tachyon_fft_hfftn` | fft | TileLang kernel |  | 3-D Hermitian-to-real FFT over all dims: (2,4,5) -> (2,4,8), norm=None. |
| `tachyon_fft_ifft` | fft | TileLang kernel |  | 1-D complex IFFT along dim=-1 on (2,8), N=8, norm=None (1/N scaling). |
| `tachyon_fft_ifft2` | fft | TileLang kernel |  | 2-D complex IFFT over dims (-2,-1) on (2,4,8), norm='ortho' (1/sqrt(32)). |
| `tachyon_fft_ifftn` | fft | TileLang kernel |  | 3-D complex IFFT over all dims of (2,4,8), norm='forward' (unnormalised inverse). |
| `tachyon_fft_ifftshift` | fft | TileLang kernel |  | aten::fft_ifftshift primary overload on complex64 (3,4,5) with dims=[0,2] (roll left by N//2 on dims 0 and 2). |
| `tachyon_fft_ihfft` | fft | TileLang kernel |  | 1-D real-to-onesided-complex inverse FFT on (2,8): output (2,5), norm=None. |
| `tachyon_fft_ihfft2` | fft | TileLang kernel |  | 2-D real-to-Hermitian inverse FFT over dims (-2,-1): (2,4,8) -> (2,4,5), norm=None. |
| `tachyon_fft_ihfftn` | fft | TileLang kernel |  | 3-D real-to-Hermitian inverse FFT over all dims: (2,4,8) -> (2,4,5), norm='backward'. |
| `tachyon_fft_irfft` | fft | TileLang kernel |  | 1-D onesided-complex-to-real inverse FFT on (2,5): default output length 2*(5-1)=8, norm=None. |
| `tachyon_fft_irfft2` | fft | TileLang kernel |  | 2-D inverse real FFT over dims (-2,-1) from onesided (2,4,5) to (2,4,8), norm=None. |
| `tachyon_fft_irfftn` | fft | TileLang kernel |  | 3-D inverse real FFT over all dims from onesided (2,4,5) to (2,4,8), norm=None. |
| `tachyon_fft_rfft` | fft | TileLang kernel |  | 1-D real-to-complex FFT on (2,8): onesided output (2,5), norm=None. |
| `tachyon_fft_rfft2` | fft | TileLang kernel |  | 2-D real FFT over dims (-2,-1) on (2,4,8): onesided (2,4,5), norm=None. |
| `tachyon_fft_rfftn` | fft | TileLang kernel |  | 3-D real FFT over all dims of (2,4,8): onesided (2,4,5), norm='ortho'. |
| `tachyon_fill` | meta | TileLang kernel |  | Primary overload fill.Scalar(self, value); out-of-place fill kernel. |
| `tachyon_fill_` | meta | TileLang kernel | yes | Primary overload fill_.Scalar(self, value); in-place fill kernel. |
| `tachyon_fix` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_fix_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_flip` | indexing | TileLang kernel |  | test: shape [2,3,4], dims=[0,2] |
| `tachyon_float_power_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["pos", "uniform"], "in_dtype": "float64", "in_dtypes": ["float64", "float64"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float64", "out_dt... |
| `tachyon_floor` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_floor_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_floor_divide` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_floor_divide_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_fmax` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_fmin` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_fmod` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_fmod_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_frac` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_frac_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_fractional_max_pool2d` | spatial | TileLang kernel |  | random_samples ordering follows ATen: [...,0] -> width, [...,1] -> height |
| `tachyon_frexp` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32", "int32"], "out... |
| `tachyon_full` | meta | TileLang kernel |  | Primary overload full.names(size, fill_value, names=None). |
| `tachyon_full_like` | meta | TileLang kernel |  | config: {"in_shape": [3, 4], "out_dtype": "float32", "out_shape": [3, 4], "value": -1.25} |
| `tachyon_gather` | indexing | TileLang kernel |  | test: shape [3,4], dim=1, index shape [3,2] values [[0,1],[2,3],[1,0]] |
| `tachyon_gcd` | elementwise | TileLang kernel |  | gcd via Euclidean-loop TileLang kernel |
| `tachyon_gcd_` | elementwise | TileLang kernel | yes | gcd via Euclidean-loop TileLang kernel |
| `tachyon_ge` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_ge_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_gelu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_gelu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_gelu_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_geometric` | random | TileLang kernel |  | support {1,2,...}; inverse CDF ceil(log(u)/log(1-p)); int64 self dtype |
| `tachyon_geometric_` | random | TileLang kernel | yes | support {1,2,...}; inverse CDF ceil(log(u)/log(1-p)); int64 self dtype |
| `tachyon_glu` | nn | TileLang kernel |  | dim=-1 (canonical default), input (2,4,6) -> output (2,4,3); out = a * sigmoid(b) |
| `tachyon_glu_backward` | nn | TileLang kernel |  | dim=1 exercises inner>1 (input (2,4,6), grad_output (2,2,6)); grad_a=g*sigmoid(b), grad_b=g*a*sig*(1-sig) |
| `tachyon_greater` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_greater_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_greater_equal` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_greater_equal_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_grid_sampler_2d` | spatial | TileLang kernel |  | bilinear/nearest interpolation, zeros/border/reflection padding, align_corners |
| `tachyon_grid_sampler_2d_backward` | spatial | TileLang kernel |  | bilinear backward -> (grad_input, grad_grid) with output_mask=[True, True] |
| `tachyon_grid_sampler_3d` | spatial | TileLang kernel |  | trilinear/nearest 3D grid sampling, zeros/border/reflection padding |
| `tachyon_grid_sampler_3d_backward` | spatial | TileLang kernel |  | trilinear backward -> (grad_input, grad_grid) with output_mask=[True, True] |
| `tachyon_gru` | rnn | TileLang kernel |  | aten::tachyon_gru.input primary overload: 1 layer, unidirectional, batch_first=False, has_biases=True, dropout=0, train=False, T=3 B=2 I=4 H=5; T TileLang timestep kernels |
| `tachyon_gt` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_gt_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_hardshrink` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardsigmoid` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardsigmoid_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardsigmoid_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_hardswish` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardswish_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardswish_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_hardtanh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardtanh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_hardtanh_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_heaviside` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "uniform"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out... |
| `tachyon_heaviside_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "uniform"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out... |
| `tachyon_hinge_embedding_loss` | nn | TileLang kernel |  | target in {-1,+1}, margin=1.0, reduction=1 (mean); non-+/-1 labels follow observed ATen max(margin,x) |
| `tachyon_histc` | reduction | TileLang kernel |  | bins=8, min=-2, max=2 on 20 uniform samples in [-2,2); values equal to max fall in the last bin; values outside [min,max] are ignored. |
| `tachyon_huber_loss` | nn | TileLang kernel |  | delta=1.0, reduction=1 (mean) |
| `tachyon_huber_loss_backward` | nn | TileLang kernel |  | delta=1.0; grad_output scalar for reduction=1 |
| `tachyon_hypot` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_hypot_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_i0` | special | TileLang kernel |  | i0 x ~ U[-4, 4]; Cephes rational fit. |
| `tachyon_i0_` | special | TileLang kernel | yes | in-place i0 x ~ U[-4, 4]. |
| `tachyon_igamma` | special | TileLang kernel |  | regularized lower incomplete gamma a~U[.5,4], x~U[.1,6]. |
| `tachyon_igamma_` | special | TileLang kernel | yes | in-place igamma; other must match self shape. |
| `tachyon_igammac` | special | TileLang kernel |  | regularized upper incomplete gamma a~U[.5,4], x~U[.1,6]. |
| `tachyon_igammac_` | special | TileLang kernel | yes | in-place igammac; other must match self shape. |
| `tachyon_im2col` | spatial | TileLang kernel |  | im2col output layout (N, C*kH*kW, OH*OW) with zero padding |
| `tachyon_imag` | special | TileLang kernel |  | complex64 -> float32 imaginary component. |
| `tachyon_index` | indexing | TileLang kernel |  | test: shape [3,4,5], indices [idx0(None on dim1)idx2] -> out (2,4); non-adjacent advanced indexing |
| `tachyon_index_add` | indexing | TileLang kernel |  | test: shape [3,3], dim=0, index=[0,2], alpha=0.5 |
| `tachyon_index_add_` | indexing | TileLang kernel | yes | in-place; test: shape [3,3], dim=1, index=[0,2,2] (repeated index accumulates), alpha=1.5 |
| `tachyon_index_copy` | indexing | TileLang kernel |  | test: shape [3,3], dim=0, index=[0,2], unique indices |
| `tachyon_index_copy_` | indexing | TileLang kernel | yes | in-place; test: shape [3,3], dim=1, index=[1,0], unique indices |
| `tachyon_index_fill` | indexing | TileLang kernel |  | primary overload index_fill.int_Tensor (0-dim tensor value -5.0); test: shape [3,4], dim=1, index=[0,2] |
| `tachyon_index_fill_` | indexing | TileLang kernel | yes | in-place; primary overload index_fill_.int_Tensor; test: shape [3,4], dim=0, index=[0,2], value=7.5 |
| `tachyon_index_put` | indexing | TileLang kernel |  | test: shape [4,3], indices [idx0,idx1] (unique pairs), values [3], accumulate=False |
| `tachyon_index_put_` | indexing | TileLang kernel | yes | in-place; test: shape [4,3], indices [idx0,idx1] (unique pairs), values [3], accumulate=False |
| `tachyon_index_reduce` | indexing | TileLang kernel |  | test: shape [3,3], dim=0, index=[0,2], reduce=prod, include_self=True |
| `tachyon_index_reduce_` | indexing | TileLang kernel | yes | in-place; test: shape [3,3], dim=1, index=[0,2,2] (repeated index reduced), reduce=mean, include_self=False |
| `tachyon_index_select` | indexing | TileLang kernel |  | test: shape [3,3], dim=1, index=[2,0,2] (duplicate index is deterministic) |
| `tachyon_is_coalesced` | meta | host/meta |  | Coalesced sparse COO tensor (2x2) returns True; clone preserves coalesced state. |
| `tachyon_is_complex` | meta | host/meta |  | config: {"in_shape": [2, 3]} |
| `tachyon_is_contiguous` | meta | host/meta |  | Non-contiguous transposed (4,3) view with stride (1,4) returns False; clone preserves strides. |
| `tachyon_is_non_overlapping_and_dense` | meta | host/meta |  | Transposed (4,3) view is non-overlapping and dense (True); predicate computed from shape/stride. |
| `tachyon_is_pinned` | meta | host/meta |  | CPU tensor; clone_inputs() does not preserve pinned state, so the unpinned path is verified. |
| `tachyon_is_same_size` | meta | host/meta |  | Same logical size (3,4) with different strides returns True. |
| `tachyon_is_strides_like_format` | meta | host/meta |  | channels_last (2,3,4,5) tensor returns True; clone preserves channels_last strides. |
| `tachyon_isfinite` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_isin` | reduction | TileLang kernel |  | Canonical Tensor_Tensor overload, assume_unique=False, invert=False; integer-valued elements in [0,7] overlap test_elements [1,3,5,7,9]. |
| `tachyon_isinf` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_isnan` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_isneginf` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_isposinf` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_istft` | fft | TileLang kernel |  | Primary aten::istft overload with defaults (center=True, rectangular window, onesided=None -> True for complex input, length=None, return_complex=False): complex onesided spectr... |
| `tachyon_item` | meta | host/meta |  | Single-element tensor -> Python float (3.5). |
| `tachyon_kthvalue` | reduction | TileLang kernel |  | k=2, dim=1, keepdim=False on (3,4,5); distinct random values (smallest k-th). |
| `tachyon_lcm` | elementwise | TileLang kernel |  | lcm via Euclidean-loop TileLang kernel |
| `tachyon_lcm_` | elementwise | TileLang kernel | yes | lcm via Euclidean-loop TileLang kernel |
| `tachyon_ldexp` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "int"], "in_dtype": "float32", "in_dtypes": ["float32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dtype... |
| `tachyon_ldexp_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "int"], "in_dtype": "float32", "in_dtypes": ["float32", "int32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dtype... |
| `tachyon_le` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_le_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_leaky_relu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_leaky_relu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_leaky_relu_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_lerp` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_lerp_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_less` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_less_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_less_equal` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_less_equal_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_lgamma` | special | TileLang kernel |  | lgamma x ~ U[0.1, 10]; shift-to-8 + Stirling series. |
| `tachyon_lgamma_` | special | TileLang kernel | yes | in-place lgamma x ~ U[0.1, 10]. |
| `tachyon_lift` | meta | host/meta |  | aten::lift primary overload; runtime semantics is a storage-aliasing view. |
| `tachyon_lift_fresh` | meta | host/meta |  | aten::lift_fresh primary overload; fresh TensorImpl aliasing the same storage. |
| `tachyon_lift_fresh_copy` | meta | TileLang kernel |  | Fresh contiguous copy of a (3,4) tensor. |
| `tachyon_linalg_cholesky_ex` | linalg | TileLang kernel |  | config: {"check_errors": false, "n": 4, "seed": 0, "shift": 4.0, "upper": false} |
| `tachyon_linalg_cross` | linalg | TileLang kernel |  | config: {"a_seed": 0, "b_seed": 1, "dim": 1, "shape": [2, 3, 5], "threads": 64} |
| `tachyon_linalg_eig` | linalg | TileLang kernel |  | config: {"a_seed": 0, "iters": 100, "n": 3} |
| `tachyon_linalg_eigvals` | linalg | TileLang kernel |  | config: {"a_seed": 0, "iters": 100, "n": 3} |
| `tachyon_linalg_householder_product` | linalg | TileLang kernel |  | config: {"h_seed": 0, "k": 3, "left": true, "m": 4, "n": 3, "tau_seed": 7, "transpose": false} |
| `tachyon_linalg_inv_ex` | linalg | TileLang kernel |  | config: {"check_errors": false, "n": 4, "seed": 4, "shift": 3.0} |
| `tachyon_linalg_ldl_factor_ex` | linalg | TileLang kernel |  | config: {"check_errors": false, "diag_base": 10.0, "hermitian": false, "n": 4, "seed": 1} |
| `tachyon_linalg_ldl_solve` | linalg | TileLang kernel |  | config: {"b_seed": 11, "diag_base": 10.0, "hermitian": false, "k": 3, "n": 4, "seed": 1} |
| `tachyon_linalg_lu` | linalg | TileLang kernel |  | config: {"a_seed": 3, "m": 4, "n": 3, "pivot": true} |
| `tachyon_linalg_lu_factor_ex` | linalg | TileLang kernel |  | config: {"a_seed": 0, "check_errors": false, "m": 4, "n": 4, "pivot": true} |
| `tachyon_linalg_lu_solve` | linalg | TileLang kernel |  | config: {"a_seed": 0, "adjoint": false, "b_cols": 3, "b_seed": 11, "left": true, "n": 4} |
| `tachyon_linalg_matrix_exp` | linalg | TileLang kernel |  | config: {"a_seed": 0, "n": 3, "scale": 0.6, "terms": 20} |
| `tachyon_linalg_qr` | linalg | TileLang kernel |  | config: {"a_seed": 0, "m": 4, "mode": "reduced", "n": 3} |
| `tachyon_linalg_solve_triangular` | linalg | TileLang kernel |  | config: {"a_seed": 2, "b_seed": 3, "kb": 3, "left": true, "n": 4, "unitriangular": false, "upper": true} |
| `tachyon_linalg_vector_norm` | reduction | TileLang kernel |  | Default canonical case: ord=2, dim=None (full vector norm), keepdim=False. |
| `tachyon_linear` | matmul | TileLang kernel |  | config: {"b_seed": 2, "has_bias": true, "k": 4, "m": 3, "n": 5, "threads": 64, "w_seed": 1, "x_seed": 0} |
| `tachyon_linear_backward` | matmul | TileLang kernel |  | config: {"g_seed": 1, "k": 4, "m": 3, "n": 5, "output_mask": [true, true, true], "threads": 64, "w_seed": 2, "x_seed": 0} |
| `tachyon_linspace` | meta | TileLang kernel |  | Primary overload listed in docs/schemas is Tensor_Tensor (start/end as 0-dim tensors); scalar values are read from device slots by the TileLang kernel. |
| `tachyon_log` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log10` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log10_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log1p` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log1p_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log2` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log2_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_log_normal` | random | TileLang kernel |  | log(X) ~ N(mean, std) using normal RNG; property check on log(x) |
| `tachyon_log_normal_` | random | TileLang kernel | yes | log(X) ~ N(mean, std) using normal RNG; property check on log(x) |
| `tachyon_log_sigmoid_backward` | nn | TileLang kernel |  | grad_output * sigmoid(-self); empty buffer input matches CUDA ATen (backward derives from self) |
| `tachyon_log_sigmoid_forward` | nn | TileLang kernel |  | CUDA ATen returns an empty buffer shape (0,); output = min(x,0)-log(1+exp(-/x/)) |
| `tachyon_logaddexp` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["bounded", "bounded"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "ou... |
| `tachyon_logaddexp2` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["bounded", "bounded"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "ou... |
| `tachyon_logcumsumexp` | reduction | TileLang kernel |  | dim=1 on (3,4,5); per-prefix stable max + sum-exp. |
| `tachyon_logical_and` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logical_and_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logical_not` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bool"], "in_dtype": "bool", "in_dtypes": ["bool"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024], "param... |
| `tachyon_logical_not_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bool"], "in_dtype": "bool", "in_dtypes": ["bool"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024], "param... |
| `tachyon_logical_or` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logical_or_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logical_xor` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logical_xor_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["bool", "bool"], "in_dtype": "bool", "in_dtypes": ["bool", "bool"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dtypes": ["bool"... |
| `tachyon_logit` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["uniform"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_logit_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["uniform"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_logit_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "uniform"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out... |
| `tachyon_logspace` | meta | TileLang kernel |  | Primary overload listed in docs/schemas is Tensor_Tensor (start/end as 0-dim tensors); scalar values are read from device slots by the TileLang kernel. |
| `tachyon_logsumexp` | reduction | TileLang kernel |  | dim=[1] keepdim=False; numerically stable two-pass max + sum-exp. |
| `tachyon_lstm` | rnn | TileLang kernel |  | aten::tachyon_lstm.input primary overload: 1 layer, unidirectional, batch_first=False, has_biases=True, dropout=0, train=False, T=3 B=2 I=4 H=5; T TileLang timestep kernels |
| `tachyon_lt` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_lt_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_lu_unpack` | linalg | TileLang kernel |  | config: {"a_seed": 0, "m": 4, "n": 4, "unpack_data": true, "unpack_pivots": true} |
| `tachyon_margin_ranking_loss` | nn | TileLang kernel |  | margin=0.5, reduction=1 (mean) |
| `tachyon_masked_fill` | indexing | TileLang kernel |  | primary overload masked_fill.Scalar; test: shape [2,3], mask [2,1] broadcast, value=-1.0 |
| `tachyon_masked_fill_` | indexing | TileLang kernel | yes | in-place; primary overload masked_fill_.Scalar; test: shape [2,3], mask [2,1] broadcast, value=4.5 |
| `tachyon_masked_scatter` | indexing | TileLang kernel |  | test: shape [2,3], mask [2,1] broadcast, source [4] (extra source ignored) |
| `tachyon_masked_scatter_` | indexing | TileLang kernel | yes | in-place; test: shape [2,3], mask [2,1] broadcast, source [3] |
| `tachyon_masked_scatter_backward` | indexing | TileLang kernel |  | test: grad_output [2,3], mask [2,1] broadcast (3 true), sizes [5] -> zeros padded |
| `tachyon_masked_select` | indexing | TileLang kernel |  | test: shape [2,3], mask [2,1] broadcast -> dynamic output length 3 |
| `tachyon_matmul` | matmul | TileLang kernel |  | config: {"a_seed": 0, "a_shape": [2, 3, 4], "b_seed": 1, "b_shape": [1, 4, 5], "dtype": "float32", "threads": 64} |
| `tachyon_max` | reduction | TileLang kernel |  | Canonical max.dim variant: dim=1 keepdim=False returning (values, indices). |
| `tachyon_max_pool2d_with_indices` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "dilation": [1, 1], "input_shape": [1, 2, 5, 6], "kernel": [2, 2], "out_shape": [1, 2, 3, 3], "padding": [0, 0], "stride": [2, 2]} |
| `tachyon_max_pool2d_with_indices_backward` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "dilation": [1, 1], "input_shape": [1, 2, 5, 6], "kernel": [2, 2], "out_shape": [1, 2, 3, 3], "padding": [0, 0], "stride": [2, 2]} |
| `tachyon_max_pool3d_with_indices` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "dilation": [1, 1, 1], "input_shape": [1, 2, 4, 5, 5], "kernel": [2, 2, 2], "out_shape": [1, 2, 2, 3, 3], "padding": [0, 1, 1], "stride": [2, 2, 2]} |
| `tachyon_max_pool3d_with_indices_backward` | spatial | TileLang kernel |  | config: {"ceil_mode": true, "dilation": [1, 1, 1], "input_shape": [1, 2, 4, 5, 5], "kernel": [2, 2, 2], "out_shape": [1, 2, 2, 3, 3], "padding": [0, 1, 1], "stride": [2, 2, 2]} |
| `tachyon_max_unpool2d` | spatial | TileLang kernel |  | config: {"out_shape": [1, 2, 5, 6], "output_size": [5, 6], "self_shape": [1, 2, 2, 3]} |
| `tachyon_max_unpool3d` | spatial | TileLang kernel |  | config: {"out_shape": [1, 2, 4, 4, 4], "output_size": [4, 4, 4], "padding": [0, 0, 0], "self_shape": [1, 2, 2, 2, 2], "stride": [2, 2, 2]} |
| `tachyon_maximum` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_mean` | reduction | TileLang kernel |  | Default full-reduction overload (dim=None) returning a 0-d tensor. |
| `tachyon_median` | reduction | TileLang kernel |  | Default full reduction returning the lower median; distinct random values. |
| `tachyon_meshgrid` | meta | host/meta |  | aten::meshgrid primary overload (default indexing='ij'); outputs are expanded views. |
| `tachyon_min` | reduction | TileLang kernel |  | Canonical min.dim variant: dim=1 keepdim=False returning (values, indices). |
| `tachyon_minimum` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_miopen_batch_norm` | nn | TileLang kernel |  | MIOpen not compiled in CUDA ATen; reference is mathematically equivalent native_batch_norm; training=True |
| `tachyon_miopen_batch_norm_backward` | nn | TileLang kernel |  | MIOpen not compiled in CUDA ATen; reference is native_batch_norm_backward training path; output_mask all true |
| `tachyon_miopen_rnn` | rnn | TileLang kernel |  | MIOpen RNN equivalent math (aten::miopen_rnn unavailable on this build: 'ATen not compiled with MIOpen support'). Verified case: mode=2 (LSTM), weight_stride0=4 ([w_ih,w_hh,b_ih... |
| `tachyon_mish` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_mish_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_mish_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_mkldnn_rnn_layer` | rnn | TileLang kernel |  | oneDNN LSTM layer math (aten::mkldnn_rnn_layer is CPU-only on this build, so the reference runs ATen on CPU). Verified case: mode=2 (LSTM), reverse=False, batch_sizes=[], 1 laye... |
| `tachyon_mkldnn_rnn_layer_backward` | rnn | TileLang kernel |  | oneDNN LSTM layer backward (CPU ATen reference; fixture forward state/workspace prepared in make_inputs). Verified case: mode=2 (LSTM), reverse=False, batch_sizes=[], 1 layer, h... |
| `tachyon_mm` | matmul | TileLang kernel |  | config: {"a_seed": 0, "b_seed": 1, "dtype": "float32", "k": 5, "m": 4, "n": 3, "threads": 64} |
| `tachyon_mode` | reduction | TileLang kernel |  | dim=1 keepdim=False on a deterministic (3,9) pattern with a unique mode per row. PyTorch does not specify which occurrence index is returned when the mode repeats; custom compar... |
| `tachyon_mse_loss` | nn | TileLang kernel |  | reduction=1 (mean) |
| `tachyon_mse_loss_backward` | nn | TileLang kernel |  | grad_output is scalar for reduction=1; mean grad scales by 1/numel |
| `tachyon_mul` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_mul_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_multi_margin_loss` | nn | TileLang kernel |  | p=2, margin=1, weighted, reduction=1 (mean divides by N); per-sample TileLang kernel |
| `tachyon_multilabel_margin_loss_forward` | nn | TileLang kernel |  | target is (N,C) int64 class indices padded with -1; is_target returned as float32 matching CUDA ATen; reduction=1 |
| `tachyon_multinomial` | random | TileLang kernel |  | 2D batched without-replacement case with deterministic support (2 positive weights per row, num_samples=2); int64 output |
| `tachyon_multiply` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_multiply_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_mv` | matmul | TileLang kernel |  | config: {"a_seed": 0, "dtype": "float32", "k": 5, "m": 4, "threads": 64, "v_seed": 1} |
| `tachyon_mvlgamma` | special | TileLang kernel |  | mvlgamma p=2, x ~ U[1, 5]; sum_{j=0}^{p-1} lgamma(x-j/2)+const. |
| `tachyon_mvlgamma_` | special | TileLang kernel | yes | in-place mvlgamma p=2, x ~ U[1, 5]. |
| `tachyon_name` | meta | host/meta |  | aten::name has no schema or registered kernel in PyTorch 2.11 (torch.ops.aten.name resolves to the namespace string); the Python surface Tensor.name returns None for both stride... |
| `tachyon_nan_to_num` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_nan_to_num_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_nanmedian` | reduction | TileLang kernel |  | Default full reduction ignoring NaN (2 NaNs injected); lower median of valid values. |
| `tachyon_nansum` | reduction | TileLang kernel |  | Full reduction (dim=None, keepdim=False) with NaNs in the input; NaNs are skipped. |
| `tachyon_narrow` | indexing | host/meta |  | host view; test case: shape [3,4], dim=1, start=1, length=2 |
| `tachyon_narrow_copy` | indexing | TileLang kernel |  | test: shape [3,4], dim=1, start=1, length=2 |
| `tachyon_native_batch_norm` | nn | TileLang kernel |  | training=True, momentum=0.1, eps=1e-5; returns (out, save_mean, save_invstd); running stats not updated in-place |
| `tachyon_native_batch_norm_backward` | nn | TileLang kernel |  | train=True with save_mean/save_invstd prepared from the input; output_mask all true |
| `tachyon_native_dropout` | random | TileLang kernel |  | returns (output float32, mask bool); training=True p=0.4 property compare; deterministic branches in kernel |
| `tachyon_native_dropout_backward` | random | TileLang kernel |  | deterministic: out = grad_output * mask * scale (bool mask); exact numeric compare vs ATen |
| `tachyon_native_group_norm` | nn | TileLang kernel |  | N=2,C=4,HxW=15,group=2, eps=1e-5; returns (out, mean, rstd) with mean/rstd shape (2,2) |
| `tachyon_native_group_norm_backward` | nn | TileLang kernel |  | N=2,C=4,HxW=15,group=2, weight given, output_mask all true; mean/rstd prepared in make_inputs |
| `tachyon_native_layer_norm` | nn | TileLang kernel |  | normalized_shape=[8], weight and bias given, eps=1e-5; returns (out, mean, rstd) with mean/rstd shape (2,4,1) |
| `tachyon_native_layer_norm_backward` | nn | TileLang kernel |  | normalized_shape=[8], weight/bias given, output_mask all true; mean/rstd prepared in make_inputs |
| `tachyon_ne` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_ne_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_neg` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_neg_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_negative` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_negative_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_new_empty` | meta | TileLang kernel |  | Inherits dtype/device from self; contiguous (4,2) output. |
| `tachyon_new_empty_strided` | meta | TileLang kernel |  | Inherits dtype/device from self; strided (3,2) layout with stride (1,3). |
| `tachyon_new_full` | meta | TileLang kernel |  | config: {"in_shape": [2, 3], "out_dtype": "float32", "out_shape": [2, 5], "value": 1.5} |
| `tachyon_new_ones` | meta | TileLang kernel |  | config: {"in_shape": [2, 3], "out_dtype": "float32", "out_shape": [2, 5], "value": 1.0} |
| `tachyon_new_zeros` | meta | TileLang kernel |  | config: {"in_shape": [2, 3], "out_dtype": "float32", "out_shape": [2, 5], "value": 0.0} |
| `tachyon_nextafter` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_nextafter_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_nll_loss` | nn | TileLang kernel |  | log-prob input (N,C), weighted, reduction=1 (mean by total_weight), target[0]=ignore_index |
| `tachyon_nll_loss2d_backward` | nn | TileLang kernel |  | log-prob input (N,C,H,W), target (N,H,W) with one ignore_index; weighted, reduction=1, scalar grad_output |
| `tachyon_nll_loss2d_forward` | nn | TileLang kernel |  | log-prob input (N,C,H,W), target (N,H,W) with one ignore_index; weighted, reduction=1; returns (output, total_weight). Note: with reduction=none ATen CUDA leaves total_weight un... |
| `tachyon_nll_loss_backward` | nn | TileLang kernel |  | log-prob input (N,C), weighted, reduction=1, scalar grad_output; total_weight prepared in make_inputs from forward contract |
| `tachyon_nll_loss_forward` | nn | TileLang kernel |  | log-prob input (N,C), weighted, reduction=1; returns (output, total_weight); reduction=none total_weight is 0.0 |
| `tachyon_nonzero` | indexing | TileLang kernel |  | test: shape [2,3] values [[0,2,0],[3,0,4]] -> out (3,2) int64 |
| `tachyon_nonzero_numpy` | indexing | TileLang kernel |  | test: shape [2,3] values [[0,2,0],[3,0,4]] -> list of 2 1-D int64 tensors |
| `tachyon_nonzero_static` | indexing | TileLang kernel |  | test: shape [2,3] 3 nonzeros, size=4, fill_value=-1 -> (4,2) int64 |
| `tachyon_norm` | reduction | TileLang kernel |  | Canonical norm.Scalar overload (p=2) full reduction over all dims. |
| `tachyon_normal` | random | TileLang kernel |  | aten::normal.Tensor_float (primary overload); per-row mean verification |
| `tachyon_normal_` | random | TileLang kernel | yes | aten::normal_ default overload; self modified in place; property compare |
| `tachyon_not_equal` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "bool", "out_dty... |
| `tachyon_not_equal_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_numel` | meta | host/meta |  | config: {"in_shape": [3, 4]} |
| `tachyon_ones` | meta | TileLang kernel |  | Primary overload ones.names(size, names=None); fill-1 TileLang kernel. |
| `tachyon_ones_like` | meta | TileLang kernel |  | config: {"in_shape": [3, 4], "out_dtype": "float32", "out_shape": [3, 4], "value": 1.0} |
| `tachyon_ormqr` | linalg | TileLang kernel |  | config: {"h_seed": 0, "k": 3, "left": true, "m": 4, "n": 3, "other_cols": 2, "other_seed": 8, "tau_seed": 7, "transpose": false} |
| `tachyon_pad_sequence` | spatial | TileLang kernel |  | supports batch_first / padding_side; post-padding behaviour follows ATen |
| `tachyon_pairwise_distance` | reduction | TileLang kernel |  | Default p=2, eps=1e-6, keepdim=False; matches ATen norm(x1 - x2 + eps, p, dim=-1). |
| `tachyon_pdist` | reduction | TileLang kernel |  | p=2 on a (5,6) matrix: 10 pairwise row distances in ATen upper-triangle order. |
| `tachyon_permute` | meta | host/meta |  | config: {"dims": [2, 0, 1], "in_shape": [2, 3, 4]} |
| `tachyon_permute_copy` | meta | TileLang kernel |  | permute_copy dims [2,0,1]: output (4,2,3) contiguous. |
| `tachyon_pin_memory` | meta | host/meta |  | Host pinned-memory copy of a CPU tensor; verified pinned when CUDA is available. |
| `tachyon_pixel_shuffle` | spatial | TileLang kernel |  | config: {"input_shape": [1, 8, 3, 4], "upscale_factor": 2} |
| `tachyon_pixel_unshuffle` | spatial | TileLang kernel |  | config: {"downscale_factor": 2, "input_shape": [1, 2, 6, 8]} |
| `tachyon_poisson` | random | TileLang kernel |  | Knuth algorithm with fixed 96-iteration cap (safe for lambda <= ~20); rates in self; float32 output |
| `tachyon_polar` | special | TileLang kernel |  | abs in [0.1, 2], angle in [-pi, pi] -> complex64. |
| `tachyon_polygamma` | special | TileLang kernel |  | polygamma n=1 (trigamma), x ~ U[0.5, 5]; shift + asymptotic. |
| `tachyon_positive` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_pow` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["pos", "uniform"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dt... |
| `tachyon_pow_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[1024], [1024]], "out_dtype": "float32", "out_dtypes... |
| `tachyon_prelu` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1]], "out_dtype": "float32", "out_dtypes... |
| `tachyon_prod` | reduction | TileLang kernel |  | Default full-reduction overload; inputs in [0.5, 1.5) keep the product modest. |
| `tachyon_quantized_gru` | rnn | TileLang kernel |  | Legacy quantized RNN equivalent math (aten::quantized_gru/quantized_lstm.input_legacy raise 'List[Tensor] for parameters is no longer supported' in torch 2.11; the .input overlo... |
| `tachyon_quantized_lstm` | rnn | TileLang kernel |  | Legacy quantized RNN equivalent math (aten::quantized_gru/quantized_lstm.input_legacy raise 'List[Tensor] for parameters is no longer supported' in torch 2.11; the .input overlo... |
| `tachyon_rad2deg` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_rad2deg_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_rand` | random | TileLang kernel |  | aten::rand primary overload; float32 uniform [0,1) |
| `tachyon_rand_like` | random | TileLang kernel |  | aten::rand_like primary overload; uniform [0,1) matching self shape/dtype |
| `tachyon_randint` | random | TileLang kernel |  | aten::randint primary overload (high, size); int64 output, high=8 |
| `tachyon_randint_like` | random | TileLang kernel |  | aten::randint_like primary overload; self float32 so integer-valued float32 output in [0,high) |
| `tachyon_randn` | random | TileLang kernel |  | aten::randn primary overload; float32 standard normal |
| `tachyon_randn_like` | random | TileLang kernel |  | aten::randn_like primary overload; standard normal matching self shape/dtype |
| `tachyon_randperm` | random | TileLang kernel |  | aten::randperm primary overload; single-thread Fisher-Yates on n=32, int64 |
| `tachyon_real` | special | TileLang kernel |  | complex64 -> float32 real component. |
| `tachyon_reciprocal` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_reciprocal_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_reflection_pad1d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 6], "padding": [2, 3]} |
| `tachyon_reflection_pad1d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 6], "padding": [2, 3]} |
| `tachyon_reflection_pad2d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4], "padding": [1, 2, 1, 2]} |
| `tachyon_reflection_pad2d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4], "padding": [1, 2, 1, 2]} |
| `tachyon_reflection_pad3d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 3, 3], "padding": [1, 2, 1, 2, 1, 2]} |
| `tachyon_reflection_pad3d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 3, 3], "padding": [1, 2, 1, 2, 1, 2]} |
| `tachyon_relu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_relu6` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_relu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_remainder` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_remainder_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_renorm` | reduction | TileLang kernel |  | renorm(p=2, dim=1, maxnorm=1.0): ATen normalises each sub-tensor fixed at coordinate dim (p-norm over all other dims), scaling by maxnorm/norm when norm > maxnorm; one thread ow... |
| `tachyon_renorm_` | reduction | TileLang kernel | yes | renorm(p=2, dim=1, maxnorm=1.0): ATen normalises each sub-tensor fixed at coordinate dim (p-norm over all other dims), scaling by maxnorm/norm when norm > maxnorm; one thread ow... |
| `tachyon_repeat` | indexing | TileLang kernel |  | test: shape [2,3], repeats=[2,1,2] (leading pad dimension exercised) |
| `tachyon_repeat_interleave` | indexing | TileLang kernel |  | primary overload repeat_interleave.Tensor (repeats-only); test repeats=[2,0,3,1] -> [0,0,2,2,2,3]; self_int/self_Tensor overloads also implemented |
| `tachyon_replication_pad1d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 6], "padding": [2, 3]} |
| `tachyon_replication_pad1d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 6], "padding": [2, 3]} |
| `tachyon_replication_pad2d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4], "padding": [1, 2, 1, 2]} |
| `tachyon_replication_pad2d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4], "padding": [1, 2, 1, 2]} |
| `tachyon_replication_pad3d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 3, 3], "padding": [1, 2, 1, 2, 1, 2]} |
| `tachyon_replication_pad3d_backward` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 3, 3], "padding": [1, 2, 1, 2, 1, 2]} |
| `tachyon_reshape` | meta | host/meta |  | Viewable reshape on contiguous input (returns a storage-aliasing view). |
| `tachyon_resize` | meta | TileLang kernel |  | Storage resize (2, 4) -> (3, 4): the preserved overlap (first 8 elements) is copied by a TileLang prefix-copy kernel; shape/dtype/stride and the preserved prefix are compared (a... |
| `tachyon_resize_as` | meta | TileLang kernel |  | Storage resize (2, 4) -> (3, 4): the preserved overlap (first 8 elements) is copied by a TileLang prefix-copy kernel; shape/dtype/stride and the preserved prefix are compared (a... |
| `tachyon_resize_as_` | meta | TileLang kernel | yes | Storage resize (3, 4) -> (2, 3): the preserved overlap (first 6 elements) is copied by a TileLang prefix-copy kernel; shape/dtype/stride and the preserved prefix are compared (a... |
| `tachyon_rnn_relu` | rnn | TileLang kernel |  | aten::tachyon_rnn_relu.input primary overload: 1 layer, unidirectional, batch_first=False, has_biases=True, dropout=0, train=False, T=3 B=2 I=4 H=5; T TileLang timestep kernels |
| `tachyon_rnn_tanh` | rnn | TileLang kernel |  | aten::tachyon_rnn_tanh.input primary overload: 1 layer, unidirectional, batch_first=False, has_biases=True, dropout=0, train=False, T=3 B=2 I=4 H=5; T TileLang timestep kernels |
| `tachyon_roll` | indexing | TileLang kernel |  | test: shape [3,4], shifts=[1,-1], dims=[0,1] |
| `tachyon_rot90` | indexing | TileLang kernel |  | test: shape [2,3,4], k=1, dims=[1,2] |
| `tachyon_round` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_round_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_rrelu_with_noise` | random | TileLang kernel |  | training=True: noise written in place (1 for x>=0, U[lower,upper] for x<0), out=x*noise; returns output tensor only |
| `tachyon_rrelu_with_noise_` | random | TileLang kernel |  | in-place on self and noise; runner inplace=False because compare is property-based for stochastic training=True |
| `tachyon_rrelu_with_noise_backward` | random | TileLang kernel |  | deterministic training=False branch: grad*(self>0 ? 1 : (lower+upper)/2); exact compare vs ATen; training=True branch implemented |
| `tachyon_rrelu_with_noise_functional` | random | TileLang kernel |  | returns (output, noise_out); training=True: noise_out=1 for x>=0 else U[lower,upper], out=x*noise_out; input noise untouched |
| `tachyon_rsqrt` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_rsqrt_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_rsub` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_scalar_tensor` | meta | TileLang kernel |  | 0-dim tensor produced by a 1-element fill kernel. |
| `tachyon_scatter` | indexing | TileLang kernel |  | primary overload scatter.value; test: shape [2,3], dim=1, index [[2,0],[1,0]], value=9.0 (unique targets) |
| `tachyon_scatter_` | indexing | TileLang kernel | yes | in-place; primary overload scatter_.src; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets) |
| `tachyon_scatter_add` | indexing | TileLang kernel |  | test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets) |
| `tachyon_scatter_add_` | indexing | TileLang kernel | yes | in-place; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets) |
| `tachyon_scatter_reduce` | indexing | TileLang kernel |  | test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets), reduce=sum, include_self=False |
| `tachyon_scatter_reduce_` | indexing | TileLang kernel | yes | in-place; test: shape [2,3], dim=1, index [[2,0],[1,0]] (unique targets), reduce=amax, include_self=True |
| `tachyon_searchsorted` | reduction | TileLang kernel |  | Canonical Tensor overload: 1-D sorted_sequence of length 10, queries of shape (2,3,4), right=False, out_int32=False. |
| `tachyon_segment_reduce` | reduction | TileLang kernel |  | Canonical lengths-based case: data (6,3), lengths=[2,3,1], reduce='sum', axis=0, unsafe=False; segments are contiguous along axis 0. |
| `tachyon_select` | indexing | host/meta |  | host view via select.int (select.Dimname is NYI for named tensors); test case: shape [3,4], dim=1, index=2 |
| `tachyon_select_backward` | indexing | TileLang kernel |  | test: input_sizes [3,4], dim=1, index=2, grad shape [3] |
| `tachyon_select_scatter` | indexing | TileLang kernel |  | test: shape [3,4], src [3], dim=1, index=2 |
| `tachyon_selu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_selu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_set_` | meta | host/meta | yes | Primary overload listed in docs is set_.source_Storage_storage_offset; a device Storage cannot be cloned by the runner, so the canonical set_.source_Tensor overload is tested (s... |
| `tachyon_sgn` | special | TileLang kernel |  | complex sgn x//x/; element 0 set to exactly 0. |
| `tachyon_sgn_` | special | TileLang kernel | yes | in-place complex sgn x//x/; element 0 set to exactly 0. |
| `tachyon_sigmoid` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sigmoid_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sigmoid_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "unit"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_dt... |
| `tachyon_sign` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sign_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_signbit` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["special"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "bool", "out_dtypes": ["bool"], "out_shape": [1024... |
| `tachyon_silu` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_silu_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_silu_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_sin` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sin_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sinc` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sinc_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sinh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_sinh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_size` | meta | host/meta |  | Primary overload size.int(self, dim=1) on shape (3,4) -> 4. |
| `tachyon_slice` | indexing | host/meta |  | host view; test case: shape [3,4], dim=1, start=1, end=4, step=2 |
| `tachyon_slice_backward` | indexing | TileLang kernel |  | test: input_sizes [3,4], dim=1, start=1, end=4, step=2, grad shape [3,2] |
| `tachyon_slice_scatter` | indexing | TileLang kernel |  | test: shape [3,4], src [3,2], dim=1, start=1, end=4, step=2 |
| `tachyon_smooth_l1_loss` | nn | TileLang kernel |  | beta=1.0, reduction=1 (mean) |
| `tachyon_smooth_l1_loss_backward` | nn | TileLang kernel |  | beta=1.0; grad_output scalar for reduction=1 |
| `tachyon_soft_margin_loss` | nn | TileLang kernel |  | softplus(-target*self) computed stably; reduction=1 (mean) |
| `tachyon_soft_margin_loss_backward` | nn | TileLang kernel |  | grad_output scalar for reduction=1; derivative -t*sigmoid(-t*x) |
| `tachyon_softplus` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_softplus_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_softshrink` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_sort` | reduction | TileLang kernel |  | dim=1, descending=False on (3,4,5); distinct random values avoid tie ambiguity. |
| `tachyon_sparse_dim` | meta | host/meta |  | Strided tensor -> 0. |
| `tachyon_special_airy_ai` | special | TileLang kernel |  | Airy Ai x ~ U[-3, 2.5]; 10-term Taylor series per parity. |
| `tachyon_special_bessel_j0` | special | TileLang kernel |  | Bessel J0 x ~ U[-10, 10]; Cephes /x/<8 and asymptotic branches. |
| `tachyon_special_bessel_j1` | special | TileLang kernel |  | Bessel J1 x ~ U[-10, 10]; Cephes /x/<8 and asymptotic branches. |
| `tachyon_special_bessel_y0` | special | TileLang kernel |  | Bessel Y0 x ~ U[0.2, 10]; Cephes fits. |
| `tachyon_special_bessel_y1` | special | TileLang kernel |  | Bessel Y1 x ~ U[0.2, 10]; Cephes fits. |
| `tachyon_special_chebyshev_polynomial_t` | special | TileLang kernel |  | special_chebyshev_polynomial_t: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_chebyshev_polynomial_u` | special | TileLang kernel |  | special_chebyshev_polynomial_u: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_chebyshev_polynomial_v` | special | TileLang kernel |  | special_chebyshev_polynomial_v: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_chebyshev_polynomial_w` | special | TileLang kernel |  | special_chebyshev_polynomial_w: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_entr` | special | TileLang kernel |  | entr x ~ U[0, 4] with x[0] = 0. |
| `tachyon_special_erfcx` | special | TileLang kernel |  | exp(x^2)*erfc(x) x ~ U[-2, 5]; NR approximation. |
| `tachyon_special_hermite_polynomial_h` | special | TileLang kernel |  | special_hermite_polynomial_h: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_hermite_polynomial_he` | special | TileLang kernel |  | special_hermite_polynomial_he: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_i0e` | special | TileLang kernel |  | scaled i0e x ~ U[-4, 4]; Cephes rational fit. |
| `tachyon_special_i1` | special | TileLang kernel |  | i1 x ~ U[-4, 4]; Cephes rational fit. |
| `tachyon_special_i1e` | special | TileLang kernel |  | scaled i1e x ~ U[-4, 4]; Cephes rational fit. |
| `tachyon_special_laguerre_polynomial_l` | special | TileLang kernel |  | special_laguerre_polynomial_l: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_legendre_polynomial_p` | special | TileLang kernel |  | special_legendre_polynomial_p: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_log_ndtr` | special | TileLang kernel |  | log normal CDF x ~ U[-8, 8]; erfcx-based stable formula. |
| `tachyon_special_modified_bessel_i0` | special | TileLang kernel |  | modified Bessel I0 x ~ U[-4, 4]. |
| `tachyon_special_modified_bessel_i1` | special | TileLang kernel |  | modified Bessel I1 x ~ U[-4, 4]. |
| `tachyon_special_modified_bessel_k0` | special | TileLang kernel |  | modified Bessel K0 x ~ U[0.1, 6]. |
| `tachyon_special_modified_bessel_k1` | special | TileLang kernel |  | modified Bessel K1 x ~ U[0.1, 6]. |
| `tachyon_special_ndtr` | special | TileLang kernel |  | normal CDF x ~ U[-6, 6] via 0.5*erfc(-x/sqrt2). |
| `tachyon_special_ndtri` | special | TileLang kernel |  | inverse normal CDF p ~ U[0.02, 0.98] via sqrt2*erfinv(2p-1). |
| `tachyon_special_scaled_modified_bessel_k0` | special | TileLang kernel |  | exp(x)*K0(x) x ~ U[0.1, 6]. |
| `tachyon_special_scaled_modified_bessel_k1` | special | TileLang kernel |  | exp(x)*K1(x) x ~ U[0.1, 6]. |
| `tachyon_special_shifted_chebyshev_polynomial_t` | special | TileLang kernel |  | special_shifted_chebyshev_polynomial_t: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_shifted_chebyshev_polynomial_u` | special | TileLang kernel |  | special_shifted_chebyshev_polynomial_u: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_shifted_chebyshev_polynomial_v` | special | TileLang kernel |  | special_shifted_chebyshev_polynomial_v: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_shifted_chebyshev_polynomial_w` | special | TileLang kernel |  | special_shifted_chebyshev_polynomial_w: 3-term recurrence, integer n in 0..5 (float32 input). |
| `tachyon_special_spherical_bessel_j0` | special | TileLang kernel |  | sin(x)/x with x ~ U[0.05, 10], x[0] = 0 (limit 1). |
| `tachyon_special_xlog1py` | special | TileLang kernel |  | x*log1p(y), x in [-1.5,1.5] (x[0]=0), y in [-0.9,2]. |
| `tachyon_special_zeta` | special | TileLang kernel |  | Hurwitz zeta(s=self~U[1.5,4], q=other~U[0.5,3]). |
| `tachyon_split` | indexing | TileLang kernel |  | primary overload split.Tensor (int split_size); test: shape [3,5], dim=1, split_size=2 |
| `tachyon_split_with_sizes` | indexing | TileLang kernel |  | test: shape [3,5], dim=1, split_sizes=[1,2,2] |
| `tachyon_split_with_sizes_copy` | indexing | TileLang kernel |  | copy kernels (distinct outputs); test: shape [3,5], dim=1, split_sizes=[1,2,2] |
| `tachyon_sqrt` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_sqrt_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["pos"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": [10... |
| `tachyon_square` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_square_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_squeeze` | meta | host/meta |  | aten::squeeze primary overload (no dim argument, removes all size-1 dims). |
| `tachyon_squeeze_copy` | meta | TileLang kernel |  | Primary squeeze_copy overload (all size-1 dims removed) materialised contiguously as (2,3). |
| `tachyon_stack` | indexing | TileLang kernel |  | test: shapes [[2,3],[2,3]], dim=1 |
| `tachyon_std` | reduction | TileLang kernel |  | Default full-reduction overload with unbiased=True (correction=1). |
| `tachyon_std_mean` | reduction | TileLang kernel |  | Default full-reduction overload with unbiased=True returning (std/var, mean). |
| `tachyon_stft` | fft | TileLang kernel |  | Primary aten::stft overload (no centre padding): 1-D float32 signal (16,), n_fft=4, hop_length=2, custom window [0.25,0.75,0.75,0.25], return_complex=True; onesided throughput (... |
| `tachyon_storage_offset` | meta | host/meta |  | clone_inputs() allocates fresh storage (offset 0), so the reference input always has storage_offset 0; the operator returns the real offset of the provided tensor. |
| `tachyon_stride` | meta | host/meta |  | Primary overload stride.int(self, dim=0) on transposed (4,3) view with stride (1,4) -> 1. |
| `tachyon_sub` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_sub_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_subtract` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_subtract_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_... |
| `tachyon_sum` | reduction | TileLang kernel |  | Canonical dim_IntList overload: sum over dim=1 keepdim=False. |
| `tachyon_svd` | linalg | TileLang kernel |  | config: {"a_seed": 0, "compute_uv": true, "m": 4, "n": 3, "some": true, "sweeps": 40} |
| `tachyon_sym_constrain_range` | meta | host/meta |  | No-op constraint check returning None for size=8 within [0, 16]. |
| `tachyon_sym_constrain_range_for_size` | meta | host/meta |  | No-op constraint check returning None for size=8 within [0, 16]. |
| `tachyon_sym_numel` | meta | host/meta |  | SymInt metadata; Python surface has no Tensor.sym_numel, so numel() is used. |
| `tachyon_sym_size` | meta | host/meta |  | Primary overload sym_size.int(self, dim=1) -> 4. |
| `tachyon_sym_storage_offset` | meta | host/meta |  | SymInt metadata; clone_inputs() resets storage offset to 0 for the reference. |
| `tachyon_sym_stride` | meta | host/meta |  | Primary overload sym_stride.int(self, dim=0) on transposed (4,3) view -> 1. |
| `tachyon_t` | meta | host/meta |  | config: {"in_shape": [3, 4]} |
| `tachyon_t_` | meta | host/meta | yes | config: {"in_shape": [3, 4]} |
| `tachyon_t_copy` | meta | TileLang kernel |  | 2-D transpose copy: output (4,3) contiguous. |
| `tachyon_take` | indexing | TileLang kernel |  | test: shape [3,3], index shape [2,2] values [0,4,8,2] -> output shape [2,2] |
| `tachyon_tan` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_tan_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["bounded"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape":... |
| `tachyon_tanh` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_tanh_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_tanh_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_tensor_split` | indexing | TileLang kernel |  | primary overload tensor_split.sections; test: shape [2,7], dim=1, sections=3 |
| `tachyon_threshold` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_threshold_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_threshold_backward` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "normal"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8]], "out_dtype": "float32", "out_... |
| `tachyon_to` | meta | TileLang kernel |  | Primary overload to.device(self, device, dtype); tested as an on-device cast float32 -> float64 through a TileLang cast kernel (device unchanged). |
| `tachyon_topk` | reduction | TileLang kernel |  | k=2, dim=1, largest=True, sorted=True on (3,4,5); distinct random values. |
| `tachyon_trace` | reduction | TileLang kernel |  | Rectangular 5x7 matrix: sums min(H, W)=5 diagonal elements. |
| `tachyon_transpose` | meta | host/meta |  | aten::transpose.int primary overload (dims 0 and 2 on a (2,3,4) tensor). |
| `tachyon_transpose_` | meta | host/meta | yes | config: {"dim0": 0, "dim1": 2, "in_shape": [2, 3, 4]} |
| `tachyon_transpose_copy` | meta | TileLang kernel |  | Primary transpose_copy.int(self, 0, 2): output (4,3,2) contiguous. |
| `tachyon_triangular_solve` | linalg | TileLang kernel |  | config: {"a_seed": 2, "b_seed": 3, "k": 3, "n": 4, "transpose": false, "unitriangular": false, "upper": true} |
| `tachyon_tril` | indexing | TileLang kernel |  | test: shape [3,4], diagonal=1 |
| `tachyon_tril_` | indexing | TileLang kernel | yes | in-place; test: shape [3,3], diagonal=1 |
| `tachyon_tril_indices` | indexing | TileLang kernel |  | test: row=3, col=4, offset=1 -> (2, 9) int64 coordinates |
| `tachyon_triu` | indexing | TileLang kernel |  | test: shape [3,4], diagonal=-1 |
| `tachyon_triu_` | indexing | TileLang kernel | yes | in-place; test: shape [3,3], diagonal=-1 |
| `tachyon_triu_indices` | indexing | TileLang kernel |  | test: row=3, col=4, offset=-1 -> (2, 11) int64 coordinates |
| `tachyon_true_divide` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_true_divide_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_trunc` | elementwise | TileLang kernel |  | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_trunc_` | elementwise | TileLang kernel | yes | config: {"arity": 1, "gens": ["normal"], "in_dtype": "float32", "in_dtypes": ["float32"], "in_shapes": [[1024]], "out_dtype": "float32", "out_dtypes": ["float32"], "out_shape": ... |
| `tachyon_unbind` | indexing | TileLang kernel |  | test: shape [3,4], dim=0 -> 3 tensors of shape [4] |
| `tachyon_unbind_copy` | indexing | TileLang kernel |  | test: shape [3,4], dim=1 -> 4 tensors of shape [3] |
| `tachyon_unfold` | spatial | TileLang kernel |  | materialises the unfolded window tensor with contiguous layout |
| `tachyon_unfold_backward` | spatial | TileLang kernel |  | config: {"dim": 2, "input_shape": [2, 3, 5], "size": 3, "step": 2} |
| `tachyon_unfold_copy` | spatial | TileLang kernel |  | materialises the unfolded window tensor with contiguous layout |
| `tachyon_uniform` | random | TileLang kernel |  | uniform [from, to); property check range/mean/std; runner inplace=False for stochastic in-place ops |
| `tachyon_uniform_` | random | TileLang kernel | yes | uniform [from, to); property check range/mean/std; runner inplace=False for stochastic in-place ops |
| `tachyon_unique_consecutive` | reduction | TileLang kernel |  | Canonical 1-D pattern [1,1,2,3,3,3,2,2] with return_inverse=True, return_counts=True; output length (n_unique=4) is host metadata supplied in config. |
| `tachyon_unique_dim` | reduction | TileLang kernel |  | canonical dim=0, sorted=True, return_inverse=True, return_counts=True on a deterministic (6,3) matrix with duplicate rows; unique rows are lexicographically sorted like ATen sor... |
| `tachyon_unsafe_chunk` | indexing | TileLang kernel |  | test: shape [2,5], dim=1, chunks=3 |
| `tachyon_unsafe_split` | indexing | TileLang kernel |  | test: shape [2,5], dim=1, split_size=2 |
| `tachyon_unsafe_split_with_sizes` | indexing | TileLang kernel |  | test: shape [2,5], dim=1, split_sizes=[2,3] |
| `tachyon_unsqueeze` | meta | host/meta |  | config: {"dim": 1, "in_shape": [2, 3]} |
| `tachyon_unsqueeze_` | meta | host/meta | yes | config: {"dim": 1, "in_shape": [2, 3]} |
| `tachyon_unsqueeze_copy` | meta | TileLang kernel |  | dim=1 inserted; output (2,1,3) materialised contiguously. |
| `tachyon_upsample_bicubic2d` | spatial | TileLang kernel |  | config: {"align_corners": false, "input_shape": [1, 2, 4, 5], "output_size": [7, 9]} |
| `tachyon_upsample_bilinear2d` | spatial | TileLang kernel |  | config: {"align_corners": false, "input_shape": [1, 2, 4, 5], "output_size": [7, 9]} |
| `tachyon_upsample_linear1d` | spatial | TileLang kernel |  | config: {"align_corners": true, "input_shape": [1, 2, 4], "output_size": [7]} |
| `tachyon_upsample_nearest1d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 5], "output_size": [7]} |
| `tachyon_upsample_nearest2d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 4, 5], "output_size": [7, 9]} |
| `tachyon_upsample_nearest2d_backward` | spatial | TileLang kernel |  | config: {"input_size": [1, 2, 4, 5], "output_size": [7, 9]} |
| `tachyon_upsample_nearest3d` | spatial | TileLang kernel |  | config: {"input_shape": [1, 2, 3, 4, 4], "output_size": [5, 6, 7]} |
| `tachyon_upsample_trilinear3d` | spatial | TileLang kernel |  | config: {"align_corners": true, "input_shape": [1, 2, 3, 4, 4], "output_size": [5, 6, 7]} |
| `tachyon_var` | reduction | TileLang kernel |  | Default full-reduction overload with unbiased=True (correction=1). |
| `tachyon_var_mean` | reduction | TileLang kernel |  | Default full-reduction overload with unbiased=True returning (std/var, mean). |
| `tachyon_vdot` | matmul | TileLang kernel |  | config: {"a_seed": 0, "b_seed": 1, "dtype": "complex64", "n": 6} |
| `tachyon_view` | meta | host/meta |  | config: {"in_shape": [2, 3, 4], "shape": [4, 6]} |
| `tachyon_view_as_complex` | meta | host/meta |  | Real (3,4,2) float tensor viewed as complex64 (3,4); shares storage. |
| `tachyon_view_as_real` | meta | host/meta |  | complex64 (3,4) viewed as real float32 (3,4,2); shares storage. |
| `tachyon_view_copy` | meta | TileLang kernel |  | Primary view_copy overload (size [4,6]) materialised contiguously. |
| `tachyon_where` | elementwise | TileLang kernel |  | config: {"arity": 3, "gens": ["bool", "normal", "normal"], "in_dtype": "bool", "in_dtypes": ["bool", "float32", "float32"], "in_shapes": [[4, 8, 8], [4, 8, 8], [4, 8, 8]], "out_... |
| `tachyon_xlogy` | elementwise | TileLang kernel |  | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_xlogy_` | elementwise | TileLang kernel | yes | config: {"arity": 2, "gens": ["normal", "pos"], "in_dtype": "float32", "in_dtypes": ["float32", "float32"], "in_shapes": [[4, 8, 8], [1, 8, 1]], "out_dtype": "float32", "out_dty... |
| `tachyon_zero` | meta | TileLang kernel |  | Out-of-place zero fill kernel. |
| `tachyon_zero_` | meta | TileLang kernel | yes | In-place zero fill kernel. |
| `tachyon_zeros` | meta | TileLang kernel |  | Primary overload zeros.names(size, names=None); zero-fill TileLang kernel. |
| `tachyon_zeros_like` | meta | TileLang kernel |  | config: {"in_shape": [3, 4], "out_dtype": "float32", "out_shape": [3, 4], "value": 0.0} |
