# PyTorch ATen 算子清单（TachyonOps 基础算子参考）

> **TachyonOps（超光算子库）v0.2.1**：下面列出 PyTorch ATen 的基础算子原始名称；TachyonOps 以规范名 `tachyon_<op>` 注册并对外暴露每个算子（例如 `abs` → `tachyon_abs`、`mm` → `tachyon_mm`、`fft_fft` → `tachyon_fft_fft`）。`ops_manifest.json`、`src/tachyon_<op>/`、构建产物与验证报告均使用带 `tachyon_` 前缀的名称，裸 ATen 名称仅作为参考实现和兼容别名。
>
> 基于当前环境动态生成 · PyTorch `2.11.0+cu130` · 共 **705** 个算子（**705** 个基础算子）

## 统计概览

| 指标 | 数量 |
| :--- | :--- |
| 算子总数（含重载变体） | 705 |
| 基础算子数（去重后） | 705 |

## 目录

- [abs](#abs)
- [abs_](#abs_)
- [absolute](#absolute)
- [absolute_](#absolute_)
- [acos](#acos)
- [acos_](#acos_)
- [acosh](#acosh)
- [acosh_](#acosh_)
- [adaptive_max_pool2d](#adaptive_max_pool2d)
- [adaptive_max_pool2d_backward](#adaptive_max_pool2d_backward)
- [adaptive_max_pool3d](#adaptive_max_pool3d)
- [adaptive_max_pool3d_backward](#adaptive_max_pool3d_backward)
- [add](#add)
- [add_](#add_)
- [addbmm](#addbmm)
- [addbmm_](#addbmm_)
- [addcdiv](#addcdiv)
- [addcdiv_](#addcdiv_)
- [addcmul](#addcmul)
- [addcmul_](#addcmul_)
- [addmm](#addmm)
- [addmm_](#addmm_)
- [addmv](#addmv)
- [addmv_](#addmv_)
- [addr](#addr)
- [affine_grid_generator](#affine_grid_generator)
- [alias](#alias)
- [alias_copy](#alias_copy)
- [all](#all)
- [alpha_dropout](#alpha_dropout)
- [amax](#amax)
- [amin](#amin)
- [aminmax](#aminmax)
- [angle](#angle)
- [any](#any)
- [arange](#arange)
- [arccos](#arccos)
- [arccos_](#arccos_)
- [arccosh](#arccosh)
- [arccosh_](#arccosh_)
- [arcsin](#arcsin)
- [arcsin_](#arcsin_)
- [arcsinh](#arcsinh)
- [arcsinh_](#arcsinh_)
- [arctan](#arctan)
- [arctan2](#arctan2)
- [arctan2_](#arctan2_)
- [arctan_](#arctan_)
- [arctanh](#arctanh)
- [arctanh_](#arctanh_)
- [argmax](#argmax)
- [argmin](#argmin)
- [as_strided](#as_strided)
- [as_strided_](#as_strided_)
- [as_strided_copy](#as_strided_copy)
- [as_strided_scatter](#as_strided_scatter)
- [asin](#asin)
- [asin_](#asin_)
- [asinh](#asinh)
- [asinh_](#asinh_)
- [atan](#atan)
- [atan2](#atan2)
- [atan2_](#atan2_)
- [atan_](#atan_)
- [atanh](#atanh)
- [atanh_](#atanh_)
- [avg_pool2d](#avg_pool2d)
- [avg_pool2d_backward](#avg_pool2d_backward)
- [avg_pool3d](#avg_pool3d)
- [avg_pool3d_backward](#avg_pool3d_backward)
- [baddbmm](#baddbmm)
- [baddbmm_](#baddbmm_)
- [batch_norm_backward](#batch_norm_backward)
- [bernoulli](#bernoulli)
- [bernoulli_](#bernoulli_)
- [binary_cross_entropy](#binary_cross_entropy)
- [binary_cross_entropy_backward](#binary_cross_entropy_backward)
- [binary_cross_entropy_with_logits](#binary_cross_entropy_with_logits)
- [bincount](#bincount)
- [bitwise_and](#bitwise_and)
- [bitwise_and_](#bitwise_and_)
- [bitwise_left_shift](#bitwise_left_shift)
- [bitwise_left_shift_](#bitwise_left_shift_)
- [bitwise_not](#bitwise_not)
- [bitwise_not_](#bitwise_not_)
- [bitwise_or](#bitwise_or)
- [bitwise_or_](#bitwise_or_)
- [bitwise_right_shift](#bitwise_right_shift)
- [bitwise_right_shift_](#bitwise_right_shift_)
- [bitwise_xor](#bitwise_xor)
- [bitwise_xor_](#bitwise_xor_)
- [block_diag](#block_diag)
- [bmm](#bmm)
- [broadcast_tensors](#broadcast_tensors)
- [bucketize](#bucketize)
- [cat](#cat)
- [cauchy](#cauchy)
- [cauchy_](#cauchy_)
- [ceil](#ceil)
- [ceil_](#ceil_)
- [celu](#celu)
- [celu_](#celu_)
- [channel_shuffle](#channel_shuffle)
- [cholesky](#cholesky)
- [cholesky_inverse](#cholesky_inverse)
- [cholesky_solve](#cholesky_solve)
- [clamp](#clamp)
- [clamp_](#clamp_)
- [clamp_max](#clamp_max)
- [clamp_max_](#clamp_max_)
- [clamp_min](#clamp_min)
- [clamp_min_](#clamp_min_)
- [clip](#clip)
- [clip_](#clip_)
- [clone](#clone)
- [col2im](#col2im)
- [complex](#complex)
- [conj](#conj)
- [conj_physical](#conj_physical)
- [conj_physical_](#conj_physical_)
- [constant_pad_nd](#constant_pad_nd)
- [conv2d](#conv2d)
- [convolution](#convolution)
- [convolution_backward](#convolution_backward)
- [copy](#copy)
- [copy_](#copy_)
- [copysign](#copysign)
- [copysign_](#copysign_)
- [cos](#cos)
- [cos_](#cos_)
- [cosh](#cosh)
- [cosh_](#cosh_)
- [count_nonzero](#count_nonzero)
- [cudnn_batch_norm](#cudnn_batch_norm)
- [cudnn_batch_norm_backward](#cudnn_batch_norm_backward)
- [cummax](#cummax)
- [cummin](#cummin)
- [cumprod](#cumprod)
- [cumprod_](#cumprod_)
- [cumsum](#cumsum)
- [cumsum_](#cumsum_)
- [deg2rad](#deg2rad)
- [deg2rad_](#deg2rad_)
- [dense_dim](#dense_dim)
- [detach](#detach)
- [diag](#diag)
- [diag_embed](#diag_embed)
- [diagonal](#diagonal)
- [diagonal_backward](#diagonal_backward)
- [diagonal_copy](#diagonal_copy)
- [diagonal_scatter](#diagonal_scatter)
- [digamma](#digamma)
- [digamma_](#digamma_)
- [dim](#dim)
- [dist](#dist)
- [div](#div)
- [div_](#div_)
- [divide](#divide)
- [divide_](#divide_)
- [dot](#dot)
- [dropout](#dropout)
- [elu](#elu)
- [elu_](#elu_)
- [elu_backward](#elu_backward)
- [embedding](#embedding)
- [embedding_dense_backward](#embedding_dense_backward)
- [empty](#empty)
- [empty_like](#empty_like)
- [empty_permuted](#empty_permuted)
- [empty_strided](#empty_strided)
- [eq](#eq)
- [eq_](#eq_)
- [erf](#erf)
- [erf_](#erf_)
- [erfc](#erfc)
- [erfc_](#erfc_)
- [erfinv](#erfinv)
- [erfinv_](#erfinv_)
- [exp](#exp)
- [exp2](#exp2)
- [exp2_](#exp2_)
- [exp_](#exp_)
- [expand](#expand)
- [expand_copy](#expand_copy)
- [expm1](#expm1)
- [expm1_](#expm1_)
- [exponential](#exponential)
- [exponential_](#exponential_)
- [eye](#eye)
- [fft_fft](#fft_fft)
- [fft_fft2](#fft_fft2)
- [fft_fftn](#fft_fftn)
- [fft_fftshift](#fft_fftshift)
- [fft_hfft](#fft_hfft)
- [fft_hfft2](#fft_hfft2)
- [fft_hfftn](#fft_hfftn)
- [fft_ifft](#fft_ifft)
- [fft_ifft2](#fft_ifft2)
- [fft_ifftn](#fft_ifftn)
- [fft_ifftshift](#fft_ifftshift)
- [fft_ihfft](#fft_ihfft)
- [fft_ihfft2](#fft_ihfft2)
- [fft_ihfftn](#fft_ihfftn)
- [fft_irfft](#fft_irfft)
- [fft_irfft2](#fft_irfft2)
- [fft_irfftn](#fft_irfftn)
- [fft_rfft](#fft_rfft)
- [fft_rfft2](#fft_rfft2)
- [fft_rfftn](#fft_rfftn)
- [fill](#fill)
- [fill_](#fill_)
- [fix](#fix)
- [fix_](#fix_)
- [flip](#flip)
- [float_power_](#float_power_)
- [floor](#floor)
- [floor_](#floor_)
- [floor_divide](#floor_divide)
- [floor_divide_](#floor_divide_)
- [fmax](#fmax)
- [fmin](#fmin)
- [fmod](#fmod)
- [fmod_](#fmod_)
- [frac](#frac)
- [frac_](#frac_)
- [fractional_max_pool2d](#fractional_max_pool2d)
- [frexp](#frexp)
- [full](#full)
- [full_like](#full_like)
- [gather](#gather)
- [gcd](#gcd)
- [gcd_](#gcd_)
- [ge](#ge)
- [ge_](#ge_)
- [gelu](#gelu)
- [gelu_](#gelu_)
- [gelu_backward](#gelu_backward)
- [geometric](#geometric)
- [geometric_](#geometric_)
- [glu](#glu)
- [glu_backward](#glu_backward)
- [greater](#greater)
- [greater_](#greater_)
- [greater_equal](#greater_equal)
- [greater_equal_](#greater_equal_)
- [grid_sampler_2d](#grid_sampler_2d)
- [grid_sampler_2d_backward](#grid_sampler_2d_backward)
- [grid_sampler_3d](#grid_sampler_3d)
- [grid_sampler_3d_backward](#grid_sampler_3d_backward)
- [gru](#gru)
- [gt](#gt)
- [gt_](#gt_)
- [hardshrink](#hardshrink)
- [hardsigmoid](#hardsigmoid)
- [hardsigmoid_](#hardsigmoid_)
- [hardsigmoid_backward](#hardsigmoid_backward)
- [hardswish](#hardswish)
- [hardswish_](#hardswish_)
- [hardswish_backward](#hardswish_backward)
- [hardtanh](#hardtanh)
- [hardtanh_](#hardtanh_)
- [hardtanh_backward](#hardtanh_backward)
- [heaviside](#heaviside)
- [heaviside_](#heaviside_)
- [hinge_embedding_loss](#hinge_embedding_loss)
- [histc](#histc)
- [huber_loss](#huber_loss)
- [huber_loss_backward](#huber_loss_backward)
- [hypot](#hypot)
- [hypot_](#hypot_)
- [i0](#i0)
- [i0_](#i0_)
- [igamma](#igamma)
- [igamma_](#igamma_)
- [igammac](#igammac)
- [igammac_](#igammac_)
- [im2col](#im2col)
- [imag](#imag)
- [index](#index)
- [index_add](#index_add)
- [index_add_](#index_add_)
- [index_copy](#index_copy)
- [index_copy_](#index_copy_)
- [index_fill](#index_fill)
- [index_fill_](#index_fill_)
- [index_put](#index_put)
- [index_put_](#index_put_)
- [index_reduce](#index_reduce)
- [index_reduce_](#index_reduce_)
- [index_select](#index_select)
- [is_coalesced](#is_coalesced)
- [is_complex](#is_complex)
- [is_contiguous](#is_contiguous)
- [is_non_overlapping_and_dense](#is_non_overlapping_and_dense)
- [is_pinned](#is_pinned)
- [is_same_size](#is_same_size)
- [is_strides_like_format](#is_strides_like_format)
- [isfinite](#isfinite)
- [isin](#isin)
- [isinf](#isinf)
- [isnan](#isnan)
- [isneginf](#isneginf)
- [isposinf](#isposinf)
- [istft](#istft)
- [item](#item)
- [kthvalue](#kthvalue)
- [lcm](#lcm)
- [lcm_](#lcm_)
- [ldexp](#ldexp)
- [ldexp_](#ldexp_)
- [le](#le)
- [le_](#le_)
- [leaky_relu](#leaky_relu)
- [leaky_relu_](#leaky_relu_)
- [leaky_relu_backward](#leaky_relu_backward)
- [lerp](#lerp)
- [lerp_](#lerp_)
- [less](#less)
- [less_](#less_)
- [less_equal](#less_equal)
- [less_equal_](#less_equal_)
- [lgamma](#lgamma)
- [lgamma_](#lgamma_)
- [lift](#lift)
- [lift_fresh](#lift_fresh)
- [lift_fresh_copy](#lift_fresh_copy)
- [linalg_cholesky_ex](#linalg_cholesky_ex)
- [linalg_cross](#linalg_cross)
- [linalg_eig](#linalg_eig)
- [linalg_eigvals](#linalg_eigvals)
- [linalg_householder_product](#linalg_householder_product)
- [linalg_inv_ex](#linalg_inv_ex)
- [linalg_ldl_factor_ex](#linalg_ldl_factor_ex)
- [linalg_ldl_solve](#linalg_ldl_solve)
- [linalg_lu](#linalg_lu)
- [linalg_lu_factor_ex](#linalg_lu_factor_ex)
- [linalg_lu_solve](#linalg_lu_solve)
- [linalg_matrix_exp](#linalg_matrix_exp)
- [linalg_qr](#linalg_qr)
- [linalg_solve_triangular](#linalg_solve_triangular)
- [linalg_vector_norm](#linalg_vector_norm)
- [linear](#linear)
- [linear_backward](#linear_backward)
- [linspace](#linspace)
- [log](#log)
- [log10](#log10)
- [log10_](#log10_)
- [log1p](#log1p)
- [log1p_](#log1p_)
- [log2](#log2)
- [log2_](#log2_)
- [log_](#log_)
- [log_normal](#log_normal)
- [log_normal_](#log_normal_)
- [log_sigmoid_backward](#log_sigmoid_backward)
- [log_sigmoid_forward](#log_sigmoid_forward)
- [logaddexp](#logaddexp)
- [logaddexp2](#logaddexp2)
- [logcumsumexp](#logcumsumexp)
- [logical_and](#logical_and)
- [logical_and_](#logical_and_)
- [logical_not](#logical_not)
- [logical_not_](#logical_not_)
- [logical_or](#logical_or)
- [logical_or_](#logical_or_)
- [logical_xor](#logical_xor)
- [logical_xor_](#logical_xor_)
- [logit](#logit)
- [logit_](#logit_)
- [logit_backward](#logit_backward)
- [logspace](#logspace)
- [logsumexp](#logsumexp)
- [lstm](#lstm)
- [lt](#lt)
- [lt_](#lt_)
- [lu_unpack](#lu_unpack)
- [margin_ranking_loss](#margin_ranking_loss)
- [masked_fill](#masked_fill)
- [masked_fill_](#masked_fill_)
- [masked_scatter](#masked_scatter)
- [masked_scatter_](#masked_scatter_)
- [masked_scatter_backward](#masked_scatter_backward)
- [masked_select](#masked_select)
- [matmul](#matmul)
- [max](#max)
- [max_pool2d_with_indices](#max_pool2d_with_indices)
- [max_pool2d_with_indices_backward](#max_pool2d_with_indices_backward)
- [max_pool3d_with_indices](#max_pool3d_with_indices)
- [max_pool3d_with_indices_backward](#max_pool3d_with_indices_backward)
- [max_unpool2d](#max_unpool2d)
- [max_unpool3d](#max_unpool3d)
- [maximum](#maximum)
- [mean](#mean)
- [median](#median)
- [meshgrid](#meshgrid)
- [min](#min)
- [minimum](#minimum)
- [miopen_batch_norm](#miopen_batch_norm)
- [miopen_batch_norm_backward](#miopen_batch_norm_backward)
- [miopen_rnn](#miopen_rnn)
- [mish](#mish)
- [mish_](#mish_)
- [mish_backward](#mish_backward)
- [mkldnn_rnn_layer](#mkldnn_rnn_layer)
- [mkldnn_rnn_layer_backward](#mkldnn_rnn_layer_backward)
- [mm](#mm)
- [mode](#mode)
- [mse_loss](#mse_loss)
- [mse_loss_backward](#mse_loss_backward)
- [mul](#mul)
- [mul_](#mul_)
- [multi_margin_loss](#multi_margin_loss)
- [multilabel_margin_loss_forward](#multilabel_margin_loss_forward)
- [multinomial](#multinomial)
- [multiply](#multiply)
- [multiply_](#multiply_)
- [mv](#mv)
- [mvlgamma](#mvlgamma)
- [mvlgamma_](#mvlgamma_)
- [name](#name)
- [nan_to_num](#nan_to_num)
- [nan_to_num_](#nan_to_num_)
- [nanmedian](#nanmedian)
- [nansum](#nansum)
- [narrow](#narrow)
- [narrow_copy](#narrow_copy)
- [native_batch_norm](#native_batch_norm)
- [native_batch_norm_backward](#native_batch_norm_backward)
- [native_dropout](#native_dropout)
- [native_dropout_backward](#native_dropout_backward)
- [native_group_norm](#native_group_norm)
- [native_group_norm_backward](#native_group_norm_backward)
- [native_layer_norm](#native_layer_norm)
- [native_layer_norm_backward](#native_layer_norm_backward)
- [ne](#ne)
- [ne_](#ne_)
- [neg](#neg)
- [neg_](#neg_)
- [negative](#negative)
- [negative_](#negative_)
- [new_empty](#new_empty)
- [new_empty_strided](#new_empty_strided)
- [new_full](#new_full)
- [new_ones](#new_ones)
- [new_zeros](#new_zeros)
- [nextafter](#nextafter)
- [nextafter_](#nextafter_)
- [nll_loss](#nll_loss)
- [nll_loss2d_backward](#nll_loss2d_backward)
- [nll_loss2d_forward](#nll_loss2d_forward)
- [nll_loss_backward](#nll_loss_backward)
- [nll_loss_forward](#nll_loss_forward)
- [nonzero](#nonzero)
- [nonzero_numpy](#nonzero_numpy)
- [nonzero_static](#nonzero_static)
- [norm](#norm)
- [normal](#normal)
- [normal_](#normal_)
- [not_equal](#not_equal)
- [not_equal_](#not_equal_)
- [numel](#numel)
- [ones](#ones)
- [ones_like](#ones_like)
- [ormqr](#ormqr)
- [pad_sequence](#pad_sequence)
- [pairwise_distance](#pairwise_distance)
- [pdist](#pdist)
- [permute](#permute)
- [permute_copy](#permute_copy)
- [pin_memory](#pin_memory)
- [pixel_shuffle](#pixel_shuffle)
- [pixel_unshuffle](#pixel_unshuffle)
- [poisson](#poisson)
- [polar](#polar)
- [polygamma](#polygamma)
- [positive](#positive)
- [pow](#pow)
- [pow_](#pow_)
- [prelu](#prelu)
- [prod](#prod)
- [quantized_gru](#quantized_gru)
- [quantized_lstm](#quantized_lstm)
- [rad2deg](#rad2deg)
- [rad2deg_](#rad2deg_)
- [rand](#rand)
- [rand_like](#rand_like)
- [randint](#randint)
- [randint_like](#randint_like)
- [randn](#randn)
- [randn_like](#randn_like)
- [randperm](#randperm)
- [real](#real)
- [reciprocal](#reciprocal)
- [reciprocal_](#reciprocal_)
- [reflection_pad1d](#reflection_pad1d)
- [reflection_pad1d_backward](#reflection_pad1d_backward)
- [reflection_pad2d](#reflection_pad2d)
- [reflection_pad2d_backward](#reflection_pad2d_backward)
- [reflection_pad3d](#reflection_pad3d)
- [reflection_pad3d_backward](#reflection_pad3d_backward)
- [relu](#relu)
- [relu6](#relu6)
- [relu_](#relu_)
- [remainder](#remainder)
- [remainder_](#remainder_)
- [renorm](#renorm)
- [renorm_](#renorm_)
- [repeat](#repeat)
- [repeat_interleave](#repeat_interleave)
- [replication_pad1d](#replication_pad1d)
- [replication_pad1d_backward](#replication_pad1d_backward)
- [replication_pad2d](#replication_pad2d)
- [replication_pad2d_backward](#replication_pad2d_backward)
- [replication_pad3d](#replication_pad3d)
- [replication_pad3d_backward](#replication_pad3d_backward)
- [reshape](#reshape)
- [resize](#resize)
- [resize_as](#resize_as)
- [resize_as_](#resize_as_)
- [rnn_relu](#rnn_relu)
- [rnn_tanh](#rnn_tanh)
- [roll](#roll)
- [rot90](#rot90)
- [round](#round)
- [round_](#round_)
- [rrelu_with_noise](#rrelu_with_noise)
- [rrelu_with_noise_](#rrelu_with_noise_)
- [rrelu_with_noise_backward](#rrelu_with_noise_backward)
- [rrelu_with_noise_functional](#rrelu_with_noise_functional)
- [rsqrt](#rsqrt)
- [rsqrt_](#rsqrt_)
- [rsub](#rsub)
- [scalar_tensor](#scalar_tensor)
- [scatter](#scatter)
- [scatter_](#scatter_)
- [scatter_add](#scatter_add)
- [scatter_add_](#scatter_add_)
- [scatter_reduce](#scatter_reduce)
- [scatter_reduce_](#scatter_reduce_)
- [searchsorted](#searchsorted)
- [segment_reduce](#segment_reduce)
- [select](#select)
- [select_backward](#select_backward)
- [select_scatter](#select_scatter)
- [selu](#selu)
- [selu_](#selu_)
- [set_](#set_)
- [sgn](#sgn)
- [sgn_](#sgn_)
- [sigmoid](#sigmoid)
- [sigmoid_](#sigmoid_)
- [sigmoid_backward](#sigmoid_backward)
- [sign](#sign)
- [sign_](#sign_)
- [signbit](#signbit)
- [silu](#silu)
- [silu_](#silu_)
- [silu_backward](#silu_backward)
- [sin](#sin)
- [sin_](#sin_)
- [sinc](#sinc)
- [sinc_](#sinc_)
- [sinh](#sinh)
- [sinh_](#sinh_)
- [size](#size)
- [slice](#slice)
- [slice_backward](#slice_backward)
- [slice_scatter](#slice_scatter)
- [smooth_l1_loss](#smooth_l1_loss)
- [smooth_l1_loss_backward](#smooth_l1_loss_backward)
- [soft_margin_loss](#soft_margin_loss)
- [soft_margin_loss_backward](#soft_margin_loss_backward)
- [softplus](#softplus)
- [softplus_backward](#softplus_backward)
- [softshrink](#softshrink)
- [sort](#sort)
- [sparse_dim](#sparse_dim)
- [special_airy_ai](#special_airy_ai)
- [special_bessel_j0](#special_bessel_j0)
- [special_bessel_j1](#special_bessel_j1)
- [special_bessel_y0](#special_bessel_y0)
- [special_bessel_y1](#special_bessel_y1)
- [special_chebyshev_polynomial_t](#special_chebyshev_polynomial_t)
- [special_chebyshev_polynomial_u](#special_chebyshev_polynomial_u)
- [special_chebyshev_polynomial_v](#special_chebyshev_polynomial_v)
- [special_chebyshev_polynomial_w](#special_chebyshev_polynomial_w)
- [special_entr](#special_entr)
- [special_erfcx](#special_erfcx)
- [special_hermite_polynomial_h](#special_hermite_polynomial_h)
- [special_hermite_polynomial_he](#special_hermite_polynomial_he)
- [special_i0e](#special_i0e)
- [special_i1](#special_i1)
- [special_i1e](#special_i1e)
- [special_laguerre_polynomial_l](#special_laguerre_polynomial_l)
- [special_legendre_polynomial_p](#special_legendre_polynomial_p)
- [special_log_ndtr](#special_log_ndtr)
- [special_modified_bessel_i0](#special_modified_bessel_i0)
- [special_modified_bessel_i1](#special_modified_bessel_i1)
- [special_modified_bessel_k0](#special_modified_bessel_k0)
- [special_modified_bessel_k1](#special_modified_bessel_k1)
- [special_ndtr](#special_ndtr)
- [special_ndtri](#special_ndtri)
- [special_scaled_modified_bessel_k0](#special_scaled_modified_bessel_k0)
- [special_scaled_modified_bessel_k1](#special_scaled_modified_bessel_k1)
- [special_shifted_chebyshev_polynomial_t](#special_shifted_chebyshev_polynomial_t)
- [special_shifted_chebyshev_polynomial_u](#special_shifted_chebyshev_polynomial_u)
- [special_shifted_chebyshev_polynomial_v](#special_shifted_chebyshev_polynomial_v)
- [special_shifted_chebyshev_polynomial_w](#special_shifted_chebyshev_polynomial_w)
- [special_spherical_bessel_j0](#special_spherical_bessel_j0)
- [special_xlog1py](#special_xlog1py)
- [special_zeta](#special_zeta)
- [split](#split)
- [split_with_sizes](#split_with_sizes)
- [split_with_sizes_copy](#split_with_sizes_copy)
- [sqrt](#sqrt)
- [sqrt_](#sqrt_)
- [square](#square)
- [square_](#square_)
- [squeeze](#squeeze)
- [squeeze_copy](#squeeze_copy)
- [stack](#stack)
- [std](#std)
- [std_mean](#std_mean)
- [stft](#stft)
- [storage_offset](#storage_offset)
- [stride](#stride)
- [sub](#sub)
- [sub_](#sub_)
- [subtract](#subtract)
- [subtract_](#subtract_)
- [sum](#sum)
- [svd](#svd)
- [sym_constrain_range](#sym_constrain_range)
- [sym_constrain_range_for_size](#sym_constrain_range_for_size)
- [sym_numel](#sym_numel)
- [sym_size](#sym_size)
- [sym_storage_offset](#sym_storage_offset)
- [sym_stride](#sym_stride)
- [t](#t)
- [t_](#t_)
- [t_copy](#t_copy)
- [take](#take)
- [tan](#tan)
- [tan_](#tan_)
- [tanh](#tanh)
- [tanh_](#tanh_)
- [tanh_backward](#tanh_backward)
- [tensor_split](#tensor_split)
- [threshold](#threshold)
- [threshold_](#threshold_)
- [threshold_backward](#threshold_backward)
- [to](#to)
- [topk](#topk)
- [trace](#trace)
- [transpose](#transpose)
- [transpose_](#transpose_)
- [transpose_copy](#transpose_copy)
- [triangular_solve](#triangular_solve)
- [tril](#tril)
- [tril_](#tril_)
- [tril_indices](#tril_indices)
- [triu](#triu)
- [triu_](#triu_)
- [triu_indices](#triu_indices)
- [true_divide](#true_divide)
- [true_divide_](#true_divide_)
- [trunc](#trunc)
- [trunc_](#trunc_)
- [unbind](#unbind)
- [unbind_copy](#unbind_copy)
- [unfold](#unfold)
- [unfold_backward](#unfold_backward)
- [unfold_copy](#unfold_copy)
- [uniform](#uniform)
- [uniform_](#uniform_)
- [unique_consecutive](#unique_consecutive)
- [unique_dim](#unique_dim)
- [unsafe_chunk](#unsafe_chunk)
- [unsafe_split](#unsafe_split)
- [unsafe_split_with_sizes](#unsafe_split_with_sizes)
- [unsqueeze](#unsqueeze)
- [unsqueeze_](#unsqueeze_)
- [unsqueeze_copy](#unsqueeze_copy)
- [upsample_bicubic2d](#upsample_bicubic2d)
- [upsample_bilinear2d](#upsample_bilinear2d)
- [upsample_linear1d](#upsample_linear1d)
- [upsample_nearest1d](#upsample_nearest1d)
- [upsample_nearest2d](#upsample_nearest2d)
- [upsample_nearest2d_backward](#upsample_nearest2d_backward)
- [upsample_nearest3d](#upsample_nearest3d)
- [upsample_trilinear3d](#upsample_trilinear3d)
- [var](#var)
- [var_mean](#var_mean)
- [vdot](#vdot)
- [view](#view)
- [view_as_complex](#view_as_complex)
- [view_as_real](#view_as_real)
- [view_copy](#view_copy)
- [where](#where)
- [xlogy](#xlogy)
- [xlogy_](#xlogy_)
- [zero](#zero)
- [zero_](#zero_)
- [zeros](#zeros)
- [zeros_like](#zeros_like)

---

## abs

| 重载变体 | 签名 |
| :--- | :--- |
| `abs` | `` |
| `abs` | `out` |

## abs_

| 重载变体 | 签名 |
| :--- | :--- |
| `abs_` | `` |

## absolute

| 重载变体 | 签名 |
| :--- | :--- |
| `absolute` | `` |
| `absolute` | `out` |

## absolute_

| 重载变体 | 签名 |
| :--- | :--- |
| `absolute_` | `` |

## acos

| 重载变体 | 签名 |
| :--- | :--- |
| `acos` | `` |
| `acos` | `out` |
| `acos` | `int` |
| `acos` | `float` |
| `acos` | `complex` |
| `acos` | `Scalar` |

## acos_

| 重载变体 | 签名 |
| :--- | :--- |
| `acos_` | `` |

## acosh

| 重载变体 | 签名 |
| :--- | :--- |
| `acosh` | `` |
| `acosh` | `out` |
| `acosh` | `int` |
| `acosh` | `float` |
| `acosh` | `complex` |
| `acosh` | `Scalar` |

## acosh_

| 重载变体 | 签名 |
| :--- | :--- |
| `acosh_` | `` |

## adaptive_max_pool2d

| 重载变体 | 签名 |
| :--- | :--- |
| `adaptive_max_pool2d` | `` |
| `adaptive_max_pool2d` | `out` |

## adaptive_max_pool2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `adaptive_max_pool2d_backward` | `` |
| `adaptive_max_pool2d_backward` | `grad_input` |

## adaptive_max_pool3d

| 重载变体 | 签名 |
| :--- | :--- |
| `adaptive_max_pool3d` | `` |
| `adaptive_max_pool3d` | `out` |

## adaptive_max_pool3d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `adaptive_max_pool3d_backward` | `` |
| `adaptive_max_pool3d_backward` | `grad_input` |

## add

| 重载变体 | 签名 |
| :--- | :--- |
| `add` | `Tensor` |
| `add` | `Scalar` |
| `add` | `out` |
| `add` | `Scalar_out` |
| `add` | `t` |
| `add` | `str` |
| `add` | `int` |
| `add` | `complex` |
| `add` | `float` |
| `add` | `int_complex` |
| `add` | `complex_int` |
| `add` | `float_complex` |
| `add` | `complex_float` |
| `add` | `int_float` |
| `add` | `float_int` |
| `add` | `` |

## add_

| 重载变体 | 签名 |
| :--- | :--- |
| `add_` | `Tensor` |
| `add_` | `Scalar` |
| `add_` | `t` |

## addbmm

| 重载变体 | 签名 |
| :--- | :--- |
| `addbmm` | `` |
| `addbmm` | `out` |

## addbmm_

| 重载变体 | 签名 |
| :--- | :--- |
| `addbmm_` | `` |

## addcdiv

| 重载变体 | 签名 |
| :--- | :--- |
| `addcdiv` | `` |
| `addcdiv` | `out` |

## addcdiv_

| 重载变体 | 签名 |
| :--- | :--- |
| `addcdiv_` | `` |

## addcmul

| 重载变体 | 签名 |
| :--- | :--- |
| `addcmul` | `` |
| `addcmul` | `out` |

## addcmul_

| 重载变体 | 签名 |
| :--- | :--- |
| `addcmul_` | `` |

## addmm

| 重载变体 | 签名 |
| :--- | :--- |
| `addmm` | `` |
| `addmm` | `out` |
| `addmm` | `dtype_out` |
| `addmm` | `dtype` |

## addmm_

| 重载变体 | 签名 |
| :--- | :--- |
| `addmm_` | `` |

## addmv

| 重载变体 | 签名 |
| :--- | :--- |
| `addmv` | `` |
| `addmv` | `out` |

## addmv_

| 重载变体 | 签名 |
| :--- | :--- |
| `addmv_` | `` |

## addr

| 重载变体 | 签名 |
| :--- | :--- |
| `addr` | `` |
| `addr` | `out` |

## affine_grid_generator

| 重载变体 | 签名 |
| :--- | :--- |
| `affine_grid_generator` | `` |
| `affine_grid_generator` | `out` |

## alias

| 重载变体 | 签名 |
| :--- | :--- |
| `alias` | `` |

## alias_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `alias_copy` | `` |
| `alias_copy` | `out` |

## all

| 重载变体 | 签名 |
| :--- | :--- |
| `all` | `` |
| `all` | `dim` |
| `all` | `dims` |
| `all` | `out` |
| `all` | `dims_out` |
| `all` | `all_out` |
| `all` | `dimname` |
| `all` | `dimname_out` |
| `all` | `int` |
| `all` | `float` |
| `all` | `bool` |

## alpha_dropout

| 重载变体 | 签名 |
| :--- | :--- |
| `alpha_dropout` | `` |

## amax

| 重载变体 | 签名 |
| :--- | :--- |
| `amax` | `` |
| `amax` | `out` |

## amin

| 重载变体 | 签名 |
| :--- | :--- |
| `amin` | `` |
| `amin` | `out` |

## aminmax

| 重载变体 | 签名 |
| :--- | :--- |
| `aminmax` | `` |
| `aminmax` | `out` |

## angle

| 重载变体 | 签名 |
| :--- | :--- |
| `angle` | `` |
| `angle` | `out` |
| `angle` | `int` |
| `angle` | `float` |
| `angle` | `complex` |
| `angle` | `Scalar` |

## any

| 重载变体 | 签名 |
| :--- | :--- |
| `any` | `` |
| `any` | `dim` |
| `any` | `dims` |
| `any` | `out` |
| `any` | `dims_out` |
| `any` | `all_out` |
| `any` | `dimname` |
| `any` | `dimname_out` |
| `any` | `str` |
| `any` | `int` |
| `any` | `float` |
| `any` | `bool` |

## arange

| 重载变体 | 签名 |
| :--- | :--- |
| `arange` | `` |
| `arange` | `start` |
| `arange` | `start_step` |
| `arange` | `start_out` |
| `arange` | `out` |

## arccos

| 重载变体 | 签名 |
| :--- | :--- |
| `arccos` | `` |
| `arccos` | `out` |

## arccos_

| 重载变体 | 签名 |
| :--- | :--- |
| `arccos_` | `` |

## arccosh

| 重载变体 | 签名 |
| :--- | :--- |
| `arccosh` | `` |
| `arccosh` | `out` |

## arccosh_

| 重载变体 | 签名 |
| :--- | :--- |
| `arccosh_` | `` |

## arcsin

| 重载变体 | 签名 |
| :--- | :--- |
| `arcsin` | `` |
| `arcsin` | `out` |

## arcsin_

| 重载变体 | 签名 |
| :--- | :--- |
| `arcsin_` | `` |

## arcsinh

| 重载变体 | 签名 |
| :--- | :--- |
| `arcsinh` | `` |
| `arcsinh` | `out` |

## arcsinh_

| 重载变体 | 签名 |
| :--- | :--- |
| `arcsinh_` | `` |

## arctan

| 重载变体 | 签名 |
| :--- | :--- |
| `arctan` | `` |
| `arctan` | `out` |

## arctan2

| 重载变体 | 签名 |
| :--- | :--- |
| `arctan2` | `` |
| `arctan2` | `out` |

## arctan2_

| 重载变体 | 签名 |
| :--- | :--- |
| `arctan2_` | `` |

## arctan_

| 重载变体 | 签名 |
| :--- | :--- |
| `arctan_` | `` |

## arctanh

| 重载变体 | 签名 |
| :--- | :--- |
| `arctanh` | `` |
| `arctanh` | `out` |

## arctanh_

| 重载变体 | 签名 |
| :--- | :--- |
| `arctanh_` | `` |

## argmax

| 重载变体 | 签名 |
| :--- | :--- |
| `argmax` | `` |
| `argmax` | `out` |

## argmin

| 重载变体 | 签名 |
| :--- | :--- |
| `argmin` | `` |
| `argmin` | `out` |

## as_strided

| 重载变体 | 签名 |
| :--- | :--- |
| `as_strided` | `` |

## as_strided_

| 重载变体 | 签名 |
| :--- | :--- |
| `as_strided_` | `` |

## as_strided_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `as_strided_copy` | `` |
| `as_strided_copy` | `out` |

## as_strided_scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `as_strided_scatter` | `` |
| `as_strided_scatter` | `out` |

## asin

| 重载变体 | 签名 |
| :--- | :--- |
| `asin` | `` |
| `asin` | `out` |
| `asin` | `int` |
| `asin` | `float` |
| `asin` | `complex` |
| `asin` | `Scalar` |

## asin_

| 重载变体 | 签名 |
| :--- | :--- |
| `asin_` | `` |

## asinh

| 重载变体 | 签名 |
| :--- | :--- |
| `asinh` | `` |
| `asinh` | `out` |
| `asinh` | `int` |
| `asinh` | `float` |
| `asinh` | `complex` |
| `asinh` | `Scalar` |

## asinh_

| 重载变体 | 签名 |
| :--- | :--- |
| `asinh_` | `` |

## atan

| 重载变体 | 签名 |
| :--- | :--- |
| `atan` | `` |
| `atan` | `out` |
| `atan` | `int` |
| `atan` | `float` |
| `atan` | `complex` |
| `atan` | `Scalar` |

## atan2

| 重载变体 | 签名 |
| :--- | :--- |
| `atan2` | `` |
| `atan2` | `out` |
| `atan2` | `int` |
| `atan2` | `float` |
| `atan2` | `int_float` |
| `atan2` | `float_int` |
| `atan2` | `Scalar_Scalar` |

## atan2_

| 重载变体 | 签名 |
| :--- | :--- |
| `atan2_` | `` |

## atan_

| 重载变体 | 签名 |
| :--- | :--- |
| `atan_` | `` |

## atanh

| 重载变体 | 签名 |
| :--- | :--- |
| `atanh` | `` |
| `atanh` | `out` |
| `atanh` | `int` |
| `atanh` | `float` |
| `atanh` | `complex` |
| `atanh` | `Scalar` |

## atanh_

| 重载变体 | 签名 |
| :--- | :--- |
| `atanh_` | `` |

## avg_pool2d

| 重载变体 | 签名 |
| :--- | :--- |
| `avg_pool2d` | `` |
| `avg_pool2d` | `out` |

## avg_pool2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `avg_pool2d_backward` | `` |
| `avg_pool2d_backward` | `grad_input` |

## avg_pool3d

| 重载变体 | 签名 |
| :--- | :--- |
| `avg_pool3d` | `` |
| `avg_pool3d` | `out` |

## avg_pool3d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `avg_pool3d_backward` | `` |
| `avg_pool3d_backward` | `grad_input` |

## baddbmm

| 重载变体 | 签名 |
| :--- | :--- |
| `baddbmm` | `` |
| `baddbmm` | `out` |
| `baddbmm` | `dtype_out` |
| `baddbmm` | `dtype` |

## baddbmm_

| 重载变体 | 签名 |
| :--- | :--- |
| `baddbmm_` | `` |

## batch_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `batch_norm_backward` | `` |

## bernoulli

| 重载变体 | 签名 |
| :--- | :--- |
| `bernoulli` | `` |
| `bernoulli` | `out` |
| `bernoulli` | `p` |
| `bernoulli` | `Tensor` |
| `bernoulli` | `Tensor_out` |
| `bernoulli` | `float_out` |

## bernoulli_

| 重载变体 | 签名 |
| :--- | :--- |
| `bernoulli_` | `Tensor` |
| `bernoulli_` | `float` |

## binary_cross_entropy

| 重载变体 | 签名 |
| :--- | :--- |
| `binary_cross_entropy` | `` |
| `binary_cross_entropy` | `out` |

## binary_cross_entropy_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `binary_cross_entropy_backward` | `` |
| `binary_cross_entropy_backward` | `grad_input` |

## binary_cross_entropy_with_logits

| 重载变体 | 签名 |
| :--- | :--- |
| `binary_cross_entropy_with_logits` | `` |
| `binary_cross_entropy_with_logits` | `out` |

## bincount

| 重载变体 | 签名 |
| :--- | :--- |
| `bincount` | `` |
| `bincount` | `out` |

## bitwise_and

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_and` | `Tensor` |
| `bitwise_and` | `Scalar` |
| `bitwise_and` | `Scalar_Tensor` |
| `bitwise_and` | `Tensor_out` |
| `bitwise_and` | `Scalar_out` |
| `bitwise_and` | `Scalar_Tensor_out` |

## bitwise_and_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_and_` | `Tensor` |
| `bitwise_and_` | `Scalar` |

## bitwise_left_shift

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_left_shift` | `Tensor` |
| `bitwise_left_shift` | `Tensor_Scalar` |
| `bitwise_left_shift` | `Scalar_Tensor` |
| `bitwise_left_shift` | `Tensor_out` |
| `bitwise_left_shift` | `Tensor_Scalar_out` |
| `bitwise_left_shift` | `Scalar_Tensor_out` |

## bitwise_left_shift_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_left_shift_` | `Tensor_Scalar` |
| `bitwise_left_shift_` | `Tensor` |

## bitwise_not

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_not` | `` |
| `bitwise_not` | `out` |

## bitwise_not_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_not_` | `` |

## bitwise_or

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_or` | `Tensor` |
| `bitwise_or` | `Scalar` |
| `bitwise_or` | `Scalar_Tensor` |
| `bitwise_or` | `Tensor_out` |
| `bitwise_or` | `Scalar_out` |
| `bitwise_or` | `Scalar_Tensor_out` |

## bitwise_or_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_or_` | `Tensor` |
| `bitwise_or_` | `Scalar` |

## bitwise_right_shift

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_right_shift` | `Tensor` |
| `bitwise_right_shift` | `Tensor_Scalar` |
| `bitwise_right_shift` | `Scalar_Tensor` |
| `bitwise_right_shift` | `Tensor_out` |
| `bitwise_right_shift` | `Tensor_Scalar_out` |
| `bitwise_right_shift` | `Scalar_Tensor_out` |

## bitwise_right_shift_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_right_shift_` | `Tensor_Scalar` |
| `bitwise_right_shift_` | `Tensor` |

## bitwise_xor

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_xor` | `Tensor` |
| `bitwise_xor` | `Scalar` |
| `bitwise_xor` | `Scalar_Tensor` |
| `bitwise_xor` | `Tensor_out` |
| `bitwise_xor` | `Scalar_out` |
| `bitwise_xor` | `Scalar_Tensor_out` |

## bitwise_xor_

| 重载变体 | 签名 |
| :--- | :--- |
| `bitwise_xor_` | `Tensor` |
| `bitwise_xor_` | `Scalar` |

## block_diag

| 重载变体 | 签名 |
| :--- | :--- |
| `block_diag` | `` |
| `block_diag` | `out` |

## bmm

| 重载变体 | 签名 |
| :--- | :--- |
| `bmm` | `` |
| `bmm` | `out` |
| `bmm` | `dtype_out` |
| `bmm` | `dtype` |

## broadcast_tensors

| 重载变体 | 签名 |
| :--- | :--- |
| `broadcast_tensors` | `` |

## bucketize

| 重载变体 | 签名 |
| :--- | :--- |
| `bucketize` | `Tensor` |
| `bucketize` | `Scalar` |
| `bucketize` | `Tensor_out` |
| `bucketize` | `Scalar_out` |

## cat

| 重载变体 | 签名 |
| :--- | :--- |
| `cat` | `` |
| `cat` | `names` |
| `cat` | `names_out` |
| `cat` | `out` |

## cauchy

| 重载变体 | 签名 |
| :--- | :--- |
| `cauchy` | `` |
| `cauchy` | `out` |

## cauchy_

| 重载变体 | 签名 |
| :--- | :--- |
| `cauchy_` | `` |

## ceil

| 重载变体 | 签名 |
| :--- | :--- |
| `ceil` | `` |
| `ceil` | `out` |
| `ceil` | `int` |
| `ceil` | `float` |
| `ceil` | `Scalar` |

## ceil_

| 重载变体 | 签名 |
| :--- | :--- |
| `ceil_` | `` |

## celu

| 重载变体 | 签名 |
| :--- | :--- |
| `celu` | `` |
| `celu` | `out` |

## celu_

| 重载变体 | 签名 |
| :--- | :--- |
| `celu_` | `` |

## channel_shuffle

| 重载变体 | 签名 |
| :--- | :--- |
| `channel_shuffle` | `` |
| `channel_shuffle` | `out` |

## cholesky

| 重载变体 | 签名 |
| :--- | :--- |
| `cholesky` | `` |
| `cholesky` | `out` |

## cholesky_inverse

| 重载变体 | 签名 |
| :--- | :--- |
| `cholesky_inverse` | `` |
| `cholesky_inverse` | `out` |

## cholesky_solve

| 重载变体 | 签名 |
| :--- | :--- |
| `cholesky_solve` | `` |
| `cholesky_solve` | `out` |

## clamp

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp` | `` |
| `clamp` | `Tensor` |
| `clamp` | `out` |
| `clamp` | `Tensor_out` |

## clamp_

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp_` | `` |
| `clamp_` | `Tensor` |

## clamp_max

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp_max` | `` |
| `clamp_max` | `Tensor` |
| `clamp_max` | `out` |
| `clamp_max` | `Tensor_out` |

## clamp_max_

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp_max_` | `` |
| `clamp_max_` | `Tensor` |

## clamp_min

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp_min` | `` |
| `clamp_min` | `Tensor` |
| `clamp_min` | `out` |
| `clamp_min` | `Tensor_out` |

## clamp_min_

| 重载变体 | 签名 |
| :--- | :--- |
| `clamp_min_` | `` |
| `clamp_min_` | `Tensor` |

## clip

| 重载变体 | 签名 |
| :--- | :--- |
| `clip` | `` |
| `clip` | `Tensor` |
| `clip` | `out` |
| `clip` | `Tensor_out` |

## clip_

| 重载变体 | 签名 |
| :--- | :--- |
| `clip_` | `` |
| `clip_` | `Tensor` |

## clone

| 重载变体 | 签名 |
| :--- | :--- |
| `clone` | `` |
| `clone` | `out` |

## col2im

| 重载变体 | 签名 |
| :--- | :--- |
| `col2im` | `` |
| `col2im` | `out` |

## complex

| 重载变体 | 签名 |
| :--- | :--- |
| `complex` | `` |
| `complex` | `out` |

## conj

| 重载变体 | 签名 |
| :--- | :--- |
| `conj` | `` |

## conj_physical

| 重载变体 | 签名 |
| :--- | :--- |
| `conj_physical` | `` |
| `conj_physical` | `out` |

## conj_physical_

| 重载变体 | 签名 |
| :--- | :--- |
| `conj_physical_` | `` |

## constant_pad_nd

| 重载变体 | 签名 |
| :--- | :--- |
| `constant_pad_nd` | `` |
| `constant_pad_nd` | `out` |

## conv2d

| 重载变体 | 签名 |
| :--- | :--- |
| `conv2d` | `` |
| `conv2d` | `padding` |

## convolution

| 重载变体 | 签名 |
| :--- | :--- |
| `convolution` | `` |
| `convolution` | `out` |

## convolution_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `convolution_backward` | `` |
| `convolution_backward` | `out` |

## copy

| 重载变体 | 签名 |
| :--- | :--- |
| `copy` | `` |
| `copy` | `out` |
| `copy` | `t` |
| `copy` | `Dict_str` |
| `copy` | `Dict_int` |
| `copy` | `Dict_bool` |
| `copy` | `Dict_float` |
| `copy` | `Dict_complex` |
| `copy` | `Dict_Tensor` |

## copy_

| 重载变体 | 签名 |
| :--- | :--- |
| `copy_` | `` |
| `copy_` | `Tensor` |
| `copy_` | `int` |
| `copy_` | `float` |

## copysign

| 重载变体 | 签名 |
| :--- | :--- |
| `copysign` | `Tensor` |
| `copysign` | `Scalar` |
| `copysign` | `out` |
| `copysign` | `Scalar_out` |
| `copysign` | `int` |
| `copysign` | `float` |
| `copysign` | `int_float` |
| `copysign` | `float_int` |
| `copysign` | `` |

## copysign_

| 重载变体 | 签名 |
| :--- | :--- |
| `copysign_` | `Tensor` |
| `copysign_` | `Scalar` |

## cos

| 重载变体 | 签名 |
| :--- | :--- |
| `cos` | `` |
| `cos` | `out` |
| `cos` | `int` |
| `cos` | `float` |
| `cos` | `complex` |
| `cos` | `Scalar` |

## cos_

| 重载变体 | 签名 |
| :--- | :--- |
| `cos_` | `` |

## cosh

| 重载变体 | 签名 |
| :--- | :--- |
| `cosh` | `` |
| `cosh` | `out` |
| `cosh` | `int` |
| `cosh` | `float` |
| `cosh` | `complex` |
| `cosh` | `Scalar` |

## cosh_

| 重载变体 | 签名 |
| :--- | :--- |
| `cosh_` | `` |

## count_nonzero

| 重载变体 | 签名 |
| :--- | :--- |
| `count_nonzero` | `dim_IntList` |
| `count_nonzero` | `dim_IntList_out` |
| `count_nonzero` | `` |
| `count_nonzero` | `out` |

## cudnn_batch_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `cudnn_batch_norm` | `` |
| `cudnn_batch_norm` | `out` |

## cudnn_batch_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `cudnn_batch_norm_backward` | `` |
| `cudnn_batch_norm_backward` | `out` |

## cummax

| 重载变体 | 签名 |
| :--- | :--- |
| `cummax` | `` |
| `cummax` | `dimname` |
| `cummax` | `dimname_out` |
| `cummax` | `out` |

## cummin

| 重载变体 | 签名 |
| :--- | :--- |
| `cummin` | `` |
| `cummin` | `dimname` |
| `cummin` | `dimname_out` |
| `cummin` | `out` |

## cumprod

| 重载变体 | 签名 |
| :--- | :--- |
| `cumprod` | `` |
| `cumprod` | `dimname` |
| `cumprod` | `dimname_out` |
| `cumprod` | `out` |

## cumprod_

| 重载变体 | 签名 |
| :--- | :--- |
| `cumprod_` | `` |
| `cumprod_` | `dimname` |

## cumsum

| 重载变体 | 签名 |
| :--- | :--- |
| `cumsum` | `` |
| `cumsum` | `dimname` |
| `cumsum` | `dimname_out` |
| `cumsum` | `out` |

## cumsum_

| 重载变体 | 签名 |
| :--- | :--- |
| `cumsum_` | `` |
| `cumsum_` | `dimname` |

## deg2rad

| 重载变体 | 签名 |
| :--- | :--- |
| `deg2rad` | `` |
| `deg2rad` | `out` |

## deg2rad_

| 重载变体 | 签名 |
| :--- | :--- |
| `deg2rad_` | `` |

## dense_dim

| 重载变体 | 签名 |
| :--- | :--- |
| `dense_dim` | `` |

## detach

| 重载变体 | 签名 |
| :--- | :--- |
| `detach` | `` |

## diag

| 重载变体 | 签名 |
| :--- | :--- |
| `diag` | `` |
| `diag` | `out` |

## diag_embed

| 重载变体 | 签名 |
| :--- | :--- |
| `diag_embed` | `` |
| `diag_embed` | `out` |

## diagonal

| 重载变体 | 签名 |
| :--- | :--- |
| `diagonal` | `` |
| `diagonal` | `Dimname` |

## diagonal_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `diagonal_backward` | `` |
| `diagonal_backward` | `out` |

## diagonal_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `diagonal_copy` | `` |
| `diagonal_copy` | `out` |

## diagonal_scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `diagonal_scatter` | `` |
| `diagonal_scatter` | `out` |

## digamma

| 重载变体 | 签名 |
| :--- | :--- |
| `digamma` | `` |
| `digamma` | `out` |

## digamma_

| 重载变体 | 签名 |
| :--- | :--- |
| `digamma_` | `` |

## dim

| 重载变体 | 签名 |
| :--- | :--- |
| `dim` | `` |

## dist

| 重载变体 | 签名 |
| :--- | :--- |
| `dist` | `` |
| `dist` | `out` |

## div

| 重载变体 | 签名 |
| :--- | :--- |
| `div` | `Tensor` |
| `div` | `Scalar` |
| `div` | `Tensor_mode` |
| `div` | `Scalar_mode` |
| `div` | `out` |
| `div` | `out_mode` |
| `div` | `Scalar_out` |
| `div` | `Scalar_mode_out` |
| `div` | `int` |
| `div` | `complex` |
| `div` | `float` |
| `div` | `` |

## div_

| 重载变体 | 签名 |
| :--- | :--- |
| `div_` | `Tensor` |
| `div_` | `Tensor_mode` |
| `div_` | `Scalar` |
| `div_` | `Scalar_mode` |

## divide

| 重载变体 | 签名 |
| :--- | :--- |
| `divide` | `Tensor` |
| `divide` | `Scalar` |
| `divide` | `Tensor_mode` |
| `divide` | `Scalar_mode` |
| `divide` | `out` |
| `divide` | `out_mode` |

## divide_

| 重载变体 | 签名 |
| :--- | :--- |
| `divide_` | `Tensor` |
| `divide_` | `Tensor_mode` |
| `divide_` | `Scalar_mode` |
| `divide_` | `Scalar` |

## dot

| 重载变体 | 签名 |
| :--- | :--- |
| `dot` | `` |
| `dot` | `out` |

## dropout

| 重载变体 | 签名 |
| :--- | :--- |
| `dropout` | `` |

## elu

| 重载变体 | 签名 |
| :--- | :--- |
| `elu` | `` |
| `elu` | `out` |

## elu_

| 重载变体 | 签名 |
| :--- | :--- |
| `elu_` | `` |

## elu_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `elu_backward` | `` |
| `elu_backward` | `grad_input` |

## embedding

| 重载变体 | 签名 |
| :--- | :--- |
| `embedding` | `` |
| `embedding` | `out` |

## embedding_dense_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `embedding_dense_backward` | `` |
| `embedding_dense_backward` | `out` |

## empty

| 重载变体 | 签名 |
| :--- | :--- |
| `empty` | `memory_format` |
| `empty` | `out` |
| `empty` | `names` |
| `empty` | `names_out` |

## empty_like

| 重载变体 | 签名 |
| :--- | :--- |
| `empty_like` | `` |
| `empty_like` | `out` |

## empty_permuted

| 重载变体 | 签名 |
| :--- | :--- |
| `empty_permuted` | `` |
| `empty_permuted` | `out` |

## empty_strided

| 重载变体 | 签名 |
| :--- | :--- |
| `empty_strided` | `` |
| `empty_strided` | `out` |

## eq

| 重载变体 | 签名 |
| :--- | :--- |
| `eq` | `Tensor` |
| `eq` | `Scalar` |
| `eq` | `Scalar_out` |
| `eq` | `Tensor_out` |
| `eq` | `int_list` |
| `eq` | `device` |
| `eq` | `bool` |
| `eq` | `enum` |
| `eq` | `int` |
| `eq` | `complex` |
| `eq` | `float` |
| `eq` | `int_float` |
| `eq` | `float_int` |
| `eq` | `float_complex` |
| `eq` | `complex_float` |
| `eq` | `` |
| `eq` | `str` |
| `eq` | `float_list` |
| `eq` | `Tensor_list` |
| `eq` | `bool_list` |
| `eq` | `str_list` |

## eq_

| 重载变体 | 签名 |
| :--- | :--- |
| `eq_` | `Scalar` |
| `eq_` | `Tensor` |

## erf

| 重载变体 | 签名 |
| :--- | :--- |
| `erf` | `` |
| `erf` | `out` |
| `erf` | `int` |
| `erf` | `float` |
| `erf` | `Scalar` |

## erf_

| 重载变体 | 签名 |
| :--- | :--- |
| `erf_` | `` |

## erfc

| 重载变体 | 签名 |
| :--- | :--- |
| `erfc` | `` |
| `erfc` | `out` |
| `erfc` | `int` |
| `erfc` | `float` |
| `erfc` | `Scalar` |

## erfc_

| 重载变体 | 签名 |
| :--- | :--- |
| `erfc_` | `` |

## erfinv

| 重载变体 | 签名 |
| :--- | :--- |
| `erfinv` | `` |
| `erfinv` | `out` |

## erfinv_

| 重载变体 | 签名 |
| :--- | :--- |
| `erfinv_` | `` |

## exp

| 重载变体 | 签名 |
| :--- | :--- |
| `exp` | `` |
| `exp` | `out` |
| `exp` | `int` |
| `exp` | `float` |
| `exp` | `complex` |
| `exp` | `Scalar` |

## exp2

| 重载变体 | 签名 |
| :--- | :--- |
| `exp2` | `` |
| `exp2` | `out` |

## exp2_

| 重载变体 | 签名 |
| :--- | :--- |
| `exp2_` | `` |

## exp_

| 重载变体 | 签名 |
| :--- | :--- |
| `exp_` | `` |

## expand

| 重载变体 | 签名 |
| :--- | :--- |
| `expand` | `` |

## expand_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `expand_copy` | `` |
| `expand_copy` | `out` |

## expm1

| 重载变体 | 签名 |
| :--- | :--- |
| `expm1` | `` |
| `expm1` | `out` |
| `expm1` | `int` |
| `expm1` | `float` |
| `expm1` | `Scalar` |

## expm1_

| 重载变体 | 签名 |
| :--- | :--- |
| `expm1_` | `` |

## exponential

| 重载变体 | 签名 |
| :--- | :--- |
| `exponential` | `` |
| `exponential` | `out` |

## exponential_

| 重载变体 | 签名 |
| :--- | :--- |
| `exponential_` | `` |

## eye

| 重载变体 | 签名 |
| :--- | :--- |
| `eye` | `` |
| `eye` | `m` |
| `eye` | `out` |
| `eye` | `m_out` |

## fft_fft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_fft` | `` |
| `fft_fft` | `out` |

## fft_fft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_fft2` | `` |
| `fft_fft2` | `out` |

## fft_fftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_fftn` | `` |
| `fft_fftn` | `out` |

## fft_fftshift

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_fftshift` | `` |

## fft_hfft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_hfft` | `` |
| `fft_hfft` | `out` |

## fft_hfft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_hfft2` | `` |
| `fft_hfft2` | `out` |

## fft_hfftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_hfftn` | `` |
| `fft_hfftn` | `out` |

## fft_ifft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ifft` | `` |
| `fft_ifft` | `out` |

## fft_ifft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ifft2` | `` |
| `fft_ifft2` | `out` |

## fft_ifftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ifftn` | `` |
| `fft_ifftn` | `out` |

## fft_ifftshift

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ifftshift` | `` |

## fft_ihfft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ihfft` | `` |
| `fft_ihfft` | `out` |

## fft_ihfft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ihfft2` | `` |
| `fft_ihfft2` | `out` |

## fft_ihfftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_ihfftn` | `` |
| `fft_ihfftn` | `out` |

## fft_irfft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_irfft` | `` |
| `fft_irfft` | `out` |

## fft_irfft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_irfft2` | `` |
| `fft_irfft2` | `out` |

## fft_irfftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_irfftn` | `` |
| `fft_irfftn` | `out` |

## fft_rfft

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_rfft` | `` |
| `fft_rfft` | `out` |

## fft_rfft2

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_rfft2` | `` |
| `fft_rfft2` | `out` |

## fft_rfftn

| 重载变体 | 签名 |
| :--- | :--- |
| `fft_rfftn` | `` |
| `fft_rfftn` | `out` |

## fill

| 重载变体 | 签名 |
| :--- | :--- |
| `fill` | `Scalar` |
| `fill` | `Scalar_out` |
| `fill` | `Tensor` |
| `fill` | `Tensor_out` |

## fill_

| 重载变体 | 签名 |
| :--- | :--- |
| `fill_` | `Scalar` |
| `fill_` | `Tensor` |

## fix

| 重载变体 | 签名 |
| :--- | :--- |
| `fix` | `` |
| `fix` | `out` |

## fix_

| 重载变体 | 签名 |
| :--- | :--- |
| `fix_` | `` |

## flip

| 重载变体 | 签名 |
| :--- | :--- |
| `flip` | `` |
| `flip` | `out` |

## float_power_

| 重载变体 | 签名 |
| :--- | :--- |
| `float_power_` | `Tensor` |
| `float_power_` | `Scalar` |

## floor

| 重载变体 | 签名 |
| :--- | :--- |
| `floor` | `` |
| `floor` | `out` |
| `floor` | `int` |
| `floor` | `float` |
| `floor` | `Scalar` |

## floor_

| 重载变体 | 签名 |
| :--- | :--- |
| `floor_` | `` |

## floor_divide

| 重载变体 | 签名 |
| :--- | :--- |
| `floor_divide` | `` |
| `floor_divide` | `Scalar` |
| `floor_divide` | `out` |
| `floor_divide` | `Scalar_out` |

## floor_divide_

| 重载变体 | 签名 |
| :--- | :--- |
| `floor_divide_` | `Scalar` |
| `floor_divide_` | `Tensor` |

## fmax

| 重载变体 | 签名 |
| :--- | :--- |
| `fmax` | `` |
| `fmax` | `out` |

## fmin

| 重载变体 | 签名 |
| :--- | :--- |
| `fmin` | `` |
| `fmin` | `out` |

## fmod

| 重载变体 | 签名 |
| :--- | :--- |
| `fmod` | `Tensor` |
| `fmod` | `Scalar` |
| `fmod` | `Tensor_out` |
| `fmod` | `Scalar_out` |
| `fmod` | `int` |
| `fmod` | `float` |
| `fmod` | `int_float` |
| `fmod` | `float_int` |
| `fmod` | `` |

## fmod_

| 重载变体 | 签名 |
| :--- | :--- |
| `fmod_` | `Tensor` |
| `fmod_` | `Scalar` |

## frac

| 重载变体 | 签名 |
| :--- | :--- |
| `frac` | `` |
| `frac` | `out` |

## frac_

| 重载变体 | 签名 |
| :--- | :--- |
| `frac_` | `` |

## fractional_max_pool2d

| 重载变体 | 签名 |
| :--- | :--- |
| `fractional_max_pool2d` | `` |
| `fractional_max_pool2d` | `output` |

## frexp

| 重载变体 | 签名 |
| :--- | :--- |
| `frexp` | `Tensor` |
| `frexp` | `Tensor_out` |
| `frexp` | `` |

## full

| 重载变体 | 签名 |
| :--- | :--- |
| `full` | `names` |
| `full` | `` |
| `full` | `names_out` |
| `full` | `out` |

## full_like

| 重载变体 | 签名 |
| :--- | :--- |
| `full_like` | `` |
| `full_like` | `out` |

## gather

| 重载变体 | 签名 |
| :--- | :--- |
| `gather` | `` |
| `gather` | `out` |
| `gather` | `dimname` |
| `gather` | `dimname_out` |

## gcd

| 重载变体 | 签名 |
| :--- | :--- |
| `gcd` | `` |
| `gcd` | `out` |
| `gcd` | `int` |

## gcd_

| 重载变体 | 签名 |
| :--- | :--- |
| `gcd_` | `` |

## ge

| 重载变体 | 签名 |
| :--- | :--- |
| `ge` | `Tensor` |
| `ge` | `Scalar` |
| `ge` | `Scalar_out` |
| `ge` | `Tensor_out` |
| `ge` | `int` |
| `ge` | `float` |
| `ge` | `int_float` |
| `ge` | `float_int` |
| `ge` | `` |
| `ge` | `str` |

## ge_

| 重载变体 | 签名 |
| :--- | :--- |
| `ge_` | `Scalar` |
| `ge_` | `Tensor` |

## gelu

| 重载变体 | 签名 |
| :--- | :--- |
| `gelu` | `` |
| `gelu` | `out` |

## gelu_

| 重载变体 | 签名 |
| :--- | :--- |
| `gelu_` | `` |

## gelu_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `gelu_backward` | `` |
| `gelu_backward` | `grad_input` |

## geometric

| 重载变体 | 签名 |
| :--- | :--- |
| `geometric` | `` |
| `geometric` | `out` |

## geometric_

| 重载变体 | 签名 |
| :--- | :--- |
| `geometric_` | `` |

## glu

| 重载变体 | 签名 |
| :--- | :--- |
| `glu` | `` |
| `glu` | `out` |

## glu_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `glu_backward` | `` |
| `glu_backward` | `grad_input` |

## greater

| 重载变体 | 签名 |
| :--- | :--- |
| `greater` | `Tensor` |
| `greater` | `Scalar` |
| `greater` | `Scalar_out` |
| `greater` | `Tensor_out` |

## greater_

| 重载变体 | 签名 |
| :--- | :--- |
| `greater_` | `Scalar` |
| `greater_` | `Tensor` |

## greater_equal

| 重载变体 | 签名 |
| :--- | :--- |
| `greater_equal` | `Tensor` |
| `greater_equal` | `Scalar` |
| `greater_equal` | `Scalar_out` |
| `greater_equal` | `Tensor_out` |

## greater_equal_

| 重载变体 | 签名 |
| :--- | :--- |
| `greater_equal_` | `Scalar` |
| `greater_equal_` | `Tensor` |

## grid_sampler_2d

| 重载变体 | 签名 |
| :--- | :--- |
| `grid_sampler_2d` | `` |
| `grid_sampler_2d` | `out` |

## grid_sampler_2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `grid_sampler_2d_backward` | `` |
| `grid_sampler_2d_backward` | `out` |

## grid_sampler_3d

| 重载变体 | 签名 |
| :--- | :--- |
| `grid_sampler_3d` | `` |
| `grid_sampler_3d` | `out` |

## grid_sampler_3d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `grid_sampler_3d_backward` | `` |
| `grid_sampler_3d_backward` | `out` |

## gru

| 重载变体 | 签名 |
| :--- | :--- |
| `gru` | `input` |
| `gru` | `data` |

## gt

| 重载变体 | 签名 |
| :--- | :--- |
| `gt` | `Tensor` |
| `gt` | `Scalar` |
| `gt` | `Scalar_out` |
| `gt` | `Tensor_out` |
| `gt` | `int` |
| `gt` | `float` |
| `gt` | `int_float` |
| `gt` | `float_int` |
| `gt` | `` |
| `gt` | `str` |

## gt_

| 重载变体 | 签名 |
| :--- | :--- |
| `gt_` | `Scalar` |
| `gt_` | `Tensor` |

## hardshrink

| 重载变体 | 签名 |
| :--- | :--- |
| `hardshrink` | `` |
| `hardshrink` | `out` |

## hardsigmoid

| 重载变体 | 签名 |
| :--- | :--- |
| `hardsigmoid` | `` |
| `hardsigmoid` | `out` |

## hardsigmoid_

| 重载变体 | 签名 |
| :--- | :--- |
| `hardsigmoid_` | `` |

## hardsigmoid_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `hardsigmoid_backward` | `` |
| `hardsigmoid_backward` | `grad_input` |

## hardswish

| 重载变体 | 签名 |
| :--- | :--- |
| `hardswish` | `` |
| `hardswish` | `out` |

## hardswish_

| 重载变体 | 签名 |
| :--- | :--- |
| `hardswish_` | `` |

## hardswish_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `hardswish_backward` | `` |
| `hardswish_backward` | `out` |

## hardtanh

| 重载变体 | 签名 |
| :--- | :--- |
| `hardtanh` | `` |
| `hardtanh` | `out` |

## hardtanh_

| 重载变体 | 签名 |
| :--- | :--- |
| `hardtanh_` | `` |

## hardtanh_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `hardtanh_backward` | `` |
| `hardtanh_backward` | `grad_input` |

## heaviside

| 重载变体 | 签名 |
| :--- | :--- |
| `heaviside` | `` |
| `heaviside` | `out` |

## heaviside_

| 重载变体 | 签名 |
| :--- | :--- |
| `heaviside_` | `` |

## hinge_embedding_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `hinge_embedding_loss` | `` |

## histc

| 重载变体 | 签名 |
| :--- | :--- |
| `histc` | `` |
| `histc` | `out` |

## huber_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `huber_loss` | `` |
| `huber_loss` | `out` |

## huber_loss_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `huber_loss_backward` | `out` |
| `huber_loss_backward` | `` |

## hypot

| 重载变体 | 签名 |
| :--- | :--- |
| `hypot` | `` |
| `hypot` | `out` |

## hypot_

| 重载变体 | 签名 |
| :--- | :--- |
| `hypot_` | `` |

## i0

| 重载变体 | 签名 |
| :--- | :--- |
| `i0` | `` |
| `i0` | `out` |

## i0_

| 重载变体 | 签名 |
| :--- | :--- |
| `i0_` | `` |

## igamma

| 重载变体 | 签名 |
| :--- | :--- |
| `igamma` | `` |
| `igamma` | `out` |

## igamma_

| 重载变体 | 签名 |
| :--- | :--- |
| `igamma_` | `` |

## igammac

| 重载变体 | 签名 |
| :--- | :--- |
| `igammac` | `` |
| `igammac` | `out` |

## igammac_

| 重载变体 | 签名 |
| :--- | :--- |
| `igammac_` | `` |

## im2col

| 重载变体 | 签名 |
| :--- | :--- |
| `im2col` | `` |
| `im2col` | `out` |

## imag

| 重载变体 | 签名 |
| :--- | :--- |
| `imag` | `` |

## index

| 重载变体 | 签名 |
| :--- | :--- |
| `index` | `Tensor` |
| `index` | `Tensor_out` |
| `index` | `Tensor_hacked_twin` |
| `index` | `str` |
| `index` | `list_int` |
| `index` | `list_float` |
| `index` | `list_bool` |
| `index` | `list_Tensor` |
| `index` | `list_str` |

## index_add

| 重载变体 | 签名 |
| :--- | :--- |
| `index_add` | `` |
| `index_add` | `out` |
| `index_add` | `dimname` |

## index_add_

| 重载变体 | 签名 |
| :--- | :--- |
| `index_add_` | `` |

## index_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `index_copy` | `` |
| `index_copy` | `dimname` |
| `index_copy` | `out` |

## index_copy_

| 重载变体 | 签名 |
| :--- | :--- |
| `index_copy_` | `` |
| `index_copy_` | `dimname` |

## index_fill

| 重载变体 | 签名 |
| :--- | :--- |
| `index_fill` | `int_Tensor` |
| `index_fill` | `int_Scalar` |
| `index_fill` | `Dimname_Scalar` |
| `index_fill` | `Dimname_Tensor` |
| `index_fill` | `int_Scalar_out` |
| `index_fill` | `int_Tensor_out` |

## index_fill_

| 重载变体 | 签名 |
| :--- | :--- |
| `index_fill_` | `int_Tensor` |
| `index_fill_` | `int_Scalar` |
| `index_fill_` | `Dimname_Scalar` |
| `index_fill_` | `Dimname_Tensor` |

## index_put

| 重载变体 | 签名 |
| :--- | :--- |
| `index_put` | `` |
| `index_put` | `out` |
| `index_put` | `hacked_twin` |

## index_put_

| 重载变体 | 签名 |
| :--- | :--- |
| `index_put_` | `` |
| `index_put_` | `hacked_twin` |

## index_reduce

| 重载变体 | 签名 |
| :--- | :--- |
| `index_reduce` | `` |
| `index_reduce` | `out` |

## index_reduce_

| 重载变体 | 签名 |
| :--- | :--- |
| `index_reduce_` | `` |

## index_select

| 重载变体 | 签名 |
| :--- | :--- |
| `index_select` | `` |
| `index_select` | `out` |
| `index_select` | `dimname` |
| `index_select` | `dimname_out` |

## is_coalesced

| 重载变体 | 签名 |
| :--- | :--- |
| `is_coalesced` | `` |

## is_complex

| 重载变体 | 签名 |
| :--- | :--- |
| `is_complex` | `` |

## is_contiguous

| 重载变体 | 签名 |
| :--- | :--- |
| `is_contiguous` | `` |
| `is_contiguous` | `memory_format` |

## is_non_overlapping_and_dense

| 重载变体 | 签名 |
| :--- | :--- |
| `is_non_overlapping_and_dense` | `` |

## is_pinned

| 重载变体 | 签名 |
| :--- | :--- |
| `is_pinned` | `` |

## is_same_size

| 重载变体 | 签名 |
| :--- | :--- |
| `is_same_size` | `` |

## is_strides_like_format

| 重载变体 | 签名 |
| :--- | :--- |
| `is_strides_like_format` | `` |

## isfinite

| 重载变体 | 签名 |
| :--- | :--- |
| `isfinite` | `` |
| `isfinite` | `float` |
| `isfinite` | `complex` |

## isin

| 重载变体 | 签名 |
| :--- | :--- |
| `isin` | `Tensor_Tensor` |
| `isin` | `Tensor_Tensor_out` |
| `isin` | `Tensor_Scalar` |
| `isin` | `Tensor_Scalar_out` |
| `isin` | `Scalar_Tensor` |
| `isin` | `Scalar_Tensor_out` |

## isinf

| 重载变体 | 签名 |
| :--- | :--- |
| `isinf` | `` |
| `isinf` | `out` |
| `isinf` | `float` |
| `isinf` | `complex` |

## isnan

| 重载变体 | 签名 |
| :--- | :--- |
| `isnan` | `` |
| `isnan` | `out` |
| `isnan` | `float` |
| `isnan` | `complex` |

## isneginf

| 重载变体 | 签名 |
| :--- | :--- |
| `isneginf` | `` |
| `isneginf` | `out` |

## isposinf

| 重载变体 | 签名 |
| :--- | :--- |
| `isposinf` | `` |
| `isposinf` | `out` |

## istft

| 重载变体 | 签名 |
| :--- | :--- |
| `istft` | `` |

## item

| 重载变体 | 签名 |
| :--- | :--- |
| `item` | `` |

## kthvalue

| 重载变体 | 签名 |
| :--- | :--- |
| `kthvalue` | `` |
| `kthvalue` | `dimname` |
| `kthvalue` | `dimname_out` |
| `kthvalue` | `values` |

## lcm

| 重载变体 | 签名 |
| :--- | :--- |
| `lcm` | `` |
| `lcm` | `out` |

## lcm_

| 重载变体 | 签名 |
| :--- | :--- |
| `lcm_` | `` |

## ldexp

| 重载变体 | 签名 |
| :--- | :--- |
| `ldexp` | `Tensor` |
| `ldexp` | `out` |
| `ldexp` | `` |

## ldexp_

| 重载变体 | 签名 |
| :--- | :--- |
| `ldexp_` | `` |

## le

| 重载变体 | 签名 |
| :--- | :--- |
| `le` | `Tensor` |
| `le` | `Scalar` |
| `le` | `Scalar_out` |
| `le` | `Tensor_out` |
| `le` | `int` |
| `le` | `float` |
| `le` | `int_float` |
| `le` | `float_int` |
| `le` | `` |
| `le` | `str` |

## le_

| 重载变体 | 签名 |
| :--- | :--- |
| `le_` | `Scalar` |
| `le_` | `Tensor` |

## leaky_relu

| 重载变体 | 签名 |
| :--- | :--- |
| `leaky_relu` | `` |
| `leaky_relu` | `out` |

## leaky_relu_

| 重载变体 | 签名 |
| :--- | :--- |
| `leaky_relu_` | `` |

## leaky_relu_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `leaky_relu_backward` | `` |
| `leaky_relu_backward` | `grad_input` |

## lerp

| 重载变体 | 签名 |
| :--- | :--- |
| `lerp` | `Scalar` |
| `lerp` | `Tensor` |
| `lerp` | `Scalar_out` |
| `lerp` | `Tensor_out` |

## lerp_

| 重载变体 | 签名 |
| :--- | :--- |
| `lerp_` | `Scalar` |
| `lerp_` | `Tensor` |

## less

| 重载变体 | 签名 |
| :--- | :--- |
| `less` | `Tensor` |
| `less` | `Scalar` |
| `less` | `Scalar_out` |
| `less` | `Tensor_out` |

## less_

| 重载变体 | 签名 |
| :--- | :--- |
| `less_` | `Scalar` |
| `less_` | `Tensor` |

## less_equal

| 重载变体 | 签名 |
| :--- | :--- |
| `less_equal` | `Tensor` |
| `less_equal` | `Scalar` |
| `less_equal` | `Scalar_out` |
| `less_equal` | `Tensor_out` |

## less_equal_

| 重载变体 | 签名 |
| :--- | :--- |
| `less_equal_` | `Scalar` |
| `less_equal_` | `Tensor` |

## lgamma

| 重载变体 | 签名 |
| :--- | :--- |
| `lgamma` | `` |
| `lgamma` | `out` |
| `lgamma` | `int` |
| `lgamma` | `float` |
| `lgamma` | `Scalar` |

## lgamma_

| 重载变体 | 签名 |
| :--- | :--- |
| `lgamma_` | `` |

## lift

| 重载变体 | 签名 |
| :--- | :--- |
| `lift` | `` |
| `lift` | `out` |

## lift_fresh

| 重载变体 | 签名 |
| :--- | :--- |
| `lift_fresh` | `` |

## lift_fresh_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `lift_fresh_copy` | `` |
| `lift_fresh_copy` | `out` |

## linalg_cholesky_ex

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_cholesky_ex` | `` |
| `linalg_cholesky_ex` | `L` |

## linalg_cross

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_cross` | `` |
| `linalg_cross` | `out` |

## linalg_eig

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_eig` | `` |
| `linalg_eig` | `out` |

## linalg_eigvals

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_eigvals` | `` |
| `linalg_eigvals` | `out` |

## linalg_householder_product

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_householder_product` | `` |
| `linalg_householder_product` | `out` |

## linalg_inv_ex

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_inv_ex` | `` |
| `linalg_inv_ex` | `inverse` |

## linalg_ldl_factor_ex

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_ldl_factor_ex` | `` |
| `linalg_ldl_factor_ex` | `out` |

## linalg_ldl_solve

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_ldl_solve` | `` |
| `linalg_ldl_solve` | `out` |

## linalg_lu

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_lu` | `` |
| `linalg_lu` | `out` |

## linalg_lu_factor_ex

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_lu_factor_ex` | `` |
| `linalg_lu_factor_ex` | `out` |

## linalg_lu_solve

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_lu_solve` | `` |
| `linalg_lu_solve` | `out` |

## linalg_matrix_exp

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_matrix_exp` | `` |
| `linalg_matrix_exp` | `out` |

## linalg_qr

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_qr` | `` |
| `linalg_qr` | `out` |

## linalg_solve_triangular

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_solve_triangular` | `` |
| `linalg_solve_triangular` | `out` |

## linalg_vector_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `linalg_vector_norm` | `` |
| `linalg_vector_norm` | `out` |

## linear

| 重载变体 | 签名 |
| :--- | :--- |
| `linear` | `` |
| `linear` | `out` |

## linear_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `linear_backward` | `out` |
| `linear_backward` | `` |

## linspace

| 重载变体 | 签名 |
| :--- | :--- |
| `linspace` | `Tensor_Tensor` |
| `linspace` | `Tensor_Scalar` |
| `linspace` | `Scalar_Tensor` |
| `linspace` | `` |
| `linspace` | `out` |
| `linspace` | `Tensor_Tensor_out` |
| `linspace` | `Tensor_Scalar_out` |
| `linspace` | `Scalar_Tensor_out` |

## log

| 重载变体 | 签名 |
| :--- | :--- |
| `log` | `` |
| `log` | `out` |
| `log` | `int` |
| `log` | `float` |
| `log` | `complex` |
| `log` | `Scalar` |
| `log` | `int_int` |
| `log` | `float_float` |
| `log` | `complex_complex` |
| `log` | `int_float` |
| `log` | `float_int` |
| `log` | `int_complex` |
| `log` | `complex_int` |
| `log` | `float_complex` |
| `log` | `complex_float` |
| `log` | `Scalar_Scalar` |

## log10

| 重载变体 | 签名 |
| :--- | :--- |
| `log10` | `` |
| `log10` | `out` |
| `log10` | `int` |
| `log10` | `float` |
| `log10` | `complex` |
| `log10` | `Scalar` |

## log10_

| 重载变体 | 签名 |
| :--- | :--- |
| `log10_` | `` |

## log1p

| 重载变体 | 签名 |
| :--- | :--- |
| `log1p` | `` |
| `log1p` | `out` |
| `log1p` | `int` |
| `log1p` | `float` |
| `log1p` | `Scalar` |

## log1p_

| 重载变体 | 签名 |
| :--- | :--- |
| `log1p_` | `` |

## log2

| 重载变体 | 签名 |
| :--- | :--- |
| `log2` | `` |
| `log2` | `out` |

## log2_

| 重载变体 | 签名 |
| :--- | :--- |
| `log2_` | `` |

## log_

| 重载变体 | 签名 |
| :--- | :--- |
| `log_` | `` |

## log_normal

| 重载变体 | 签名 |
| :--- | :--- |
| `log_normal` | `` |
| `log_normal` | `out` |

## log_normal_

| 重载变体 | 签名 |
| :--- | :--- |
| `log_normal_` | `` |

## log_sigmoid_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `log_sigmoid_backward` | `` |
| `log_sigmoid_backward` | `grad_input` |

## log_sigmoid_forward

| 重载变体 | 签名 |
| :--- | :--- |
| `log_sigmoid_forward` | `` |
| `log_sigmoid_forward` | `output` |

## logaddexp

| 重载变体 | 签名 |
| :--- | :--- |
| `logaddexp` | `` |
| `logaddexp` | `out` |

## logaddexp2

| 重载变体 | 签名 |
| :--- | :--- |
| `logaddexp2` | `` |
| `logaddexp2` | `out` |

## logcumsumexp

| 重载变体 | 签名 |
| :--- | :--- |
| `logcumsumexp` | `` |
| `logcumsumexp` | `dimname` |
| `logcumsumexp` | `dimname_out` |
| `logcumsumexp` | `out` |

## logical_and

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_and` | `` |
| `logical_and` | `out` |

## logical_and_

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_and_` | `` |

## logical_not

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_not` | `` |
| `logical_not` | `out` |

## logical_not_

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_not_` | `` |

## logical_or

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_or` | `` |
| `logical_or` | `out` |

## logical_or_

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_or_` | `` |

## logical_xor

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_xor` | `` |
| `logical_xor` | `out` |

## logical_xor_

| 重载变体 | 签名 |
| :--- | :--- |
| `logical_xor_` | `` |

## logit

| 重载变体 | 签名 |
| :--- | :--- |
| `logit` | `` |
| `logit` | `out` |

## logit_

| 重载变体 | 签名 |
| :--- | :--- |
| `logit_` | `` |

## logit_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `logit_backward` | `` |
| `logit_backward` | `grad_input` |

## logspace

| 重载变体 | 签名 |
| :--- | :--- |
| `logspace` | `Tensor_Tensor` |
| `logspace` | `Tensor_Scalar` |
| `logspace` | `Scalar_Tensor` |
| `logspace` | `` |
| `logspace` | `out` |
| `logspace` | `Tensor_Tensor_out` |
| `logspace` | `Tensor_Scalar_out` |
| `logspace` | `Scalar_Tensor_out` |

## logsumexp

| 重载变体 | 签名 |
| :--- | :--- |
| `logsumexp` | `` |
| `logsumexp` | `names` |
| `logsumexp` | `names_out` |
| `logsumexp` | `out` |

## lstm

| 重载变体 | 签名 |
| :--- | :--- |
| `lstm` | `input` |
| `lstm` | `data` |

## lt

| 重载变体 | 签名 |
| :--- | :--- |
| `lt` | `Tensor` |
| `lt` | `Scalar` |
| `lt` | `Scalar_out` |
| `lt` | `Tensor_out` |
| `lt` | `int` |
| `lt` | `float` |
| `lt` | `int_float` |
| `lt` | `float_int` |
| `lt` | `` |
| `lt` | `str` |

## lt_

| 重载变体 | 签名 |
| :--- | :--- |
| `lt_` | `Scalar` |
| `lt_` | `Tensor` |

## lu_unpack

| 重载变体 | 签名 |
| :--- | :--- |
| `lu_unpack` | `` |
| `lu_unpack` | `out` |

## margin_ranking_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `margin_ranking_loss` | `` |

## masked_fill

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_fill` | `Scalar` |
| `masked_fill` | `Tensor` |
| `masked_fill` | `Scalar_out` |
| `masked_fill` | `Tensor_out` |

## masked_fill_

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_fill_` | `Scalar` |
| `masked_fill_` | `Tensor` |

## masked_scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_scatter` | `` |
| `masked_scatter` | `out` |

## masked_scatter_

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_scatter_` | `` |

## masked_scatter_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_scatter_backward` | `` |

## masked_select

| 重载变体 | 签名 |
| :--- | :--- |
| `masked_select` | `` |
| `masked_select` | `out` |

## matmul

| 重载变体 | 签名 |
| :--- | :--- |
| `matmul` | `` |
| `matmul` | `out` |

## max

| 重载变体 | 签名 |
| :--- | :--- |
| `max` | `other` |
| `max` | `` |
| `max` | `dim` |
| `max` | `dim_max` |
| `max` | `names_dim` |
| `max` | `names_dim_max` |
| `max` | `unary_out` |
| `max` | `out` |

## max_pool2d_with_indices

| 重载变体 | 签名 |
| :--- | :--- |
| `max_pool2d_with_indices` | `` |
| `max_pool2d_with_indices` | `out` |

## max_pool2d_with_indices_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `max_pool2d_with_indices_backward` | `` |
| `max_pool2d_with_indices_backward` | `grad_input` |

## max_pool3d_with_indices

| 重载变体 | 签名 |
| :--- | :--- |
| `max_pool3d_with_indices` | `` |
| `max_pool3d_with_indices` | `out` |

## max_pool3d_with_indices_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `max_pool3d_with_indices_backward` | `` |
| `max_pool3d_with_indices_backward` | `grad_input` |

## max_unpool2d

| 重载变体 | 签名 |
| :--- | :--- |
| `max_unpool2d` | `` |
| `max_unpool2d` | `out` |

## max_unpool3d

| 重载变体 | 签名 |
| :--- | :--- |
| `max_unpool3d` | `` |
| `max_unpool3d` | `out` |

## maximum

| 重载变体 | 签名 |
| :--- | :--- |
| `maximum` | `` |
| `maximum` | `out` |

## mean

| 重载变体 | 签名 |
| :--- | :--- |
| `mean` | `` |
| `mean` | `dim` |
| `mean` | `names_dim` |
| `mean` | `names_out` |
| `mean` | `out` |
| `mean` | `dtype_out` |

## median

| 重载变体 | 签名 |
| :--- | :--- |
| `median` | `` |
| `median` | `dim` |
| `median` | `dim_values` |
| `median` | `names_dim` |
| `median` | `names_dim_values` |
| `median` | `out` |

## meshgrid

| 重载变体 | 签名 |
| :--- | :--- |
| `meshgrid` | `` |
| `meshgrid` | `indexing` |

## min

| 重载变体 | 签名 |
| :--- | :--- |
| `min` | `other` |
| `min` | `` |
| `min` | `dim` |
| `min` | `dim_min` |
| `min` | `names_dim` |
| `min` | `names_dim_min` |
| `min` | `unary_out` |
| `min` | `out` |

## minimum

| 重载变体 | 签名 |
| :--- | :--- |
| `minimum` | `` |
| `minimum` | `out` |

## miopen_batch_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `miopen_batch_norm` | `` |
| `miopen_batch_norm` | `out` |

## miopen_batch_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `miopen_batch_norm_backward` | `` |
| `miopen_batch_norm_backward` | `out` |

## miopen_rnn

| 重载变体 | 签名 |
| :--- | :--- |
| `miopen_rnn` | `out` |
| `miopen_rnn` | `` |

## mish

| 重载变体 | 签名 |
| :--- | :--- |
| `mish` | `` |
| `mish` | `out` |

## mish_

| 重载变体 | 签名 |
| :--- | :--- |
| `mish_` | `` |

## mish_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `mish_backward` | `` |

## mkldnn_rnn_layer

| 重载变体 | 签名 |
| :--- | :--- |
| `mkldnn_rnn_layer` | `` |
| `mkldnn_rnn_layer` | `out` |

## mkldnn_rnn_layer_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `mkldnn_rnn_layer_backward` | `` |
| `mkldnn_rnn_layer_backward` | `out` |

## mm

| 重载变体 | 签名 |
| :--- | :--- |
| `mm` | `` |
| `mm` | `out` |
| `mm` | `dtype_out` |
| `mm` | `dtype` |

## mode

| 重载变体 | 签名 |
| :--- | :--- |
| `mode` | `` |
| `mode` | `dimname` |
| `mode` | `dimname_out` |
| `mode` | `values` |

## mse_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `mse_loss` | `` |
| `mse_loss` | `out` |

## mse_loss_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `mse_loss_backward` | `` |
| `mse_loss_backward` | `grad_input` |

## mul

| 重载变体 | 签名 |
| :--- | :--- |
| `mul` | `Tensor` |
| `mul` | `Scalar` |
| `mul` | `out` |
| `mul` | `Scalar_out` |
| `mul` | `left_t` |
| `mul` | `right_` |
| `mul` | `int` |
| `mul` | `complex` |
| `mul` | `float` |
| `mul` | `int_complex` |
| `mul` | `complex_int` |
| `mul` | `float_complex` |
| `mul` | `complex_float` |
| `mul` | `int_float` |
| `mul` | `float_int` |
| `mul` | `` |

## mul_

| 重载变体 | 签名 |
| :--- | :--- |
| `mul_` | `Tensor` |
| `mul_` | `Scalar` |
| `mul_` | `t` |

## multi_margin_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `multi_margin_loss` | `` |
| `multi_margin_loss` | `out` |

## multilabel_margin_loss_forward

| 重载变体 | 签名 |
| :--- | :--- |
| `multilabel_margin_loss_forward` | `` |
| `multilabel_margin_loss_forward` | `output` |

## multinomial

| 重载变体 | 签名 |
| :--- | :--- |
| `multinomial` | `` |
| `multinomial` | `out` |

## multiply

| 重载变体 | 签名 |
| :--- | :--- |
| `multiply` | `Tensor` |
| `multiply` | `Scalar` |
| `multiply` | `out` |

## multiply_

| 重载变体 | 签名 |
| :--- | :--- |
| `multiply_` | `Tensor` |
| `multiply_` | `Scalar` |

## mv

| 重载变体 | 签名 |
| :--- | :--- |
| `mv` | `` |
| `mv` | `out` |

## mvlgamma

| 重载变体 | 签名 |
| :--- | :--- |
| `mvlgamma` | `` |
| `mvlgamma` | `out` |

## mvlgamma_

| 重载变体 | 签名 |
| :--- | :--- |
| `mvlgamma_` | `` |

## name

| 重载变体 | 签名 |
| :--- | :--- |
| `name` | *(无 schema 信息)* |

## nan_to_num

| 重载变体 | 签名 |
| :--- | :--- |
| `nan_to_num` | `` |
| `nan_to_num` | `out` |

## nan_to_num_

| 重载变体 | 签名 |
| :--- | :--- |
| `nan_to_num_` | `` |

## nanmedian

| 重载变体 | 签名 |
| :--- | :--- |
| `nanmedian` | `` |
| `nanmedian` | `dim` |
| `nanmedian` | `dim_values` |
| `nanmedian` | `names_dim` |
| `nanmedian` | `names_dim_values` |
| `nanmedian` | `out` |

## nansum

| 重载变体 | 签名 |
| :--- | :--- |
| `nansum` | `` |
| `nansum` | `out` |

## narrow

| 重载变体 | 签名 |
| :--- | :--- |
| `narrow` | `` |
| `narrow` | `Tensor` |

## narrow_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `narrow_copy` | `` |
| `narrow_copy` | `out` |

## native_batch_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `native_batch_norm` | `` |
| `native_batch_norm` | `out` |

## native_batch_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `native_batch_norm_backward` | `` |
| `native_batch_norm_backward` | `out` |

## native_dropout

| 重载变体 | 签名 |
| :--- | :--- |
| `native_dropout` | `` |
| `native_dropout` | `out` |

## native_dropout_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `native_dropout_backward` | `` |
| `native_dropout_backward` | `out` |

## native_group_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `native_group_norm` | `` |
| `native_group_norm` | `out` |

## native_group_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `native_group_norm_backward` | `` |
| `native_group_norm_backward` | `out` |

## native_layer_norm

| 重载变体 | 签名 |
| :--- | :--- |
| `native_layer_norm` | `` |
| `native_layer_norm` | `out` |

## native_layer_norm_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `native_layer_norm_backward` | `` |
| `native_layer_norm_backward` | `out` |

## ne

| 重载变体 | 签名 |
| :--- | :--- |
| `ne` | `Tensor` |
| `ne` | `Scalar` |
| `ne` | `Scalar_out` |
| `ne` | `Tensor_out` |
| `ne` | `int_list` |
| `ne` | `device` |
| `ne` | `bool` |
| `ne` | `enum` |
| `ne` | `int` |
| `ne` | `complex` |
| `ne` | `float` |
| `ne` | `int_float` |
| `ne` | `float_int` |
| `ne` | `float_complex` |
| `ne` | `complex_float` |
| `ne` | `` |
| `ne` | `str` |
| `ne` | `float_list` |
| `ne` | `Tensor_list` |
| `ne` | `bool_list` |
| `ne` | `str_list` |

## ne_

| 重载变体 | 签名 |
| :--- | :--- |
| `ne_` | `Scalar` |
| `ne_` | `Tensor` |

## neg

| 重载变体 | 签名 |
| :--- | :--- |
| `neg` | `` |
| `neg` | `out` |
| `neg` | `int` |
| `neg` | `float` |
| `neg` | `complex` |
| `neg` | `Scalar` |

## neg_

| 重载变体 | 签名 |
| :--- | :--- |
| `neg_` | `` |

## negative

| 重载变体 | 签名 |
| :--- | :--- |
| `negative` | `` |
| `negative` | `out` |

## negative_

| 重载变体 | 签名 |
| :--- | :--- |
| `negative_` | `` |

## new_empty

| 重载变体 | 签名 |
| :--- | :--- |
| `new_empty` | `` |
| `new_empty` | `out` |

## new_empty_strided

| 重载变体 | 签名 |
| :--- | :--- |
| `new_empty_strided` | `` |
| `new_empty_strided` | `out` |

## new_full

| 重载变体 | 签名 |
| :--- | :--- |
| `new_full` | `` |
| `new_full` | `out` |

## new_ones

| 重载变体 | 签名 |
| :--- | :--- |
| `new_ones` | `` |
| `new_ones` | `out` |

## new_zeros

| 重载变体 | 签名 |
| :--- | :--- |
| `new_zeros` | `` |
| `new_zeros` | `out` |

## nextafter

| 重载变体 | 签名 |
| :--- | :--- |
| `nextafter` | `` |
| `nextafter` | `out` |

## nextafter_

| 重载变体 | 签名 |
| :--- | :--- |
| `nextafter_` | `` |

## nll_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `nll_loss` | `` |
| `nll_loss` | `out` |

## nll_loss2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `nll_loss2d_backward` | `` |
| `nll_loss2d_backward` | `grad_input` |

## nll_loss2d_forward

| 重载变体 | 签名 |
| :--- | :--- |
| `nll_loss2d_forward` | `` |
| `nll_loss2d_forward` | `output` |

## nll_loss_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `nll_loss_backward` | `` |
| `nll_loss_backward` | `grad_input` |

## nll_loss_forward

| 重载变体 | 签名 |
| :--- | :--- |
| `nll_loss_forward` | `` |
| `nll_loss_forward` | `output` |

## nonzero

| 重载变体 | 签名 |
| :--- | :--- |
| `nonzero` | `` |
| `nonzero` | `out` |

## nonzero_numpy

| 重载变体 | 签名 |
| :--- | :--- |
| `nonzero_numpy` | `` |

## nonzero_static

| 重载变体 | 签名 |
| :--- | :--- |
| `nonzero_static` | `` |
| `nonzero_static` | `out` |

## norm

| 重载变体 | 签名 |
| :--- | :--- |
| `norm` | `Scalar` |
| `norm` | `ScalarOpt_dim` |
| `norm` | `names_ScalarOpt_dim` |
| `norm` | `ScalarOpt_dim_dtype` |
| `norm` | `dtype_out` |
| `norm` | `out` |
| `norm` | `ScalarOpt_dtype` |
| `norm` | `ScalarOpt_dtype_out` |
| `norm` | `Scalar_out` |
| `norm` | `names_ScalarOpt_dim_dtype` |
| `norm` | `names_dtype_out` |
| `norm` | `names_out` |

## normal

| 重载变体 | 签名 |
| :--- | :--- |
| `normal` | `Tensor_float` |
| `normal` | `Tensor_float_out` |
| `normal` | `float_Tensor_out` |
| `normal` | `float_Tensor` |
| `normal` | `Tensor_Tensor` |
| `normal` | `Tensor_Tensor_out` |
| `normal` | `float_float` |
| `normal` | `float_float_out` |
| `normal` | `out` |

## normal_

| 重载变体 | 签名 |
| :--- | :--- |
| `normal_` | `` |

## not_equal

| 重载变体 | 签名 |
| :--- | :--- |
| `not_equal` | `Tensor` |
| `not_equal` | `Scalar` |
| `not_equal` | `Scalar_out` |
| `not_equal` | `Tensor_out` |

## not_equal_

| 重载变体 | 签名 |
| :--- | :--- |
| `not_equal_` | `Scalar` |
| `not_equal_` | `Tensor` |

## numel

| 重载变体 | 签名 |
| :--- | :--- |
| `numel` | `` |

## ones

| 重载变体 | 签名 |
| :--- | :--- |
| `ones` | `names` |
| `ones` | `` |
| `ones` | `names_out` |
| `ones` | `out` |

## ones_like

| 重载变体 | 签名 |
| :--- | :--- |
| `ones_like` | `` |
| `ones_like` | `out` |

## ormqr

| 重载变体 | 签名 |
| :--- | :--- |
| `ormqr` | `` |
| `ormqr` | `out` |

## pad_sequence

| 重载变体 | 签名 |
| :--- | :--- |
| `pad_sequence` | `` |

## pairwise_distance

| 重载变体 | 签名 |
| :--- | :--- |
| `pairwise_distance` | `` |

## pdist

| 重载变体 | 签名 |
| :--- | :--- |
| `pdist` | `` |

## permute

| 重载变体 | 签名 |
| :--- | :--- |
| `permute` | `` |

## permute_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `permute_copy` | `` |
| `permute_copy` | `out` |

## pin_memory

| 重载变体 | 签名 |
| :--- | :--- |
| `pin_memory` | `` |

## pixel_shuffle

| 重载变体 | 签名 |
| :--- | :--- |
| `pixel_shuffle` | `` |
| `pixel_shuffle` | `out` |

## pixel_unshuffle

| 重载变体 | 签名 |
| :--- | :--- |
| `pixel_unshuffle` | `` |
| `pixel_unshuffle` | `out` |

## poisson

| 重载变体 | 签名 |
| :--- | :--- |
| `poisson` | `` |
| `poisson` | `out` |

## polar

| 重载变体 | 签名 |
| :--- | :--- |
| `polar` | `` |
| `polar` | `out` |
| `polar` | `int` |
| `polar` | `float` |
| `polar` | `int_float` |
| `polar` | `float_int` |
| `polar` | `Scalar_Scalar` |

## polygamma

| 重载变体 | 签名 |
| :--- | :--- |
| `polygamma` | `` |
| `polygamma` | `out` |

## positive

| 重载变体 | 签名 |
| :--- | :--- |
| `positive` | `` |

## pow

| 重载变体 | 签名 |
| :--- | :--- |
| `pow` | `Tensor_Tensor` |
| `pow` | `Tensor_Scalar` |
| `pow` | `Scalar` |
| `pow` | `Scalar_out` |
| `pow` | `Tensor_Scalar_out` |
| `pow` | `Tensor_Tensor_out` |
| `pow` | `int` |
| `pow` | `complex` |
| `pow` | `float` |
| `pow` | `int_float` |
| `pow` | `float_int` |
| `pow` | `float_complex` |
| `pow` | `complex_float` |
| `pow` | `Scalar_Scalar` |
| `pow` | `int_to_int` |

## pow_

| 重载变体 | 签名 |
| :--- | :--- |
| `pow_` | `Scalar` |
| `pow_` | `Tensor` |

## prelu

| 重载变体 | 签名 |
| :--- | :--- |
| `prelu` | `` |

## prod

| 重载变体 | 签名 |
| :--- | :--- |
| `prod` | `` |
| `prod` | `dim_int` |
| `prod` | `dim_Dimname` |
| `prod` | `Dimname_out` |
| `prod` | `int_out` |
| `prod` | `out` |

## quantized_gru

| 重载变体 | 签名 |
| :--- | :--- |
| `quantized_gru` | `input` |
| `quantized_gru` | `data` |
| `quantized_gru` | `input_legacy` |
| `quantized_gru` | `data_legacy` |

## quantized_lstm

| 重载变体 | 签名 |
| :--- | :--- |
| `quantized_lstm` | `input` |
| `quantized_lstm` | `data` |
| `quantized_lstm` | `input_legacy` |
| `quantized_lstm` | `data_legacy` |

## rad2deg

| 重载变体 | 签名 |
| :--- | :--- |
| `rad2deg` | `` |
| `rad2deg` | `out` |

## rad2deg_

| 重载变体 | 签名 |
| :--- | :--- |
| `rad2deg_` | `` |

## rand

| 重载变体 | 签名 |
| :--- | :--- |
| `rand` | `` |
| `rand` | `generator` |
| `rand` | `names` |
| `rand` | `generator_with_names` |
| `rand` | `out` |
| `rand` | `generator_out` |
| `rand` | `names_out` |
| `rand` | `generator_with_names_out` |

## rand_like

| 重载变体 | 签名 |
| :--- | :--- |
| `rand_like` | `` |
| `rand_like` | `generator` |
| `rand_like` | `out` |
| `rand_like` | `generator_out` |

## randint

| 重载变体 | 签名 |
| :--- | :--- |
| `randint` | `` |
| `randint` | `generator` |
| `randint` | `low` |
| `randint` | `low_generator` |
| `randint` | `out` |
| `randint` | `generator_out` |
| `randint` | `low_out` |
| `randint` | `low_generator_out` |

## randint_like

| 重载变体 | 签名 |
| :--- | :--- |
| `randint_like` | `` |
| `randint_like` | `Tensor` |
| `randint_like` | `low_dtype` |
| `randint_like` | `generator` |
| `randint_like` | `Tensor_generator` |
| `randint_like` | `low_generator_dtype` |
| `randint_like` | `out` |
| `randint_like` | `generator_out` |
| `randint_like` | `Tensor_out` |
| `randint_like` | `Tensor_generator_out` |
| `randint_like` | `low_dtype_out` |
| `randint_like` | `low_generator_dtype_out` |

## randn

| 重载变体 | 签名 |
| :--- | :--- |
| `randn` | `` |
| `randn` | `generator` |
| `randn` | `names` |
| `randn` | `generator_with_names` |
| `randn` | `out` |
| `randn` | `generator_out` |
| `randn` | `names_out` |
| `randn` | `generator_with_names_out` |

## randn_like

| 重载变体 | 签名 |
| :--- | :--- |
| `randn_like` | `` |
| `randn_like` | `generator` |
| `randn_like` | `out` |
| `randn_like` | `generator_out` |

## randperm

| 重载变体 | 签名 |
| :--- | :--- |
| `randperm` | `` |
| `randperm` | `generator` |
| `randperm` | `out` |
| `randperm` | `generator_out` |

## real

| 重载变体 | 签名 |
| :--- | :--- |
| `real` | `` |

## reciprocal

| 重载变体 | 签名 |
| :--- | :--- |
| `reciprocal` | `` |
| `reciprocal` | `out` |

## reciprocal_

| 重载变体 | 签名 |
| :--- | :--- |
| `reciprocal_` | `` |

## reflection_pad1d

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad1d` | `` |
| `reflection_pad1d` | `out` |

## reflection_pad1d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad1d_backward` | `` |
| `reflection_pad1d_backward` | `grad_input` |

## reflection_pad2d

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad2d` | `` |
| `reflection_pad2d` | `out` |

## reflection_pad2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad2d_backward` | `` |
| `reflection_pad2d_backward` | `grad_input` |

## reflection_pad3d

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad3d` | `` |
| `reflection_pad3d` | `out` |

## reflection_pad3d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `reflection_pad3d_backward` | `` |
| `reflection_pad3d_backward` | `grad_input` |

## relu

| 重载变体 | 签名 |
| :--- | :--- |
| `relu` | `` |
| `relu` | `out` |

## relu6

| 重载变体 | 签名 |
| :--- | :--- |
| `relu6` | `` |

## relu_

| 重载变体 | 签名 |
| :--- | :--- |
| `relu_` | `` |

## remainder

| 重载变体 | 签名 |
| :--- | :--- |
| `remainder` | `Tensor` |
| `remainder` | `Scalar` |
| `remainder` | `Scalar_Tensor` |
| `remainder` | `Tensor_out` |
| `remainder` | `Scalar_out` |
| `remainder` | `Scalar_Tensor_out` |
| `remainder` | `int` |
| `remainder` | `float` |
| `remainder` | `int_float` |
| `remainder` | `float_int` |
| `remainder` | `` |

## remainder_

| 重载变体 | 签名 |
| :--- | :--- |
| `remainder_` | `Tensor` |
| `remainder_` | `Scalar` |

## renorm

| 重载变体 | 签名 |
| :--- | :--- |
| `renorm` | `` |
| `renorm` | `out` |

## renorm_

| 重载变体 | 签名 |
| :--- | :--- |
| `renorm_` | `` |

## repeat

| 重载变体 | 签名 |
| :--- | :--- |
| `repeat` | `` |
| `repeat` | `out` |

## repeat_interleave

| 重载变体 | 签名 |
| :--- | :--- |
| `repeat_interleave` | `Tensor` |
| `repeat_interleave` | `self_Tensor` |
| `repeat_interleave` | `self_int` |
| `repeat_interleave` | `Tensor_out` |

## replication_pad1d

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad1d` | `` |
| `replication_pad1d` | `out` |

## replication_pad1d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad1d_backward` | `` |
| `replication_pad1d_backward` | `grad_input` |

## replication_pad2d

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad2d` | `` |
| `replication_pad2d` | `out` |

## replication_pad2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad2d_backward` | `` |
| `replication_pad2d_backward` | `grad_input` |

## replication_pad3d

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad3d` | `` |
| `replication_pad3d` | `out` |

## replication_pad3d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `replication_pad3d_backward` | `` |
| `replication_pad3d_backward` | `grad_input` |

## reshape

| 重载变体 | 签名 |
| :--- | :--- |
| `reshape` | `` |

## resize

| 重载变体 | 签名 |
| :--- | :--- |
| `resize` | `` |
| `resize` | `out` |

## resize_as

| 重载变体 | 签名 |
| :--- | :--- |
| `resize_as` | `` |
| `resize_as` | `out` |

## resize_as_

| 重载变体 | 签名 |
| :--- | :--- |
| `resize_as_` | `` |

## rnn_relu

| 重载变体 | 签名 |
| :--- | :--- |
| `rnn_relu` | `input` |
| `rnn_relu` | `data` |

## rnn_tanh

| 重载变体 | 签名 |
| :--- | :--- |
| `rnn_tanh` | `input` |
| `rnn_tanh` | `data` |

## roll

| 重载变体 | 签名 |
| :--- | :--- |
| `roll` | `` |
| `roll` | `out` |

## rot90

| 重载变体 | 签名 |
| :--- | :--- |
| `rot90` | `` |
| `rot90` | `out` |

## round

| 重载变体 | 签名 |
| :--- | :--- |
| `round` | `` |
| `round` | `decimals` |
| `round` | `out` |
| `round` | `decimals_out` |
| `round` | `int` |
| `round` | `float` |
| `round` | `Scalar` |

## round_

| 重载变体 | 签名 |
| :--- | :--- |
| `round_` | `` |
| `round_` | `decimals` |

## rrelu_with_noise

| 重载变体 | 签名 |
| :--- | :--- |
| `rrelu_with_noise` | `` |
| `rrelu_with_noise` | `out` |

## rrelu_with_noise_

| 重载变体 | 签名 |
| :--- | :--- |
| `rrelu_with_noise_` | `` |

## rrelu_with_noise_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `rrelu_with_noise_backward` | `` |
| `rrelu_with_noise_backward` | `out` |

## rrelu_with_noise_functional

| 重载变体 | 签名 |
| :--- | :--- |
| `rrelu_with_noise_functional` | `` |

## rsqrt

| 重载变体 | 签名 |
| :--- | :--- |
| `rsqrt` | `` |
| `rsqrt` | `out` |

## rsqrt_

| 重载变体 | 签名 |
| :--- | :--- |
| `rsqrt_` | `` |

## rsub

| 重载变体 | 签名 |
| :--- | :--- |
| `rsub` | `Tensor` |
| `rsub` | `Scalar` |
| `rsub` | `Tensor_out` |
| `rsub` | `Scalar_out` |

## scalar_tensor

| 重载变体 | 签名 |
| :--- | :--- |
| `scalar_tensor` | `` |
| `scalar_tensor` | `out` |

## scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter` | `value` |
| `scatter` | `src` |
| `scatter` | `reduce` |
| `scatter` | `value_reduce` |
| `scatter` | `src_out` |
| `scatter` | `value_out` |
| `scatter` | `reduce_out` |
| `scatter` | `value_reduce_out` |
| `scatter` | `dimname_src` |
| `scatter` | `dimname_value` |

## scatter_

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter_` | `src` |
| `scatter_` | `value` |
| `scatter_` | `reduce` |
| `scatter_` | `value_reduce` |

## scatter_add

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter_add` | `` |
| `scatter_add` | `out` |
| `scatter_add` | `dimname` |

## scatter_add_

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter_add_` | `` |

## scatter_reduce

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter_reduce` | `two` |
| `scatter_reduce` | `two_out` |

## scatter_reduce_

| 重载变体 | 签名 |
| :--- | :--- |
| `scatter_reduce_` | `two` |

## searchsorted

| 重载变体 | 签名 |
| :--- | :--- |
| `searchsorted` | `Tensor` |
| `searchsorted` | `Tensor_out` |
| `searchsorted` | `Scalar` |
| `searchsorted` | `Scalar_out` |

## segment_reduce

| 重载变体 | 签名 |
| :--- | :--- |
| `segment_reduce` | `` |
| `segment_reduce` | `out` |

## select

| 重载变体 | 签名 |
| :--- | :--- |
| `select` | `Dimname` |
| `select` | `int` |
| `select` | `t` |

## select_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `select_backward` | `` |
| `select_backward` | `out` |

## select_scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `select_scatter` | `` |
| `select_scatter` | `out` |

## selu

| 重载变体 | 签名 |
| :--- | :--- |
| `selu` | `` |

## selu_

| 重载变体 | 签名 |
| :--- | :--- |
| `selu_` | `` |

## set_

| 重载变体 | 签名 |
| :--- | :--- |
| `set_` | `source_Storage_storage_offset` |
| `set_` | `source_Tensor` |
| `set_` | `` |
| `set_` | `source_Storage` |
| `set_` | `source_Tensor_storage_offset` |

## sgn

| 重载变体 | 签名 |
| :--- | :--- |
| `sgn` | `` |
| `sgn` | `out` |

## sgn_

| 重载变体 | 签名 |
| :--- | :--- |
| `sgn_` | `` |

## sigmoid

| 重载变体 | 签名 |
| :--- | :--- |
| `sigmoid` | `` |
| `sigmoid` | `out` |

## sigmoid_

| 重载变体 | 签名 |
| :--- | :--- |
| `sigmoid_` | `` |

## sigmoid_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `sigmoid_backward` | `` |
| `sigmoid_backward` | `grad_input` |

## sign

| 重载变体 | 签名 |
| :--- | :--- |
| `sign` | `` |
| `sign` | `out` |

## sign_

| 重载变体 | 签名 |
| :--- | :--- |
| `sign_` | `` |

## signbit

| 重载变体 | 签名 |
| :--- | :--- |
| `signbit` | `` |
| `signbit` | `out` |

## silu

| 重载变体 | 签名 |
| :--- | :--- |
| `silu` | `` |
| `silu` | `out` |

## silu_

| 重载变体 | 签名 |
| :--- | :--- |
| `silu_` | `` |

## silu_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `silu_backward` | `` |
| `silu_backward` | `grad_input` |

## sin

| 重载变体 | 签名 |
| :--- | :--- |
| `sin` | `` |
| `sin` | `out` |
| `sin` | `int` |
| `sin` | `float` |
| `sin` | `complex` |
| `sin` | `Scalar` |

## sin_

| 重载变体 | 签名 |
| :--- | :--- |
| `sin_` | `` |

## sinc

| 重载变体 | 签名 |
| :--- | :--- |
| `sinc` | `` |
| `sinc` | `out` |

## sinc_

| 重载变体 | 签名 |
| :--- | :--- |
| `sinc_` | `` |

## sinh

| 重载变体 | 签名 |
| :--- | :--- |
| `sinh` | `` |
| `sinh` | `out` |
| `sinh` | `int` |
| `sinh` | `float` |
| `sinh` | `complex` |
| `sinh` | `Scalar` |

## sinh_

| 重载变体 | 签名 |
| :--- | :--- |
| `sinh_` | `` |

## size

| 重载变体 | 签名 |
| :--- | :--- |
| `size` | `int` |
| `size` | `Dimname` |
| `size` | `` |

## slice

| 重载变体 | 签名 |
| :--- | :--- |
| `slice` | `Tensor` |
| `slice` | `t` |
| `slice` | `str` |

## slice_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `slice_backward` | `` |
| `slice_backward` | `out` |

## slice_scatter

| 重载变体 | 签名 |
| :--- | :--- |
| `slice_scatter` | `` |
| `slice_scatter` | `out` |

## smooth_l1_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `smooth_l1_loss` | `` |
| `smooth_l1_loss` | `out` |

## smooth_l1_loss_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `smooth_l1_loss_backward` | `grad_input` |
| `smooth_l1_loss_backward` | `` |

## soft_margin_loss

| 重载变体 | 签名 |
| :--- | :--- |
| `soft_margin_loss` | `` |
| `soft_margin_loss` | `out` |

## soft_margin_loss_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `soft_margin_loss_backward` | `` |
| `soft_margin_loss_backward` | `grad_input` |

## softplus

| 重载变体 | 签名 |
| :--- | :--- |
| `softplus` | `` |
| `softplus` | `out` |

## softplus_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `softplus_backward` | `` |
| `softplus_backward` | `grad_input` |

## softshrink

| 重载变体 | 签名 |
| :--- | :--- |
| `softshrink` | `` |
| `softshrink` | `out` |

## sort

| 重载变体 | 签名 |
| :--- | :--- |
| `sort` | `` |
| `sort` | `stable` |
| `sort` | `values_stable` |
| `sort` | `values` |
| `sort` | `dimname` |
| `sort` | `dimname_values` |
| `sort` | `dimname_stable` |
| `sort` | `dimname_values_stable` |
| `sort` | `int` |
| `sort` | `float` |
| `sort` | `Tensor` |
| `sort` | `bool` |
| `sort` | `str` |
| `sort` | `any` |

## sparse_dim

| 重载变体 | 签名 |
| :--- | :--- |
| `sparse_dim` | `` |

## special_airy_ai

| 重载变体 | 签名 |
| :--- | :--- |
| `special_airy_ai` | `` |
| `special_airy_ai` | `out` |

## special_bessel_j0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_bessel_j0` | `` |
| `special_bessel_j0` | `out` |

## special_bessel_j1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_bessel_j1` | `` |
| `special_bessel_j1` | `out` |

## special_bessel_y0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_bessel_y0` | `` |
| `special_bessel_y0` | `out` |

## special_bessel_y1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_bessel_y1` | `` |
| `special_bessel_y1` | `out` |

## special_chebyshev_polynomial_t

| 重载变体 | 签名 |
| :--- | :--- |
| `special_chebyshev_polynomial_t` | `` |
| `special_chebyshev_polynomial_t` | `out` |
| `special_chebyshev_polynomial_t` | `x_scalar` |
| `special_chebyshev_polynomial_t` | `x_scalar_out` |
| `special_chebyshev_polynomial_t` | `n_scalar` |
| `special_chebyshev_polynomial_t` | `n_scalar_out` |

## special_chebyshev_polynomial_u

| 重载变体 | 签名 |
| :--- | :--- |
| `special_chebyshev_polynomial_u` | `` |
| `special_chebyshev_polynomial_u` | `out` |
| `special_chebyshev_polynomial_u` | `x_scalar` |
| `special_chebyshev_polynomial_u` | `x_scalar_out` |
| `special_chebyshev_polynomial_u` | `n_scalar` |
| `special_chebyshev_polynomial_u` | `n_scalar_out` |

## special_chebyshev_polynomial_v

| 重载变体 | 签名 |
| :--- | :--- |
| `special_chebyshev_polynomial_v` | `` |
| `special_chebyshev_polynomial_v` | `out` |
| `special_chebyshev_polynomial_v` | `x_scalar` |
| `special_chebyshev_polynomial_v` | `x_scalar_out` |
| `special_chebyshev_polynomial_v` | `n_scalar` |
| `special_chebyshev_polynomial_v` | `n_scalar_out` |

## special_chebyshev_polynomial_w

| 重载变体 | 签名 |
| :--- | :--- |
| `special_chebyshev_polynomial_w` | `` |
| `special_chebyshev_polynomial_w` | `out` |
| `special_chebyshev_polynomial_w` | `x_scalar` |
| `special_chebyshev_polynomial_w` | `x_scalar_out` |
| `special_chebyshev_polynomial_w` | `n_scalar` |
| `special_chebyshev_polynomial_w` | `n_scalar_out` |

## special_entr

| 重载变体 | 签名 |
| :--- | :--- |
| `special_entr` | `` |
| `special_entr` | `out` |

## special_erfcx

| 重载变体 | 签名 |
| :--- | :--- |
| `special_erfcx` | `` |
| `special_erfcx` | `out` |

## special_hermite_polynomial_h

| 重载变体 | 签名 |
| :--- | :--- |
| `special_hermite_polynomial_h` | `` |
| `special_hermite_polynomial_h` | `out` |
| `special_hermite_polynomial_h` | `x_scalar` |
| `special_hermite_polynomial_h` | `x_scalar_out` |
| `special_hermite_polynomial_h` | `n_scalar` |
| `special_hermite_polynomial_h` | `n_scalar_out` |

## special_hermite_polynomial_he

| 重载变体 | 签名 |
| :--- | :--- |
| `special_hermite_polynomial_he` | `` |
| `special_hermite_polynomial_he` | `out` |
| `special_hermite_polynomial_he` | `x_scalar` |
| `special_hermite_polynomial_he` | `x_scalar_out` |
| `special_hermite_polynomial_he` | `n_scalar` |
| `special_hermite_polynomial_he` | `n_scalar_out` |

## special_i0e

| 重载变体 | 签名 |
| :--- | :--- |
| `special_i0e` | `` |
| `special_i0e` | `out` |

## special_i1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_i1` | `` |
| `special_i1` | `out` |

## special_i1e

| 重载变体 | 签名 |
| :--- | :--- |
| `special_i1e` | `` |
| `special_i1e` | `out` |

## special_laguerre_polynomial_l

| 重载变体 | 签名 |
| :--- | :--- |
| `special_laguerre_polynomial_l` | `` |
| `special_laguerre_polynomial_l` | `out` |
| `special_laguerre_polynomial_l` | `x_scalar` |
| `special_laguerre_polynomial_l` | `x_scalar_out` |
| `special_laguerre_polynomial_l` | `n_scalar` |
| `special_laguerre_polynomial_l` | `n_scalar_out` |

## special_legendre_polynomial_p

| 重载变体 | 签名 |
| :--- | :--- |
| `special_legendre_polynomial_p` | `` |
| `special_legendre_polynomial_p` | `out` |
| `special_legendre_polynomial_p` | `x_scalar` |
| `special_legendre_polynomial_p` | `x_scalar_out` |
| `special_legendre_polynomial_p` | `n_scalar` |
| `special_legendre_polynomial_p` | `n_scalar_out` |

## special_log_ndtr

| 重载变体 | 签名 |
| :--- | :--- |
| `special_log_ndtr` | `` |
| `special_log_ndtr` | `out` |

## special_modified_bessel_i0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_modified_bessel_i0` | `` |
| `special_modified_bessel_i0` | `out` |

## special_modified_bessel_i1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_modified_bessel_i1` | `` |
| `special_modified_bessel_i1` | `out` |

## special_modified_bessel_k0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_modified_bessel_k0` | `` |
| `special_modified_bessel_k0` | `out` |

## special_modified_bessel_k1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_modified_bessel_k1` | `` |
| `special_modified_bessel_k1` | `out` |

## special_ndtr

| 重载变体 | 签名 |
| :--- | :--- |
| `special_ndtr` | `` |
| `special_ndtr` | `out` |

## special_ndtri

| 重载变体 | 签名 |
| :--- | :--- |
| `special_ndtri` | `` |
| `special_ndtri` | `out` |

## special_scaled_modified_bessel_k0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_scaled_modified_bessel_k0` | `` |
| `special_scaled_modified_bessel_k0` | `out` |

## special_scaled_modified_bessel_k1

| 重载变体 | 签名 |
| :--- | :--- |
| `special_scaled_modified_bessel_k1` | `` |
| `special_scaled_modified_bessel_k1` | `out` |

## special_shifted_chebyshev_polynomial_t

| 重载变体 | 签名 |
| :--- | :--- |
| `special_shifted_chebyshev_polynomial_t` | `` |
| `special_shifted_chebyshev_polynomial_t` | `out` |
| `special_shifted_chebyshev_polynomial_t` | `x_scalar` |
| `special_shifted_chebyshev_polynomial_t` | `x_scalar_out` |
| `special_shifted_chebyshev_polynomial_t` | `n_scalar` |
| `special_shifted_chebyshev_polynomial_t` | `n_scalar_out` |

## special_shifted_chebyshev_polynomial_u

| 重载变体 | 签名 |
| :--- | :--- |
| `special_shifted_chebyshev_polynomial_u` | `` |
| `special_shifted_chebyshev_polynomial_u` | `out` |
| `special_shifted_chebyshev_polynomial_u` | `x_scalar` |
| `special_shifted_chebyshev_polynomial_u` | `x_scalar_out` |
| `special_shifted_chebyshev_polynomial_u` | `n_scalar` |
| `special_shifted_chebyshev_polynomial_u` | `n_scalar_out` |

## special_shifted_chebyshev_polynomial_v

| 重载变体 | 签名 |
| :--- | :--- |
| `special_shifted_chebyshev_polynomial_v` | `` |
| `special_shifted_chebyshev_polynomial_v` | `out` |
| `special_shifted_chebyshev_polynomial_v` | `x_scalar` |
| `special_shifted_chebyshev_polynomial_v` | `x_scalar_out` |
| `special_shifted_chebyshev_polynomial_v` | `n_scalar` |
| `special_shifted_chebyshev_polynomial_v` | `n_scalar_out` |

## special_shifted_chebyshev_polynomial_w

| 重载变体 | 签名 |
| :--- | :--- |
| `special_shifted_chebyshev_polynomial_w` | `` |
| `special_shifted_chebyshev_polynomial_w` | `out` |
| `special_shifted_chebyshev_polynomial_w` | `x_scalar` |
| `special_shifted_chebyshev_polynomial_w` | `x_scalar_out` |
| `special_shifted_chebyshev_polynomial_w` | `n_scalar` |
| `special_shifted_chebyshev_polynomial_w` | `n_scalar_out` |

## special_spherical_bessel_j0

| 重载变体 | 签名 |
| :--- | :--- |
| `special_spherical_bessel_j0` | `` |
| `special_spherical_bessel_j0` | `out` |

## special_xlog1py

| 重载变体 | 签名 |
| :--- | :--- |
| `special_xlog1py` | `` |
| `special_xlog1py` | `other_scalar` |
| `special_xlog1py` | `self_scalar` |
| `special_xlog1py` | `out` |
| `special_xlog1py` | `self_scalar_out` |
| `special_xlog1py` | `other_scalar_out` |

## special_zeta

| 重载变体 | 签名 |
| :--- | :--- |
| `special_zeta` | `` |
| `special_zeta` | `other_scalar` |
| `special_zeta` | `self_scalar` |
| `special_zeta` | `out` |
| `special_zeta` | `self_scalar_out` |
| `special_zeta` | `other_scalar_out` |

## split

| 重载变体 | 签名 |
| :--- | :--- |
| `split` | `Tensor` |
| `split` | `sizes` |
| `split` | `str` |
| `split` | `` |

## split_with_sizes

| 重载变体 | 签名 |
| :--- | :--- |
| `split_with_sizes` | `` |

## split_with_sizes_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `split_with_sizes_copy` | `` |
| `split_with_sizes_copy` | `out` |

## sqrt

| 重载变体 | 签名 |
| :--- | :--- |
| `sqrt` | `` |
| `sqrt` | `out` |
| `sqrt` | `int` |
| `sqrt` | `float` |
| `sqrt` | `complex` |
| `sqrt` | `Scalar` |

## sqrt_

| 重载变体 | 签名 |
| :--- | :--- |
| `sqrt_` | `` |

## square

| 重载变体 | 签名 |
| :--- | :--- |
| `square` | `` |
| `square` | `out` |

## square_

| 重载变体 | 签名 |
| :--- | :--- |
| `square_` | `` |

## squeeze

| 重载变体 | 签名 |
| :--- | :--- |
| `squeeze` | `` |
| `squeeze` | `dim` |
| `squeeze` | `dims` |
| `squeeze` | `dimname` |

## squeeze_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `squeeze_copy` | `` |
| `squeeze_copy` | `dim` |
| `squeeze_copy` | `dims` |
| `squeeze_copy` | `out` |
| `squeeze_copy` | `dim_out` |
| `squeeze_copy` | `dims_out` |

## stack

| 重载变体 | 签名 |
| :--- | :--- |
| `stack` | `` |
| `stack` | `out` |

## std

| 重载变体 | 签名 |
| :--- | :--- |
| `std` | `` |
| `std` | `dim` |
| `std` | `correction` |
| `std` | `names_dim` |
| `std` | `names_out` |
| `std` | `out` |
| `std` | `correction_out` |
| `std` | `correction_names` |
| `std` | `correction_names_out` |

## std_mean

| 重载变体 | 签名 |
| :--- | :--- |
| `std_mean` | `` |
| `std_mean` | `dim` |
| `std_mean` | `correction` |
| `std_mean` | `names_dim` |
| `std_mean` | `correction_names` |
| `std_mean` | `correction_out` |

## stft

| 重载变体 | 签名 |
| :--- | :--- |
| `stft` | `` |
| `stft` | `center` |

## storage_offset

| 重载变体 | 签名 |
| :--- | :--- |
| `storage_offset` | `` |

## stride

| 重载变体 | 签名 |
| :--- | :--- |
| `stride` | `int` |
| `stride` | `Dimname` |
| `stride` | `` |

## sub

| 重载变体 | 签名 |
| :--- | :--- |
| `sub` | `Tensor` |
| `sub` | `Scalar` |
| `sub` | `out` |
| `sub` | `Scalar_out` |
| `sub` | `int` |
| `sub` | `complex` |
| `sub` | `float` |
| `sub` | `int_complex` |
| `sub` | `complex_int` |
| `sub` | `float_complex` |
| `sub` | `complex_float` |
| `sub` | `int_float` |
| `sub` | `float_int` |
| `sub` | `` |

## sub_

| 重载变体 | 签名 |
| :--- | :--- |
| `sub_` | `Tensor` |
| `sub_` | `Scalar` |

## subtract

| 重载变体 | 签名 |
| :--- | :--- |
| `subtract` | `Tensor` |
| `subtract` | `out` |
| `subtract` | `Scalar` |

## subtract_

| 重载变体 | 签名 |
| :--- | :--- |
| `subtract_` | `Tensor` |
| `subtract_` | `Scalar` |

## sum

| 重载变体 | 签名 |
| :--- | :--- |
| `sum` | `dim_IntList` |
| `sum` | `` |
| `sum` | `dim_DimnameList` |
| `sum` | `DimnameList_out` |
| `sum` | `IntList_out` |
| `sum` | `out` |
| `sum` | `int` |
| `sum` | `float` |
| `sum` | `complex` |
| `sum` | `bool` |

## svd

| 重载变体 | 签名 |
| :--- | :--- |
| `svd` | `` |
| `svd` | `U` |

## sym_constrain_range

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_constrain_range` | `` |

## sym_constrain_range_for_size

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_constrain_range_for_size` | `` |

## sym_numel

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_numel` | `` |

## sym_size

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_size` | `int` |
| `sym_size` | `` |

## sym_storage_offset

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_storage_offset` | `` |

## sym_stride

| 重载变体 | 签名 |
| :--- | :--- |
| `sym_stride` | `int` |
| `sym_stride` | `` |

## t

| 重载变体 | 签名 |
| :--- | :--- |
| `t` | `` |

## t_

| 重载变体 | 签名 |
| :--- | :--- |
| `t_` | `` |

## t_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `t_copy` | `` |
| `t_copy` | `out` |

## take

| 重载变体 | 签名 |
| :--- | :--- |
| `take` | `` |
| `take` | `out` |

## tan

| 重载变体 | 签名 |
| :--- | :--- |
| `tan` | `` |
| `tan` | `out` |
| `tan` | `int` |
| `tan` | `float` |
| `tan` | `complex` |
| `tan` | `Scalar` |

## tan_

| 重载变体 | 签名 |
| :--- | :--- |
| `tan_` | `` |

## tanh

| 重载变体 | 签名 |
| :--- | :--- |
| `tanh` | `` |
| `tanh` | `out` |
| `tanh` | `int` |
| `tanh` | `float` |
| `tanh` | `complex` |
| `tanh` | `Scalar` |

## tanh_

| 重载变体 | 签名 |
| :--- | :--- |
| `tanh_` | `` |

## tanh_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `tanh_backward` | `` |
| `tanh_backward` | `grad_input` |

## tensor_split

| 重载变体 | 签名 |
| :--- | :--- |
| `tensor_split` | `sections` |
| `tensor_split` | `indices` |
| `tensor_split` | `tensor_indices_or_sections` |

## threshold

| 重载变体 | 签名 |
| :--- | :--- |
| `threshold` | `` |
| `threshold` | `out` |

## threshold_

| 重载变体 | 签名 |
| :--- | :--- |
| `threshold_` | `` |

## threshold_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `threshold_backward` | `` |
| `threshold_backward` | `grad_input` |

## to

| 重载变体 | 签名 |
| :--- | :--- |
| `to` | `device` |
| `to` | `dtype` |
| `to` | `other` |
| `to` | `dtype_layout` |
| `to` | `prim_Device` |
| `to` | `prim_dtype` |
| `to` | `prim_other` |

## topk

| 重载变体 | 签名 |
| :--- | :--- |
| `topk` | `` |
| `topk` | `values` |

## trace

| 重载变体 | 签名 |
| :--- | :--- |
| `trace` | `` |
| `trace` | `out` |

## transpose

| 重载变体 | 签名 |
| :--- | :--- |
| `transpose` | `int` |
| `transpose` | `Dimname` |

## transpose_

| 重载变体 | 签名 |
| :--- | :--- |
| `transpose_` | `` |

## transpose_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `transpose_copy` | `int` |
| `transpose_copy` | `int_out` |

## triangular_solve

| 重载变体 | 签名 |
| :--- | :--- |
| `triangular_solve` | `` |
| `triangular_solve` | `X` |

## tril

| 重载变体 | 签名 |
| :--- | :--- |
| `tril` | `` |
| `tril` | `out` |

## tril_

| 重载变体 | 签名 |
| :--- | :--- |
| `tril_` | `` |

## tril_indices

| 重载变体 | 签名 |
| :--- | :--- |
| `tril_indices` | `` |
| `tril_indices` | `out` |

## triu

| 重载变体 | 签名 |
| :--- | :--- |
| `triu` | `` |
| `triu` | `out` |

## triu_

| 重载变体 | 签名 |
| :--- | :--- |
| `triu_` | `` |

## triu_indices

| 重载变体 | 签名 |
| :--- | :--- |
| `triu_indices` | `` |
| `triu_indices` | `out` |

## true_divide

| 重载变体 | 签名 |
| :--- | :--- |
| `true_divide` | `Tensor` |
| `true_divide` | `Scalar` |
| `true_divide` | `out` |

## true_divide_

| 重载变体 | 签名 |
| :--- | :--- |
| `true_divide_` | `Tensor` |
| `true_divide_` | `Scalar` |

## trunc

| 重载变体 | 签名 |
| :--- | :--- |
| `trunc` | `` |
| `trunc` | `out` |

## trunc_

| 重载变体 | 签名 |
| :--- | :--- |
| `trunc_` | `` |

## unbind

| 重载变体 | 签名 |
| :--- | :--- |
| `unbind` | `int` |
| `unbind` | `Dimname` |

## unbind_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `unbind_copy` | `int` |
| `unbind_copy` | `int_out` |

## unfold

| 重载变体 | 签名 |
| :--- | :--- |
| `unfold` | `` |

## unfold_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `unfold_backward` | `` |
| `unfold_backward` | `out` |

## unfold_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `unfold_copy` | `` |
| `unfold_copy` | `out` |

## uniform

| 重载变体 | 签名 |
| :--- | :--- |
| `uniform` | `` |
| `uniform` | `out` |

## uniform_

| 重载变体 | 签名 |
| :--- | :--- |
| `uniform_` | `` |

## unique_consecutive

| 重载变体 | 签名 |
| :--- | :--- |
| `unique_consecutive` | `` |
| `unique_consecutive` | `out` |

## unique_dim

| 重载变体 | 签名 |
| :--- | :--- |
| `unique_dim` | `` |
| `unique_dim` | `out` |

## unsafe_chunk

| 重载变体 | 签名 |
| :--- | :--- |
| `unsafe_chunk` | `` |

## unsafe_split

| 重载变体 | 签名 |
| :--- | :--- |
| `unsafe_split` | `Tensor` |
| `unsafe_split` | `Tensor_out` |

## unsafe_split_with_sizes

| 重载变体 | 签名 |
| :--- | :--- |
| `unsafe_split_with_sizes` | `` |
| `unsafe_split_with_sizes` | `out` |

## unsqueeze

| 重载变体 | 签名 |
| :--- | :--- |
| `unsqueeze` | `` |

## unsqueeze_

| 重载变体 | 签名 |
| :--- | :--- |
| `unsqueeze_` | `` |

## unsqueeze_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `unsqueeze_copy` | `` |
| `unsqueeze_copy` | `out` |

## upsample_bicubic2d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_bicubic2d` | `` |
| `upsample_bicubic2d` | `vec` |
| `upsample_bicubic2d` | `out` |

## upsample_bilinear2d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_bilinear2d` | `` |
| `upsample_bilinear2d` | `vec` |
| `upsample_bilinear2d` | `out` |
| `upsample_bilinear2d` | `vec_out` |

## upsample_linear1d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_linear1d` | `` |
| `upsample_linear1d` | `vec` |
| `upsample_linear1d` | `out` |

## upsample_nearest1d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_nearest1d` | `` |
| `upsample_nearest1d` | `vec` |
| `upsample_nearest1d` | `out` |

## upsample_nearest2d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_nearest2d` | `` |
| `upsample_nearest2d` | `vec` |
| `upsample_nearest2d` | `out` |
| `upsample_nearest2d` | `vec_out` |

## upsample_nearest2d_backward

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_nearest2d_backward` | `` |
| `upsample_nearest2d_backward` | `grad_input` |

## upsample_nearest3d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_nearest3d` | `` |
| `upsample_nearest3d` | `vec` |
| `upsample_nearest3d` | `out` |

## upsample_trilinear3d

| 重载变体 | 签名 |
| :--- | :--- |
| `upsample_trilinear3d` | `` |
| `upsample_trilinear3d` | `vec` |
| `upsample_trilinear3d` | `out` |

## var

| 重载变体 | 签名 |
| :--- | :--- |
| `var` | `` |
| `var` | `dim` |
| `var` | `correction` |
| `var` | `names_dim` |
| `var` | `names_out` |
| `var` | `out` |
| `var` | `correction_out` |
| `var` | `correction_names` |
| `var` | `correction_names_out` |

## var_mean

| 重载变体 | 签名 |
| :--- | :--- |
| `var_mean` | `` |
| `var_mean` | `dim` |
| `var_mean` | `correction` |
| `var_mean` | `names_dim` |
| `var_mean` | `correction_names` |
| `var_mean` | `correction_out` |

## vdot

| 重载变体 | 签名 |
| :--- | :--- |
| `vdot` | `` |
| `vdot` | `out` |

## view

| 重载变体 | 签名 |
| :--- | :--- |
| `view` | `` |
| `view` | `dtype` |

## view_as_complex

| 重载变体 | 签名 |
| :--- | :--- |
| `view_as_complex` | `` |

## view_as_real

| 重载变体 | 签名 |
| :--- | :--- |
| `view_as_real` | `` |

## view_copy

| 重载变体 | 签名 |
| :--- | :--- |
| `view_copy` | `` |
| `view_copy` | `dtype` |
| `view_copy` | `out` |
| `view_copy` | `dtype_out` |

## where

| 重载变体 | 签名 |
| :--- | :--- |
| `where` | `self` |
| `where` | `ScalarOther` |
| `where` | `ScalarSelf` |
| `where` | `Scalar` |
| `where` | `` |
| `where` | `self_out` |

## xlogy

| 重载变体 | 签名 |
| :--- | :--- |
| `xlogy` | `Tensor` |
| `xlogy` | `Scalar_Other` |
| `xlogy` | `Scalar_Self` |
| `xlogy` | `OutTensor` |
| `xlogy` | `OutScalar_Self` |
| `xlogy` | `OutScalar_Other` |

## xlogy_

| 重载变体 | 签名 |
| :--- | :--- |
| `xlogy_` | `Tensor` |
| `xlogy_` | `Scalar_Other` |

## zero

| 重载变体 | 签名 |
| :--- | :--- |
| `zero` | `` |
| `zero` | `out` |

## zero_

| 重载变体 | 签名 |
| :--- | :--- |
| `zero_` | `` |

## zeros

| 重载变体 | 签名 |
| :--- | :--- |
| `zeros` | `names` |
| `zeros` | `` |
| `zeros` | `names_out` |
| `zeros` | `out` |

## zeros_like

| 重载变体 | 签名 |
| :--- | :--- |
| `zeros_like` | `` |
| `zeros_like` | `out` |
