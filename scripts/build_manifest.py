#!/usr/bin/env python3
"""Build ops_manifest.json from docs/OPS.md with family assignments."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read_names():
    ops_md = ROOT / "docs" / "OPS.md"
    if not ops_md.exists():
        raise SystemExit(
            "docs/OPS.md not found: it is a workspace-local document that is not committed to Git. "
            "The generated ops_manifest.json is committed and used by all scripts/tests."
        )
    text = ops_md.read_text(encoding="utf-8")
    names = [n.strip() for n in re.findall(r"^## (.+)$", text, re.M)]
    return [n for n in names if n not in ("统计概览", "目录")]

def classify(names):
    groups = {}
    def add(g, *items):
        groups.setdefault(g, set()).update(items)

    add('special', 'digamma','digamma_','erf','erf_','erfc','erfc_','erfinv','erfinv_','i0','i0_','lgamma','lgamma_','mvlgamma','mvlgamma_','polygamma','igamma','igamma_','igammac','igammac_')
    add('special', *[n for n in names if n.startswith('special_')])
    add('special', 'complex','polar','angle','imag','real','conj','conj_physical','conj_physical_','sgn','sgn_')
    add('reduction', 'all','amax','amin','aminmax','any','argmax','argmin','count_nonzero','cummax','cummin','cumprod','cumprod_','cumsum','cumsum_','histc','kthvalue','logcumsumexp','logsumexp','max','mean','median','min','mode','nanmedian','nansum','norm','prod','renorm','renorm_','sort','std','std_mean','sum','topk','trace','unique_consecutive','unique_dim','var','var_mean','linalg_vector_norm','bincount','bucketize','searchsorted','isin','segment_reduce','pdist','pairwise_distance','dist')
    add('matmul', 'addbmm','addbmm_','addmm','addmm_','addmv','addmv_','addr','baddbmm','baddbmm_','bmm','dot','linear','linear_backward','matmul','mm','mv','vdot')
    add('linalg', 'cholesky','cholesky_inverse','cholesky_solve','linalg_cholesky_ex','linalg_cross','linalg_eig','linalg_eigvals','linalg_householder_product','linalg_inv_ex','linalg_ldl_factor_ex','linalg_ldl_solve','linalg_lu','linalg_lu_factor_ex','linalg_lu_solve','linalg_matrix_exp','linalg_qr','linalg_solve_triangular','lu_unpack','ormqr','svd','triangular_solve')
    add('fft', *[n for n in names if n.startswith('fft_')], 'stft','istft')
    add('spatial', 'adaptive_max_pool2d','adaptive_max_pool2d_backward','adaptive_max_pool3d','adaptive_max_pool3d_backward','avg_pool2d','avg_pool2d_backward','avg_pool3d','avg_pool3d_backward','channel_shuffle','col2im','constant_pad_nd','conv2d','convolution','convolution_backward','fractional_max_pool2d','grid_sampler_2d','grid_sampler_2d_backward','grid_sampler_3d','grid_sampler_3d_backward','im2col','max_pool2d_with_indices','max_pool2d_with_indices_backward','max_pool3d_with_indices','max_pool3d_with_indices_backward','max_unpool2d','max_unpool3d','pad_sequence','pixel_shuffle','pixel_unshuffle','reflection_pad1d','reflection_pad1d_backward','reflection_pad2d','reflection_pad2d_backward','reflection_pad3d','reflection_pad3d_backward','replication_pad1d','replication_pad1d_backward','replication_pad2d','replication_pad2d_backward','replication_pad3d','replication_pad3d_backward','unfold','unfold_backward','unfold_copy','upsample_linear1d','upsample_nearest1d','upsample_nearest2d','upsample_nearest2d_backward','upsample_bilinear2d','upsample_bicubic2d','upsample_nearest3d','upsample_trilinear3d','affine_grid_generator')
    add('nn', 'batch_norm_backward','binary_cross_entropy','binary_cross_entropy_backward','binary_cross_entropy_with_logits','cudnn_batch_norm','cudnn_batch_norm_backward','embedding','embedding_dense_backward','hinge_embedding_loss','huber_loss','huber_loss_backward','log_sigmoid_forward','log_sigmoid_backward','margin_ranking_loss','miopen_batch_norm','miopen_batch_norm_backward','mse_loss','mse_loss_backward','multi_margin_loss','multilabel_margin_loss_forward','native_batch_norm','native_batch_norm_backward','native_group_norm','native_group_norm_backward','native_layer_norm','native_layer_norm_backward','nll_loss','nll_loss2d_backward','nll_loss2d_forward','nll_loss_backward','nll_loss_forward','smooth_l1_loss','smooth_l1_loss_backward','soft_margin_loss','soft_margin_loss_backward','glu','glu_backward')
    add('random', 'bernoulli','bernoulli_','cauchy','cauchy_','exponential','exponential_','geometric','geometric_','log_normal','log_normal_','multinomial','normal','normal_','poisson','rand','rand_like','randint','randint_like','randn','randn_like','randperm','uniform','uniform_','dropout','native_dropout','native_dropout_backward','alpha_dropout','rrelu_with_noise','rrelu_with_noise_','rrelu_with_noise_backward','rrelu_with_noise_functional')
    add('rnn', 'gru','lstm','miopen_rnn','mkldnn_rnn_layer','mkldnn_rnn_layer_backward','quantized_gru','quantized_lstm','rnn_relu','rnn_tanh')
    add('meta', 'alias','alias_copy','arange','as_strided','as_strided_','as_strided_copy','as_strided_scatter','broadcast_tensors','clone','copy','copy_','dense_dim','detach','dim','empty','empty_like','empty_permuted','empty_strided','expand','expand_copy','eye','fill','fill_','full','full_like','is_coalesced','is_complex','is_contiguous','is_non_overlapping_and_dense','is_pinned','is_same_size','is_strides_like_format','item','lift','lift_fresh','lift_fresh_copy','linspace','logspace','meshgrid','name','new_empty','new_empty_strided','new_full','new_ones','new_zeros','numel','ones','ones_like','permute','permute_copy','pin_memory','reshape','resize','resize_as','resize_as_','scalar_tensor','set_','size','sparse_dim','storage_offset','stride','squeeze','squeeze_copy','sym_constrain_range','sym_constrain_range_for_size','sym_numel','sym_size','sym_storage_offset','sym_stride','t','t_','t_copy','to','transpose','transpose_','transpose_copy','unsqueeze','unsqueeze_','unsqueeze_copy','view','view_as_complex','view_as_real','view_copy','zero','zero_','zeros','zeros_like')
    add('indexing', 'block_diag','cat','diag','diag_embed','diagonal','diagonal_backward','diagonal_copy','diagonal_scatter','flip','gather','index','index_add','index_add_','index_copy','index_copy_','index_fill','index_fill_','index_put','index_put_','index_reduce','index_reduce_','index_select','masked_fill','masked_fill_','masked_scatter','masked_scatter_','masked_scatter_backward','masked_select','narrow','narrow_copy','nonzero','nonzero_numpy','nonzero_static','repeat','repeat_interleave','roll','rot90','scatter','scatter_','scatter_add','scatter_add_','scatter_reduce','scatter_reduce_','select','select_backward','select_scatter','slice','slice_backward','slice_scatter','split','split_with_sizes','split_with_sizes_copy','stack','take','tensor_split','tril','tril_','tril_indices','triu','triu_','triu_indices','unbind','unbind_copy','unsafe_chunk','unsafe_split','unsafe_split_with_sizes')

    assigned = set()
    for g, items in groups.items():
        unknown = items - set(names)
        if unknown:
            raise SystemExit(f"unknown names in {g}: {sorted(unknown)}")
        assigned |= items
    groups['elementwise'] = set(names) - assigned
    for g in sorted(groups):
        for n in groups[g]:
            if n not in names:
                raise SystemExit(f"unknown {n}")
    return groups

PREFIX = "tachyon_"


def main():
    names = read_names()
    groups = classify(names)
    out = []
    for name in names:
        g = next(g for g, items in groups.items() if name in items)
        out.append({"name": f"{PREFIX}{name}", "group": g, "status": "pending"})
    manifest = {
        "project": "TachyonOps",
        "project_zh": "超光算子库",
        "package": "tachyon_ops",
        "version": "0.2.1",
        "operator_prefix": PREFIX,
        "source": "docs/OPS.md",
        "total": len(out),
        "groups": {g: len(items) for g, items in sorted(groups.items())},
        "ops": out,
    }
    path = ROOT / "ops_manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(out)} ops)")
    for g, cnt in manifest["groups"].items():
        print(f"  {g:12s} {cnt}")

if __name__ == "__main__":
    main()