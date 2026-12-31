"""Vendor and quantized RNN operators (rnn family, CUDA + CANN)."""

from __future__ import annotations

import torch
import tilelang.language as T

from tachyon_ops.common import (
    ceildiv,
    config_key,
    flatten_tensor,
    normalize_backend,
    unflatten_tensor,
)
from tachyon_ops.flat import (
    Slot,
    alloc_slot_tensor,
    build_flat_prim_func,
    make_slots,
    run_flat_kernel,
)
from tachyon_ops.registry import OpCase, compare_values, register

from .core import (
    GATES,
    MODE_BY_ID,
    MODE_IDS,
    dims_of,
    forward_build_kernels,
    forward_run,
    reference_forward,
)


# ---------------------------------------------------------------------------
# Concatenation / packing kernels (TileLang copy kernels on both backends)
# ---------------------------------------------------------------------------


def _concat_macro(lengths, thr):
    n = len(lengths)
    total = sum(lengths)
    if n == 2:
        L0 = lengths[0]
        T0 = L0

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < total:
                if idx < T0:
                    O0[idx] = I0[idx]
                else:
                    O0[idx] = I1[idx - T0]
        return body
    if n == 4:
        L0, L1, L2, L3 = lengths
        T0 = L0
        T1 = L0 + L1
        T2 = L0 + L1 + L2

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < total:
                if idx < T0:
                    O0[idx] = I0[idx]
                else:
                    if idx < T1:
                        O0[idx] = I1[idx - T0]
                    else:
                        if idx < T2:
                            O0[idx] = I2[idx - T1]
                        else:
                            O0[idx] = I3[idx - T2]
        return body
    if n == 5:
        L0, L1, L2, L3, L4 = lengths
        T0 = L0
        T1 = L0 + L1
        T2 = L0 + L1 + L2
        T3 = L0 + L1 + L2 + L3

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < total:
                if idx < T0:
                    O0[idx] = I0[idx]
                else:
                    if idx < T1:
                        O0[idx] = I1[idx - T0]
                    else:
                        if idx < T2:
                            O0[idx] = I2[idx - T1]
                        else:
                            if idx < T3:
                                O0[idx] = I3[idx - T2]
                            else:
                                O0[idx] = I4[idx - T3]
        return body
    raise ValueError(f"unsupported concat segment count {n}")


def _concat_slots(lengths):
    return make_slots([Slot(int(L), "float32") for L in lengths], [Slot(int(sum(lengths)), "float32")])


def _concat_build_prim(backend, lengths, thr=256):
    backend = normalize_backend(backend)
    total = int(sum(lengths))
    grid = max(1, ceildiv(total, thr))
    return build_flat_prim_func(backend, _concat_slots(lengths), _concat_macro(lengths, thr), grid, thr)


def _run_concat(name, backend, lengths, tensors, thr=256):
    backend = normalize_backend(backend)
    device = tensors[0].device
    total = int(sum(lengths))
    grid = max(1, ceildiv(total, thr))
    slots = _concat_slots(lengths)
    buffers = [alloc_slot_tensor(s, device) for s in slots]
    for i, t in enumerate(tensors):
        buffers[i] = flatten_tensor(t)
    key = f"{name}|{config_key({'lengths': list(lengths), 'thr': thr})}|{backend}"
    run_flat_kernel(name, backend, key, slots, lambda: _concat_macro(lengths, thr), grid, thr, buffers)
    return buffers[8]


# ---------------------------------------------------------------------------
# miopen_rnn
# ---------------------------------------------------------------------------


def compare_miopen_rnn(actual, expected, cfg):
    if not isinstance(actual, (tuple, list)) or len(actual) != 5:
        return False, f"expected 5-tuple, got {type(actual).__name__}"
    if len(expected) != 5:
        return False, f"reference returned {len(expected)} values"
    for i in (0, 1, 2):
        ok, msg = compare_values(actual[i], expected[i], (1e-4, 1e-5))
        if not ok:
            return False, f"output[{i}]: {msg}"
    r = actual[3]
    er = expected[3]
    if not isinstance(r, torch.Tensor) or r.dtype != torch.uint8:
        return False, f"reserve output should be uint8 Tensor, got {type(r).__name__}/{getattr(r, 'dtype', None)}"
    if r.numel() != 0:
        return False, f"reserve expected empty for train=False, got numel {r.numel()}"
    ok, msg = compare_values(actual[4], expected[4], (0.0, 0.0))
    if not ok:
        return False, f"weight_buf: {msg}"
    return True, f"output/hy/cy match reference; reserve empty uint8; weight_buf concat exact ({actual[4].numel()} elems)"


def register_miopen_rnn():
    cfg = {
        "T": 3, "B": 2, "I": 4, "H": 5,
        "mode": 2,  # LSTM
        "weight_stride0": 4,
        "cx_present": True,
        "batch_first": False,
        "num_layers": 1,
        "bidirectional": False,
        "dropout": 0.0,
        "train": False,
        "threads": 32,
    }

    def make_inputs(device, c):
        Tn, B, I, H = dims_of(c)
        mode = MODE_BY_ID[int(c["mode"])]
        G = GATES[mode]
        x = torch.randn(Tn, B, I, dtype=torch.float32, device=device)
        h0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        c0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5 if c["cx_present"] else None
        w_ih = torch.randn(G * H, I, dtype=torch.float32, device=device) * 0.3
        w_hh = torch.randn(G * H, H, dtype=torch.float32, device=device) * 0.3
        b_ih = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        b_hh = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        weight = [w_ih, w_hh, b_ih, b_hh] if int(c["weight_stride0"]) >= 4 else [w_ih, w_hh]
        return {"input": x, "weight": weight, "hx": h0, "cx": c0}

    def reference(inputs, c):
        mode = MODE_BY_ID[int(c["mode"])]
        w = inputs["weight"]
        G = GATES[mode]
        H = int(c["H"])
        if int(c["weight_stride0"]) >= 4:
            b_ih, b_hh = w[2], w[3]
        else:
            b_ih = torch.zeros(G * H, dtype=torch.float32, device=w[0].device)
            b_hh = torch.zeros(G * H, dtype=torch.float32, device=w[0].device)
        out, hy, cy = reference_forward(mode, inputs["input"], inputs["hx"], inputs["cx"], w[0], w[1], b_ih, b_hh)
        device = inputs["input"].device
        reserve = torch.empty(0, dtype=torch.uint8, device=device)
        weight_buf = torch.cat([t.reshape(-1) for t in w])
        if cy is None:
            cy = torch.empty(0, dtype=torch.float32, device=device)
        return (out, hy, cy, reserve, weight_buf)

    def impl(inputs, c, backend):
        mode = MODE_BY_ID[int(c["mode"])]
        G = GATES[mode]
        Tn, B, I, H = dims_of(c)
        device = inputs["input"].device
        w = inputs["weight"]
        if int(c["weight_stride0"]) >= 4:
            b_ih, b_hh = w[2], w[3]
        else:
            b_ih = torch.zeros(G * H, dtype=torch.float32, device=device)
            b_hh = torch.zeros(G * H, dtype=torch.float32, device=device)
        out, hy, cy = forward_run(
            mode, c, backend, inputs["input"], w[0], w[1], b_ih, b_hh, inputs["hx"], inputs["cx"],
            op_name="miopen_rnn_" + mode,
        )
        if cy is None:
            cy = torch.empty(0, dtype=torch.float32, device=device)
        reserve = torch.empty(0, dtype=torch.uint8, device=device)
        lengths = [G * H * I, G * H * H, G * H, G * H] if int(c["weight_stride0"]) >= 4 else [G * H * I, G * H * H]
        weight_buf = _run_concat("miopen_weight_buf", backend, lengths, w)
        return (out, hy, cy, reserve, weight_buf)

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        mode = MODE_BY_ID[int(c["mode"])]
        G = GATES[mode]
        Tn, B, I, H = dims_of(c)
        lengths = [G * H * I, G * H * H, G * H, G * H] if int(c["weight_stride0"]) >= 4 else [G * H * I, G * H * H]
        return forward_build_kernels(mode, c, backend) + [_concat_build_prim(backend, lengths)]

    register(
        OpCase(
            name="tachyon_miopen_rnn",
            group="rnn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_miopen_rnn,
            cann_mode="kernel",
            notes=("MIOpen RNN equivalent math (aten::miopen_rnn unavailable on this build: 'ATen not compiled with MIOpen support'). "
                   "Verified case: mode=2 (LSTM), weight_stride0=4 ([w_ih,w_hh,b_ih,b_hh]), hx/cx=(1,2,5), 1 layer, unidirectional, "
                   "batch_first=False, dropout=0, train=False, batch_sizes=[], T=3 B=2 I=4 H=5. "
                   "Returns (output, hy, cy, empty uint8 reserve, weight_buf concat via TileLang copy kernel). "
                   "Limitations: modes 0/1/3 paths are implemented, but packed batch_sizes, dropout/train, multi-layer and bidirectional are not tested."),
        )
    )


# ---------------------------------------------------------------------------
# mkldnn_rnn_layer (forward, CPU ATen reference)
# ---------------------------------------------------------------------------


def compare_mkldnn_layer(actual, expected, cfg):
    if not isinstance(actual, (tuple, list)) or len(actual) != 4:
        return False, f"expected 4-tuple, got {type(actual).__name__}"
    for i in (0, 1, 2):
        ok, msg = compare_values(actual[i], expected[i], (1e-4, 1e-5))
        if not ok:
            return False, f"output[{i}]: {msg}"
    w = actual[3]
    if not isinstance(w, torch.Tensor) or w.dtype != torch.uint8:
        return False, f"workspace should be uint8 tensor, got {type(w).__name__}"
    return True, "output/hy/cy match CPU ATen mkldnn_rnn_layer (LSTM); workspace is opaque oneDNN scratch (impl returns empty uint8 placeholder)"


def register_mkldnn_rnn_layer():
    cfg = {
        "T": 3, "B": 2, "I": 4, "H": 5,
        "mode": 2,  # LSTM
        "reverse": False,
        "batch_sizes": [],
        "num_layers": 1,
        "has_biases": True,
        "bidirectional": False,
        "batch_first": False,
        "train": False,
        "threads": 32,
    }

    def make_inputs(device, c):
        Tn, B, I, H = dims_of(c)
        G = GATES["lstm"]
        x = torch.randn(Tn, B, I, dtype=torch.float32, device=device)
        w_ih = torch.randn(G * H, I, dtype=torch.float32, device=device) * 0.3
        w_hh = torch.randn(G * H, H, dtype=torch.float32, device=device) * 0.3
        b_ih = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        b_hh = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        hx = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        cx = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        return {"input": x, "weight0": w_ih, "weight1": w_hh, "weight2": b_ih, "weight3": b_hh, "hx_": hx, "cx_": cx}

    def reference(inputs, c):
        cpu = lambda t: t.detach().cpu()
        res = torch.ops.aten.mkldnn_rnn_layer(
            cpu(inputs["input"]), cpu(inputs["weight0"]), cpu(inputs["weight1"]), cpu(inputs["weight2"]),
            cpu(inputs["weight3"]), cpu(inputs["hx_"]), cpu(inputs["cx_"]),
            bool(c["reverse"]), list(c["batch_sizes"]), int(c["mode"]), int(c["H"]), int(c["num_layers"]),
            bool(c["has_biases"]), bool(c["bidirectional"]), bool(c["batch_first"]), bool(c["train"]),
        )
        return tuple(res)

    def impl(inputs, c, backend):
        device = inputs["input"].device
        out, hy, cy = forward_run(
            "lstm", c, backend, inputs["input"], inputs["weight0"], inputs["weight1"], inputs["weight2"],
            inputs["weight3"], inputs["hx_"], inputs["cx_"], op_name="mkldnn_rnn_layer",
        )
        return (out, hy, cy, torch.empty(0, dtype=torch.uint8, device=device))

    def build_kernels(c, backend):
        return forward_build_kernels("lstm", c, backend)

    register(
        OpCase(
            name="tachyon_mkldnn_rnn_layer",
            group="rnn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_mkldnn_layer,
            cann_mode="kernel",
            notes=("oneDNN LSTM layer math (aten::mkldnn_rnn_layer is CPU-only on this build, so the reference runs ATen on CPU). "
                   "Verified case: mode=2 (LSTM), reverse=False, batch_sizes=[], 1 layer, has_biases=True, unidirectional, "
                   "batch_first=False, train=False, T=3 B=2 I=4 H=5. Output/hy/cy compare numerically; "
                   "workspace is opaque oneDNN scratch and is returned as an empty uint8 placeholder (not reproduced)."),
        )
    )


# ---------------------------------------------------------------------------
# mkldnn_rnn_layer_backward (CPU ATen reference; recompute + 2 reverse kernels)
# ---------------------------------------------------------------------------


def _pack_lengths(cfg):
    Tn, B, I, H = dims_of(cfg)
    BH = B * H
    return [Tn * BH, BH, BH, BH, BH]


def _pack_offsets(cfg):
    Tn, B, I, H = dims_of(cfg)
    BH = B * H
    go_off = 0
    h0_off = Tn * BH
    c0_off = h0_off + BH
    ghy_off = c0_off + BH
    gcy_off = ghy_off + BH
    return go_off, h0_off, c0_off, ghy_off, gcy_off


def _bwd_a_slots(cfg):
    Tn, B, I, H = dims_of(cfg)
    BH = B * H
    total = sum(_pack_lengths(cfg))
    ins = [
        Slot(Tn * B * I, "float32"),
        Slot(4 * H * I, "float32"),
        Slot(4 * H * H, "float32"),
        Slot(4 * H, "float32"),
        Slot(4 * H, "float32"),
        Slot(Tn * BH, "float32"),
        Slot(Tn * BH, "float32"),
        Slot(total, "float32"),
    ]
    outs = [
        Slot(Tn * B * I, "float32"),
        Slot(Tn * B * 4 * H, "float32"),
        Slot(BH, "float32"),
        Slot(BH, "float32"),
    ]
    return ins, outs


def _bwd_b_slots(cfg):
    Tn, B, I, H = dims_of(cfg)
    BH = B * H
    total = sum(_pack_lengths(cfg))
    ins = [
        Slot(Tn * B * I, "float32"),
        Slot(Tn * BH, "float32"),
        Slot(Tn * B * 4 * H, "float32"),
        Slot(total, "float32"),
    ]
    outs = [
        Slot(4 * H * I, "float32"),
        Slot(4 * H * H, "float32"),
        Slot(4 * H, "float32"),
        Slot(4 * H, "float32"),
    ]
    return ins, outs


def _bwd_a_macro(cfg):
    Tn, B, I, H = dims_of(cfg)
    go_off, h0_off, c0_off, ghy_off, gcy_off = _pack_offsets(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        for bb in T.serial(B):
            for hh0 in T.serial(H):
                O2[bb * H + hh0] = I7[ghy_off + bb * H + hh0]
                O3[bb * H + hh0] = I7[gcy_off + bb * H + hh0]
            for tb in T.serial(Tn):
                t = Tn - 1 - tb
                for hh in T.serial(H):
                    i_pre = T.alloc_var("float32")
                    i_pre = I3[hh] + I4[hh]
                    for ii1 in T.serial(I):
                        i_pre = i_pre + I0[(t * B + bb) * I + ii1] * I1[hh * I + ii1]
                    for kk1 in T.serial(H):
                        hv1 = T.alloc_var("float32")
                        if t == 0:
                            hv1 = I7[h0_off + bb * H + kk1]
                        else:
                            hv1 = I5[((t - 1) * B + bb) * H + kk1]
                        i_pre = i_pre + hv1 * I2[hh * H + kk1]
                    iv = T.sigmoid(i_pre)
                    f_pre = T.alloc_var("float32")
                    f_pre = I3[H + hh] + I4[H + hh]
                    for ii2 in T.serial(I):
                        f_pre = f_pre + I0[(t * B + bb) * I + ii2] * I1[(H + hh) * I + ii2]
                    for kk2 in T.serial(H):
                        hv2 = T.alloc_var("float32")
                        if t == 0:
                            hv2 = I7[h0_off + bb * H + kk2]
                        else:
                            hv2 = I5[((t - 1) * B + bb) * H + kk2]
                        f_pre = f_pre + hv2 * I2[(H + hh) * H + kk2]
                    fv = T.sigmoid(f_pre)
                    g_pre = T.alloc_var("float32")
                    g_pre = I3[2 * H + hh] + I4[2 * H + hh]
                    for ii3 in T.serial(I):
                        g_pre = g_pre + I0[(t * B + bb) * I + ii3] * I1[(2 * H + hh) * I + ii3]
                    for kk3 in T.serial(H):
                        hv3 = T.alloc_var("float32")
                        if t == 0:
                            hv3 = I7[h0_off + bb * H + kk3]
                        else:
                            hv3 = I5[((t - 1) * B + bb) * H + kk3]
                        g_pre = g_pre + hv3 * I2[(2 * H + hh) * H + kk3]
                    gv = T.tanh(g_pre)
                    o_pre = T.alloc_var("float32")
                    o_pre = I3[3 * H + hh] + I4[3 * H + hh]
                    for ii4 in T.serial(I):
                        o_pre = o_pre + I0[(t * B + bb) * I + ii4] * I1[(3 * H + hh) * I + ii4]
                    for kk4 in T.serial(H):
                        hv4 = T.alloc_var("float32")
                        if t == 0:
                            hv4 = I7[h0_off + bb * H + kk4]
                        else:
                            hv4 = I5[((t - 1) * B + bb) * H + kk4]
                        o_pre = o_pre + hv4 * I2[(3 * H + hh) * H + kk4]
                    ov = T.sigmoid(o_pre)
                    cv_prev = T.alloc_var("float32")
                    if t == 0:
                        cv_prev = I7[c0_off + bb * H + hh]
                    else:
                        cv_prev = I6[((t - 1) * B + bb) * H + hh]
                    ct = I6[(t * B + bb) * H + hh]
                    tc = T.tanh(ct)
                    dh_old = O2[bb * H + hh]
                    dc_old = O3[bb * H + hh]
                    dh = I7[go_off + (t * B + bb) * H + hh] + dh_old
                    dc = dc_old + dh * ov * (1.0 - tc * tc)
                    di = dc * gv * iv * (1.0 - iv)
                    df = dc * cv_prev * fv * (1.0 - fv)
                    dg = dc * iv * (1.0 - gv * gv)
                    do = dh * tc * ov * (1.0 - ov)
                    base = ((t * B + bb) * 4) * H + hh
                    O1[base] = di
                    O1[base + H] = df
                    O1[base + 2 * H] = dg
                    O1[base + 3 * H] = do
                    O3[bb * H + hh] = dc * fv
                for hh2 in T.serial(H):
                    acc = T.alloc_var("float32")
                    acc = 0.0
                    for gate in T.serial(4):
                        for kk5 in T.serial(H):
                            acc = acc + O1[(((t * B + bb) * 4 + gate) * H) + kk5] * I2[(gate * H + kk5) * H + hh2]
                    O2[bb * H + hh2] = acc
                for ii5 in T.serial(I):
                    accx = T.alloc_var("float32")
                    accx = 0.0
                    for gate2 in T.serial(4):
                        for kk6 in T.serial(H):
                            accx = accx + O1[(((t * B + bb) * 4 + gate2) * H) + kk6] * I1[(gate2 * H + kk6) * I + ii5]
                    O0[(t * B + bb) * I + ii5] = accx
    return body


def _bwd_b_macro(cfg):
    Tn, B, I, H = dims_of(cfg)
    go_off, h0_off, c0_off, ghy_off, gcy_off = _pack_offsets(cfg)

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        for gate in T.serial(4):
            for hh in T.serial(H):
                acc_b = T.alloc_var("float32")
                acc_b = 0.0
                for tb in T.serial(Tn):
                    for bb in T.serial(B):
                        acc_b = acc_b + I2[((tb * B + bb) * 4 + gate) * H + hh]
                O2[gate * H + hh] = acc_b
                O3[gate * H + hh] = acc_b
                for ii in T.serial(I):
                    acc_w = T.alloc_var("float32")
                    acc_w = 0.0
                    for tw in T.serial(Tn):
                        for bw in T.serial(B):
                            acc_w = acc_w + I2[((tw * B + bw) * 4 + gate) * H + hh] * I0[(tw * B + bw) * I + ii]
                    O0[(gate * H + hh) * I + ii] = acc_w
                for kk in T.serial(H):
                    acc_h = T.alloc_var("float32")
                    acc_h = 0.0
                    for th in T.serial(Tn):
                        for bh in T.serial(B):
                            hp = T.alloc_var("float32")
                            if th == 0:
                                hp = I3[h0_off + bh * H + kk]
                            else:
                                hp = I1[((th - 1) * B + bh) * H + kk]
                            acc_h = acc_h + I2[((th * B + bh) * 4 + gate) * H + hh] * hp
                    O1[(gate * H + hh) * H + kk] = acc_h
    return body


def compare_mkldnn_backward(actual, expected, cfg):
    if not isinstance(actual, (tuple, list)) or len(actual) != 7:
        return False, f"expected 7-tuple, got {type(actual).__name__}"
    names = ["grad_input", "grad_weight_ih", "grad_weight_hh", "grad_bias_ih", "grad_bias_hh", "grad_hx", "grad_cx"]
    details = []
    for i in range(7):
        ok, msg = compare_values(actual[i], expected[i], (1e-4, 1e-5))
        if not ok:
            return False, f"{names[i]}: {msg}"
        details.append(f"{names[i]} ok ({msg})")
    return True, "; ".join(details)


def register_mkldnn_rnn_layer_backward():
    cfg = {
        "T": 3, "B": 2, "I": 4, "H": 5,
        "mode": 2,  # LSTM
        "reverse": False,
        "batch_sizes": [],
        "num_layers": 1,
        "has_biases": True,
        "bidirectional": False,
        "batch_first": False,
        "train": False,
        "threads": 32,
        "pack_threads": 256,
    }

    def make_inputs(device, c):
        Tn, B, I, H = dims_of(c)
        G = GATES["lstm"]
        x = torch.randn(Tn, B, I, dtype=torch.float32, device=device)
        w_ih = torch.randn(G * H, I, dtype=torch.float32, device=device) * 0.3
        w_hh = torch.randn(G * H, H, dtype=torch.float32, device=device) * 0.3
        b_ih = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        b_hh = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
        h0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        c0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        grad_output = torch.randn(Tn, B, H, dtype=torch.float32, device=device)
        # Note: no torch.no_grad() here - CPU oneDNN returns a None workspace under no_grad.
        out_cpu, hy_cpu, cy_cpu, ws_cpu = torch.ops.aten.mkldnn_rnn_layer(
            x.detach().cpu(), w_ih.detach().cpu(), w_hh.detach().cpu(), b_ih.detach().cpu(), b_hh.detach().cpu(),
            h0.detach().cpu(), c0.detach().cpu(), False, [], 2, H, 1, True, False, False, False,
        )
        return {
            "input": x,
            "weight1": w_ih,
            "weight2": w_hh,
            "weight3": b_ih,
            "weight4": b_hh,
            "hx_": h0,
            "cx_tmp": c0,
            "output": out_cpu.to(device),
            "hy_": hy_cpu.to(device),
            "cy_": cy_cpu.to(device),
            "grad_output": grad_output,
            "grad_hy": None,
            "grad_cy": None,
            "workspace": ws_cpu,
        }

    def reference(inputs, c):
        cpu = lambda t: t.detach().cpu() if isinstance(t, torch.Tensor) else None
        res = torch.ops.aten.mkldnn_rnn_layer_backward(
            cpu(inputs["input"]), cpu(inputs["weight1"]), cpu(inputs["weight2"]), cpu(inputs["weight3"]),
            cpu(inputs["weight4"]), cpu(inputs["hx_"]), cpu(inputs["cx_tmp"]), cpu(inputs["output"]),
            cpu(inputs["hy_"]), cpu(inputs["cy_"]), cpu(inputs["grad_output"]), cpu(inputs["grad_hy"]),
            cpu(inputs["grad_cy"]), bool(c["reverse"]), int(c["mode"]), int(c["H"]), int(c["num_layers"]),
            bool(c["has_biases"]), bool(c["train"]), bool(c["bidirectional"]), list(c["batch_sizes"]),
            bool(c["batch_first"]), cpu(inputs["workspace"]),
        )
        return tuple(res)

    def impl(inputs, c, backend):
        backend = normalize_backend(backend)
        Tn, B, I, H = dims_of(c)
        BH = B * H
        device = inputs["input"].device
        x = inputs["input"]
        w_ih = inputs["weight1"]
        w_hh = inputs["weight2"]
        b_ih = inputs["weight3"]
        b_hh = inputs["weight4"]
        h0 = inputs["hx_"]
        c0 = inputs["cx_tmp"]
        go = inputs["grad_output"]
        ghy = inputs["grad_hy"]
        gcy = inputs["grad_cy"]
        if ghy is None:
            ghy = torch.zeros((1, B, H), dtype=torch.float32, device=device)
        if gcy is None:
            gcy = torch.zeros((1, B, H), dtype=torch.float32, device=device)
        # 1) forward recompute with TileLang timestep kernels
        h_seq, _, _, c_seq = forward_run(
            "lstm", c, backend, x, w_ih, w_hh, b_ih, b_hh, h0, c0, op_name="mkldnn_bwd_fwd", full_c=True,
        )
        # 2) pack [grad_output, h0, c0, grad_hy, grad_cy] with a TileLang copy kernel
        lengths = _pack_lengths(c)
        total = int(sum(lengths))
        thr_p = int(c.get("pack_threads", 256))
        packed = _run_concat("mkldnn_bwd_pack", backend, lengths, [go, h0, c0, ghy, gcy], thr=thr_p)
        # 3) backward pass A: grad_x, digates, grad_hx, grad_cx
        in_a, out_a = _bwd_a_slots(c)
        slots_a = make_slots(in_a, out_a)
        buf_a = [alloc_slot_tensor(s, device) for s in slots_a]
        buf_a[0] = flatten_tensor(x)
        buf_a[1] = flatten_tensor(w_ih)
        buf_a[2] = flatten_tensor(w_hh)
        buf_a[3] = flatten_tensor(b_ih)
        buf_a[4] = flatten_tensor(b_hh)
        buf_a[5] = flatten_tensor(h_seq)
        buf_a[6] = flatten_tensor(c_seq)
        buf_a[7] = packed
        key_a = f"mkldnn_bwd_a|{config_key(c)}|{backend}"
        run_flat_kernel("mkldnn_bwd_a", backend, key_a, slots_a, lambda: _bwd_a_macro(c), 1, 1, buf_a)
        # 4) backward pass B: parameter gradients
        in_b, out_b = _bwd_b_slots(c)
        slots_b = make_slots(in_b, out_b)
        buf_b = [alloc_slot_tensor(s, device) for s in slots_b]
        buf_b[0] = flatten_tensor(x)
        buf_b[1] = flatten_tensor(h_seq)
        buf_b[2] = buf_a[9]
        buf_b[3] = packed
        key_b = f"mkldnn_bwd_b|{config_key(c)}|{backend}"
        run_flat_kernel("mkldnn_bwd_b", backend, key_b, slots_b, lambda: _bwd_b_macro(c), 1, 1, buf_b)
        grad_x = unflatten_tensor(buf_a[8], (Tn, B, I), "float32")
        grad_w_ih = unflatten_tensor(buf_b[8], (4 * H, I), "float32")
        grad_w_hh = unflatten_tensor(buf_b[9], (4 * H, H), "float32")
        grad_b_ih = unflatten_tensor(buf_b[10], (4 * H,), "float32")
        grad_b_hh = unflatten_tensor(buf_b[11], (4 * H,), "float32")
        grad_hx = unflatten_tensor(buf_a[10], (1, B, H), "float32")
        grad_cx = unflatten_tensor(buf_a[11], (1, B, H), "float32")
        return (grad_x, grad_w_ih, grad_w_hh, grad_b_ih, grad_b_hh, grad_hx, grad_cx)

    def build_kernels(c, backend):
        backend = normalize_backend(backend)
        lengths = _pack_lengths(c)
        thr_p = int(c.get("pack_threads", 256))
        pack_prim = _concat_build_prim(backend, lengths, thr_p)
        in_a, out_a = _bwd_a_slots(c)
        prim_a = build_flat_prim_func(backend, make_slots(in_a, out_a), _bwd_a_macro(c), 1, 1)
        in_b, out_b = _bwd_b_slots(c)
        prim_b = build_flat_prim_func(backend, make_slots(in_b, out_b), _bwd_b_macro(c), 1, 1)
        return forward_build_kernels("lstm", c, backend) + [pack_prim, prim_a, prim_b]

    register(
        OpCase(
            name="tachyon_mkldnn_rnn_layer_backward",
            group="rnn",
            config=cfg,
            make_inputs=make_inputs,
            reference=reference,
            impl=impl,
            build_kernels=build_kernels,
            compare=compare_mkldnn_backward,
            cann_mode="kernel",
            notes=("oneDNN LSTM layer backward (CPU ATen reference; fixture forward state/workspace prepared in make_inputs). "
                   "Verified case: mode=2 (LSTM), reverse=False, batch_sizes=[], 1 layer, has_biases=True, unidirectional, "
                   "batch_first=False, train=False, T=3 B=2 I=4 H=5, grad_hy=None, grad_cy=None. "
                   "Implementation composes TileLang kernels: forward recompute, gradient packing, reverse-pass A "
                   "(grad_input, digates, grad_hx, grad_cx) and pass B (weight/bias grads). "
                   "The opaque oneDNN workspace input is accepted but not consumed because forward states are recomputed."),
        )
    )


# ---------------------------------------------------------------------------
# Quantized GRU / LSTM (legacy Tensor[] parameter layout, quantized weights)
# ---------------------------------------------------------------------------


def _dequant_slots(cfg, mode):
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    ins = [
        Slot(G * H * I, "int8"),
        Slot(1, "float32"),
        Slot(1, "float32"),
        Slot(G * H * H, "int8"),
        Slot(1, "float32"),
        Slot(1, "float32"),
    ]
    outs = [Slot(G * H * I, "float32"), Slot(G * H * H, "float32")]
    return ins, outs


def _dequant_macro(cfg, mode):
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    n_ih = G * H * I
    n_hh = G * H * H
    thr = int(cfg.get("threads", 256))

    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < n_ih:
            O0[idx] = (T.cast(I0[idx], "float32") - I2[0]) * I1[0]
        if idx < n_hh:
            O1[idx] = (T.cast(I3[idx], "float32") - I5[0]) * I4[0]
    return body


def _dequant_build_prim(backend, cfg, mode):
    backend = normalize_backend(backend)
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    thr = int(cfg.get("threads", 256))
    n_ih = G * H * I
    n_hh = G * H * H
    grid = max(1, ceildiv(max(n_ih, n_hh), thr))
    in_s, out_s = _dequant_slots(cfg, mode)
    return build_flat_prim_func(backend, make_slots(in_s, out_s), _dequant_macro(cfg, mode), grid, thr)


def _dequantize_tensor(qt, device):
    """Extract int8 payload + per-tensor quant params (host metadata + device tensors)."""
    qdata = qt.int_repr().to(device=device).contiguous().reshape(-1)
    scale = torch.tensor([float(qt.q_scale())], dtype=torch.float32, device=device)
    zp = torch.tensor([float(qt.q_zero_point())], dtype=torch.float32, device=device)
    return qdata, scale, zp


def _dequantize_ref(qt):
    return (qt.int_repr().to(torch.float32) - float(qt.q_zero_point())) * float(qt.q_scale())


def register_quantized_rnns():
    for name, mode in (("tachyon_quantized_gru", "gru"), ("tachyon_quantized_lstm", "lstm")):
        cfg = {
            "T": 3, "B": 2, "I": 4, "H": 5,
            "threads": 256,
            "scales": [0.02, 0.02],
            "zero_points": [0, 1],
            "quant_dtype": "qint8",
        }
        G = GATES[mode]

        def make_inputs(device, c, mode=mode, G=G):
            Tn, B, I, H = dims_of(c)
            x = torch.randn(Tn, B, I, dtype=torch.float32, device=device)
            h0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
            w_ih = torch.randn(G * H, I, dtype=torch.float32, device=device) * 0.3
            w_hh = torch.randn(G * H, H, dtype=torch.float32, device=device) * 0.3
            b_ih = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
            b_hh = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
            s_ih, s_hh = c["scales"]
            z_ih, z_hh = c["zero_points"]
            q_ih = torch.quantize_per_tensor(w_ih, float(s_ih), int(z_ih), torch.qint8)
            q_hh = torch.quantize_per_tensor(w_hh, float(s_hh), int(z_hh), torch.qint8)
            params = [q_ih, q_hh, b_ih, b_hh]
            if mode == "lstm":
                c0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
                return {"input": x, "hx": [h0, c0], "params": params}
            return {"input": x, "hx": h0, "params": params}

        def reference(inputs, c, mode=mode):
            p = inputs["params"]
            w_ih = _dequantize_ref(p[0])
            w_hh = _dequantize_ref(p[1])
            hx = inputs["hx"]
            if mode == "lstm":
                out, hy, cy = reference_forward(mode, inputs["input"], hx[0], hx[1], w_ih, w_hh, p[2], p[3])
                return (out, hy, cy)
            out, hy, _ = reference_forward(mode, inputs["input"], hx, None, w_ih, w_hh, p[2], p[3])
            return (out, hy)

        def impl(inputs, c, backend, mode=mode, G=G, name=name):
            backend = normalize_backend(backend)
            Tn, B, I, H = dims_of(c)
            device = inputs["input"].device
            p = inputs["params"]
            q_ih, q_hh, b_ih, b_hh = p
            qd_ih, sc_ih, zp_ih = _dequantize_tensor(q_ih, device)
            qd_hh, sc_hh, zp_hh = _dequantize_tensor(q_hh, device)
            # TileLang dequantization kernel: w = (q - zero_point) * scale
            in_s, out_s = _dequant_slots(c, mode)
            slots = make_slots(in_s, out_s)
            n_ih = G * H * I
            n_hh = G * H * H
            thr = int(c.get("threads", 256))
            grid = max(1, ceildiv(max(n_ih, n_hh), thr))
            buffers = [alloc_slot_tensor(s, device) for s in slots]
            buffers[0] = qd_ih
            buffers[1] = sc_ih
            buffers[2] = zp_ih
            buffers[3] = qd_hh
            buffers[4] = sc_hh
            buffers[5] = zp_hh
            key = f"{name}_dequant|{config_key(c)}|{backend}"
            run_flat_kernel(name + "_dequant", backend, key, slots, lambda: _dequant_macro(c, mode), grid, thr, buffers)
            dq_ih = buffers[8]
            dq_hh = buffers[9]
            hx = inputs["hx"]
            if mode == "lstm":
                out, hy, cy = forward_run(
                    mode, c, backend, inputs["input"], dq_ih, dq_hh, b_ih, b_hh, hx[0], hx[1], op_name=name + "_fwd",
                )
                return (out, hy, cy)
            out, hy, _ = forward_run(
                mode, c, backend, inputs["input"], dq_ih, dq_hh, b_ih, b_hh, hx, None, op_name=name + "_fwd",
            )
            return (out, hy)

        def build_kernels(c, backend, mode=mode):
            backend = normalize_backend(backend)
            return [_dequant_build_prim(backend, c, mode)] + forward_build_kernels(mode, c, backend)

        register(
            OpCase(
                name=name,
                group="rnn",
                config=cfg,
                make_inputs=make_inputs,
                reference=reference,
                impl=impl,
                build_kernels=build_kernels,
                cann_mode="kernel",
                notes=("Legacy quantized RNN equivalent math (aten::quantized_gru/quantized_lstm.input_legacy raise "
                       "'List[Tensor] for parameters is no longer supported' in torch 2.11; the .input overload needs "
                       "TorchBind CellParamsBase[] objects not constructible from Python). "
                       "Test case: T=3 B=2 I=4 H=5, 1 layer, unidirectional, batch_first=False, has_biases=True, train=False, "
                       "float32 input/output, per-tensor qint8 weights and float biases in legacy Tensor[] layout "
                       "[w_ih_q, w_hh_q, b_ih, b_hh], scales [0.02, 0.02], zero points [0, 1]. "
                       "Implementation dequantizes weights with a TileLang kernel: w=(q-zp)*scale, then runs the shared "
                       "TileLang RNN forward kernels; reference is the equivalent dequantized PyTorch recurrence. "
                       "Limitations: only the documented 1-layer unidirectional float-output dequantized semantics are tested."),
            )
        )


def register_all():
    register_miopen_rnn()
    register_mkldnn_rnn_layer()
    register_mkldnn_rnn_layer_backward()
    register_quantized_rnns()
