"""Shared RNN forward machinery for the rnn family (CUDA + CANN)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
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
from tachyon_ops.registry import OpCase, register

# Enumerations match ATen / cuDNN / MIOpen / oneDNN.
MODE_IDS = {"rnn_relu": 0, "rnn_tanh": 1, "lstm": 2, "gru": 3}
MODE_BY_ID = {v: k for k, v in MODE_IDS.items()}
GATES = {"rnn_relu": 1, "rnn_tanh": 1, "lstm": 4, "gru": 3}


def dims_of(cfg):
    return int(cfg["T"]), int(cfg["B"]), int(cfg["I"]), int(cfg["H"])


def rnn_threads(cfg, B, H):
    if "threads" in cfg:
        return int(cfg["threads"])
    return max(32, int(B) * int(H))


def forward_slots(mode, cfg):
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    ins = [
        Slot(Tn * B * I, "float32"),
        Slot(G * H * I, "float32"),
        Slot(G * H * H, "float32"),
        Slot(G * H, "float32"),
        Slot(G * H, "float32"),
        Slot(B * H, "float32"),
    ]
    if mode == "lstm":
        ins.append(Slot(B * H, "float32"))
    outs = [Slot(B * H, "float32")]
    if mode == "lstm":
        outs.append(Slot(B * H, "float32"))
    return ins, outs


def make_forward_macro(mode, cfg, t):
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    thr = rnn_threads(cfg, B, H)
    BH = B * H

    if mode in ("rnn_relu", "rnn_tanh"):
        act = (lambda v: T.max(v, 0.0)) if mode == "rnn_relu" else (lambda v: T.tanh(v))

        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < BH:
                bb = idx // H
                hh = idx % H
                pre = T.alloc_var("float32")
                pre = I3[hh] + I4[hh]
                for ii in T.serial(I):
                    pre = pre + I0[(t * B + bb) * I + ii] * I1[hh * I + ii]
                for kk in T.serial(H):
                    pre = pre + I5[bb * H + kk] * I2[hh * H + kk]
                O0[idx] = act(pre)
        return body

    if mode == "gru":
        @T.macro
        def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
            idx = bx * thr + tid
            if idx < BH:
                bb = idx // H
                hh = idx % H
                r_pre = T.alloc_var("float32")
                r_pre = I3[hh] + I4[hh]
                for ii1 in T.serial(I):
                    r_pre = r_pre + I0[(t * B + bb) * I + ii1] * I1[hh * I + ii1]
                for kk1 in T.serial(H):
                    r_pre = r_pre + I5[bb * H + kk1] * I2[hh * H + kk1]
                rv = T.sigmoid(r_pre)
                z_pre = T.alloc_var("float32")
                z_pre = I3[H + hh] + I4[H + hh]
                for ii2 in T.serial(I):
                    z_pre = z_pre + I0[(t * B + bb) * I + ii2] * I1[(H + hh) * I + ii2]
                for kk2 in T.serial(H):
                    z_pre = z_pre + I5[bb * H + kk2] * I2[(H + hh) * H + kk2]
                zv = T.sigmoid(z_pre)
                in_pre = T.alloc_var("float32")
                in_pre = I3[2 * H + hh]
                for ii3 in T.serial(I):
                    in_pre = in_pre + I0[(t * B + bb) * I + ii3] * I1[(2 * H + hh) * I + ii3]
                hg_pre = T.alloc_var("float32")
                hg_pre = I4[2 * H + hh]
                for kk3 in T.serial(H):
                    hg_pre = hg_pre + I5[bb * H + kk3] * I2[(2 * H + hh) * H + kk3]
                nv = T.tanh(in_pre + hg_pre * rv)
                O0[idx] = (I5[idx] - nv) * zv + nv
        return body

    # LSTM: gate order i, f, g, o
    @T.macro
    def body(I0, I1, I2, I3, I4, I5, I6, I7, O0, O1, O2, O3, bx, tid):
        idx = bx * thr + tid
        if idx < BH:
            bb = idx // H
            hh = idx % H
            i_pre = T.alloc_var("float32")
            i_pre = I3[hh] + I4[hh]
            for ii1 in T.serial(I):
                i_pre = i_pre + I0[(t * B + bb) * I + ii1] * I1[hh * I + ii1]
            for kk1 in T.serial(H):
                i_pre = i_pre + I5[bb * H + kk1] * I2[hh * H + kk1]
            iv = T.sigmoid(i_pre)
            f_pre = T.alloc_var("float32")
            f_pre = I3[H + hh] + I4[H + hh]
            for ii2 in T.serial(I):
                f_pre = f_pre + I0[(t * B + bb) * I + ii2] * I1[(H + hh) * I + ii2]
            for kk2 in T.serial(H):
                f_pre = f_pre + I5[bb * H + kk2] * I2[(H + hh) * H + kk2]
            fv = T.sigmoid(f_pre)
            g_pre = T.alloc_var("float32")
            g_pre = I3[2 * H + hh] + I4[2 * H + hh]
            for ii3 in T.serial(I):
                g_pre = g_pre + I0[(t * B + bb) * I + ii3] * I1[(2 * H + hh) * I + ii3]
            for kk3 in T.serial(H):
                g_pre = g_pre + I5[bb * H + kk3] * I2[(2 * H + hh) * H + kk3]
            gv = T.tanh(g_pre)
            o_pre = T.alloc_var("float32")
            o_pre = I3[3 * H + hh] + I4[3 * H + hh]
            for ii4 in T.serial(I):
                o_pre = o_pre + I0[(t * B + bb) * I + ii4] * I1[(3 * H + hh) * I + ii4]
            for kk4 in T.serial(H):
                o_pre = o_pre + I5[bb * H + kk4] * I2[(3 * H + hh) * H + kk4]
            ov = T.sigmoid(o_pre)
            c_new = fv * I6[bb * H + hh] + iv * gv
            O0[idx] = ov * T.tanh(c_new)
            O1[idx] = c_new
    return body


def forward_build_kernels(mode, cfg, backend):
    backend = normalize_backend(backend)
    Tn, B, I, H = dims_of(cfg)
    thr = rnn_threads(cfg, B, H)
    in_s, out_s = forward_slots(mode, cfg)
    slots = make_slots(in_s, out_s)
    return [
        build_flat_prim_func(backend, slots, make_forward_macro(mode, cfg, t), 1, thr)
        for t in range(Tn)
    ]


def forward_run(mode, cfg, backend, x, w_ih, w_hh, b_ih, b_hh, h0, c0=None, op_name=None, full_c=False):
    """Launch one TileLang kernel per timestep and return (out, h_n, c_n|None)."""
    backend = normalize_backend(backend)
    Tn, B, I, H = dims_of(cfg)
    thr = rnn_threads(cfg, B, H)
    in_s, out_s = forward_slots(mode, cfg)
    slots = make_slots(in_s, out_s)
    device = x.device
    name = op_name or ("rnn_" + mode)
    out = torch.empty((Tn, B, H), dtype=torch.float32, device=device)
    out_flat = out.reshape(-1)
    c_seq = torch.empty((Tn, B, H), dtype=torch.float32, device=device) if mode == "lstm" else None
    c_flat = c_seq.reshape(-1) if c_seq is not None else None
    xf = flatten_tensor(x)
    wif = flatten_tensor(w_ih)
    whf = flatten_tensor(w_hh)
    bif = flatten_tensor(b_ih)
    bhf = flatten_tensor(b_hh)
    h0f = flatten_tensor(h0)
    c0f = flatten_tensor(c0) if c0 is not None else torch.zeros(B * H, dtype=torch.float32, device=device)
    BH = B * H
    for t in range(Tn):
        h_prev = h0f if t == 0 else out_flat[(t - 1) * BH : t * BH]
        c_prev = c0f if (t == 0 or c_flat is None) else c_flat[(t - 1) * BH : t * BH]
        buffers = [alloc_slot_tensor(s, device) for s in slots]
        buffers[0] = xf
        buffers[1] = wif
        buffers[2] = whf
        buffers[3] = bif
        buffers[4] = bhf
        buffers[5] = h_prev
        if mode == "lstm":
            buffers[6] = c_prev
        buffers[8] = out_flat[t * BH : (t + 1) * BH]
        if mode == "lstm":
            buffers[9] = c_flat[t * BH : (t + 1) * BH]
        key = f"{name}|{config_key(cfg)}|t{t}|{backend}"
        run_flat_kernel(name, backend, key, slots, lambda t=t: make_forward_macro(mode, cfg, t), 1, thr, buffers)
    h_n = out[Tn - 1 : Tn]
    c_n = c_seq[Tn - 1 : Tn] if c_seq is not None else None
    if full_c:
        return out, h_n, c_n, c_seq
    return out, h_n, c_n


def reference_forward(mode, x, h0, c0, w_ih, w_hh, b_ih, b_hh):
    """PyTorch reference recurrence matching ATen GRU/LSTM/RNN cell math."""
    Tn, B, I = x.shape
    H = h0.shape[-1]
    h = h0.reshape(B, H).clone()
    c = c0.reshape(B, H).clone() if c0 is not None else None
    outs = []
    for t in range(Tn):
        ig = F.linear(x[t], w_ih, b_ih)
        hg = F.linear(h, w_hh, b_hh)
        if mode == "rnn_relu":
            h = torch.relu(ig + hg)
        elif mode == "rnn_tanh":
            h = torch.tanh(ig + hg)
        elif mode == "lstm":
            gates = ig + hg
            iv, fv, gv, ov = gates.chunk(4, 1)
            iv = torch.sigmoid(iv)
            fv = torch.sigmoid(fv)
            gv = torch.tanh(gv)
            ov = torch.sigmoid(ov)
            c = fv * c + iv * gv
            h = ov * torch.tanh(c)
        elif mode == "gru":
            ir, iz, in_ = ig.chunk(3, 1)
            hr, hz, hn = hg.chunk(3, 1)
            r = torch.sigmoid(hr + ir)
            z = torch.sigmoid(hz + iz)
            n = torch.tanh(in_ + hn * r)
            h = (h - n) * z + n
        else:
            raise ValueError(f"unknown mode {mode}")
        outs.append(h)
    out = torch.stack(outs, 0)
    hy = h.reshape(1, B, H)
    cy = c.reshape(1, B, H) if c is not None else None
    return out, hy, cy


def _make_aten_rnn_inputs(mode, cfg, device):
    Tn, B, I, H = dims_of(cfg)
    G = GATES[mode]
    x = torch.randn(Tn, B, I, dtype=torch.float32, device=device)
    h0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
    w_ih = torch.randn(G * H, I, dtype=torch.float32, device=device) * 0.3
    w_hh = torch.randn(G * H, H, dtype=torch.float32, device=device) * 0.3
    b_ih = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
    b_hh = torch.randn(G * H, dtype=torch.float32, device=device) * 0.2
    params = [w_ih, w_hh, b_ih, b_hh]
    if mode == "lstm":
        c0 = torch.randn(1, B, H, dtype=torch.float32, device=device) * 0.5
        return {"input": x, "hx": [h0, c0], "params": params}
    return {"input": x, "hx": h0, "params": params}


def register_aten_rnn(name, mode):
    cfg = {"T": 3, "B": 2, "I": 4, "H": 5, "threads": 32}

    def make_inputs(device, c):
        return _make_aten_rnn_inputs(mode, c, device)

    def reference(inputs, c):
        if mode == "lstm":
            res = torch.ops.aten.lstm.input(
                inputs["input"], inputs["hx"], inputs["params"], True, 1, 0.0, False, False, False
            )
        else:
            res = getattr(torch.ops.aten, mode).input(
                inputs["input"], inputs["hx"], inputs["params"], True, 1, 0.0, False, False, False
            )
        return tuple(res)

    def impl(inputs, c, backend):
        p = inputs["params"]
        if mode == "lstm":
            out, h_n, c_n = forward_run(
                mode, c, backend, inputs["input"], p[0], p[1], p[2], p[3], inputs["hx"][0], inputs["hx"][1],
                op_name="aten_rnn_" + mode,
            )
            return (out, h_n, c_n)
        out, h_n, _ = forward_run(
            mode, c, backend, inputs["input"], p[0], p[1], p[2], p[3], inputs["hx"], None,
            op_name="aten_rnn_" + mode,
        )
        return (out, h_n)

    def build_kernels(c, backend):
        return forward_build_kernels(mode, c, backend)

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
            notes=("aten::" + name + ".input primary overload: 1 layer, unidirectional, batch_first=False, "
                   "has_biases=True, dropout=0, train=False, T=3 B=2 I=4 H=5; T TileLang timestep kernels"),
        )
    )


def register_aten_rnns():
    register_aten_rnn("tachyon_rnn_relu", "rnn_relu")
    register_aten_rnn("tachyon_rnn_tanh", "rnn_tanh")
    register_aten_rnn("tachyon_gru", "gru")
    register_aten_rnn("tachyon_lstm", "lstm")
