# SPDX-License-Identifier: Apache-2.0
# LoomLedger modifications: Group B routing, streaming inference and evaluation. See NOTICE.
"""Equal-parameter Ledger x LoomFormer Phase-1 model implementations.

Group A: original Ledger baseline (Transformer++ / SwiGLU / Split-Horizon
         scoring, self-inclusive Ledger mask s <= t <= r(s)).
Group B: Naive fusion: LoomFormer (RoPE overwrite, MShift, MNorm, dynamic
         read/write ports) + Ledger strict mask s < t <= r(s) + Split-Horizon.
Group C: Engineered fusion: Group B but static write keys (orthogonal init),
         gate floor epsilon=0.2 on static read arms k/v and all write gates,
         and a two-stage freeze_dynamic_read interface.

All attention softmax computations are performed in float32 and converted back
to the input dtype afterwards.  t=0 empty-mask rows are explicitly zeroed.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint
except Exception:  # pragma: no cover
    _torch_checkpoint = None


# ---------------------------------------------------------------------------
# Basic layers
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMSNorm with a learnable per-channel scale, computed in float32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rms_norm_no_weight(x: torch.Tensor, dims=-1, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=dims, keepdim=True) + eps)
    return y.to(x.dtype)


def precompute_rope_table(
    dim: int, max_len: int, theta: float = 100000.0, device=None
) -> Tuple[torch.Tensor, torch.Tensor]:
    if dim % 2 != 0:
        raise ValueError("RoPE dimension must be even")
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    )
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    angles = torch.outer(t, freqs)
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B,T,H,dim]; cos/sin: [T,dim] -> rotated x in x.dtype."""
    xf = x.float()
    c = cos.unsqueeze(0).unsqueeze(2).float()
    s = sin.unsqueeze(0).unsqueeze(2).float()
    x1, x2 = xf.chunk(2, dim=-1)
    rot = torch.cat((-x2, x1), dim=-1)
    return (xf * c + rot * s).to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# Split-Horizon Scoring attention kernel (softmax strictly in float32)
# ---------------------------------------------------------------------------


def precompute_decay(T: int, taus: torch.Tensor, device=None) -> torch.Tensor:
    """Precompute the Split-Horizon exponential decay term once per length.

    Returns [1, n_heads, T, T] in float32: 2^(-max(t-s,0)/tau_h).  All layers
    share this tensor; only the query-position-independent delta matrix is
    built, so the architecture and numerical formula are unchanged.
    """
    t = torch.arange(T, device=device, dtype=torch.float32)
    delta = (t[:, None] - t[None, :]).clamp(min=0.0)
    tau = taus.to(device=device, dtype=torch.float32).view(1, -1, 1, 1)
    # Match the Phase-1 elementwise torch.pow bit-for-bit while computing it
    # once per forward instead of once per layer.
    return torch.pow(2.0, -delta.view(1, 1, T, T) / tau)


class _MaskedSoftmaxCast(torch.autograd.Function):
    """FP32 softmax + exact bool masking, storing only the cast FP16 result.

    Forward is bit-for-bit the same operation as
    ``(softmax(scores_fp32) * has_key).to(dtype)``.  Keeping the saved
    probability tensor in the attention dtype (FP16 on T4) halves activation
    memory without checkpointing; backward reconstructs probabilities in
    float32 from the saved tensor.
    """

    @staticmethod
    def forward(ctx, scores, has_key, out_dtype):
        p = torch.softmax(scores, dim=-1)
        p = p * has_key.to(p.dtype)
        out = p.to(out_dtype)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (out,) = ctx.saved_tensors
        p = out.float()
        g = grad_out.float()
        dot = (g * p).sum(dim=-1, keepdim=True)
        grad_scores = p * (g - dot)
        return grad_scores, None, None


def _masked_softmax_cast(
    scores: torch.Tensor, has_key: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    # Native softmax forward/backward is a fused kernel on T4 and is much
    # faster than a multi-pass custom backward.  It stores the FP32 softmax
    # output for backward, which still fits comfortably under 12.5 GiB with
    # checkpointing disabled at 2048/micro8.
    p = torch.softmax(scores, dim=-1)
    p = p * has_key.to(p.dtype)
    return p.to(out_dtype)


def split_horizon_attention(
    q_cnt: torch.Tensor,  # [B,n,T,d-r]
    k_cnt: torch.Tensor,  # [B,n,T,d-r]
    q_pos: torch.Tensor,  # [B,n,T,r]
    k_pos: torch.Tensor,  # [B,n,T,r]
    v: torch.Tensor,  # [B,n,T,d]
    allow_mask: torch.Tensor,  # [B,T,T] bool
    live_counts: torch.Tensor,  # [B,T] float
    taus: torch.Tensor,  # [n] float
    n_ref: float,
    decay: Optional[torch.Tensor] = None,
    fp16_scores: bool = False,
) -> torch.Tensor:
    B, n, T, d = v.shape
    device = v.device
    if allow_mask.shape != (B, T, T):
        raise ValueError(f"allow_mask shape {tuple(allow_mask.shape)} != {(B, T, T)}")

    live = live_counts.float().clamp(min=1.0)
    beta = torch.clamp(torch.log2(live) / math.log2(float(n_ref)), min=1.0)  # [B,T]

    # Score matmuls may use Tensor Core FP16 under the T4 mixed-precision
    # policy; scores, decay combination, masking and softmax remain FP32.
    if fp16_scores and v.dtype == torch.float16:
        scores = torch.matmul(
            q_cnt.to(torch.float16), k_cnt.to(torch.float16).transpose(-2, -1)
        ).float()
        pos_scores = torch.matmul(
            q_pos.to(torch.float16), k_pos.to(torch.float16).transpose(-2, -1)
        ).float()
    else:
        # Under autocast, float32 matmul can itself be autocast to FP16, so
        # force the score tensors back to FP32 before decay/mask/softmax.
        scores = torch.matmul(q_cnt.float(), k_cnt.float().transpose(-2, -1)).float()
        pos_scores = torch.matmul(
            q_pos.float(), k_pos.float().transpose(-2, -1)
        ).float()

    if decay is None:
        decay = precompute_decay(T, taus, device=device)
    # In-place fused addcmul avoids an extra [B,n,T,T] FP32 allocation and
    # combines the decay multiplication and score addition in one pass.
    scores.addcmul_(pos_scores, decay)
    del pos_scores
    scores.mul_((beta.view(B, 1, T, 1) / math.sqrt(float(d))).float())

    mask = allow_mask.unsqueeze(1)  # [B,1,T,T]
    has_key = mask.any(dim=-1, keepdim=True)  # [B,1,T,1]
    scores.masked_fill_(~mask, torch.finfo(torch.float32).min)
    attn = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.matmul(attn, v)
    # Zero empty-mask rows on the much smaller [B,n,T,d] output instead of
    # multiplying the full [B,n,T,T] probability tensor by has_key.
    return out * has_key.to(out.dtype)


_COMPILED_SPLIT_ATTN = None
_COMPILE_ATTN_DISABLED = os.environ.get("LEDGER_COMPILE_ATTN", "1") == "0"


def _split_attn_dispatch(
    q_cnt,
    k_cnt,
    q_pos,
    k_pos,
    v,
    allow_mask,
    live_counts,
    taus,
    n_ref,
    decay=None,
    fp16_scores=False,
):
    """Use an Inductor-compiled attention kernel during CUDA training.

    Equality checks and inference remain eager; the compiled kernel evaluates
    the same formula and was measured at ~2.7x the eager attention speed.
    """
    global _COMPILED_SPLIT_ATTN
    if (
        not _COMPILE_ATTN_DISABLED
        and torch.is_grad_enabled()
        and torch.cuda.is_available()
        and v.is_cuda
    ):
        if _COMPILED_SPLIT_ATTN is None:
            _COMPILED_SPLIT_ATTN = torch.compile(
                split_horizon_attention,
                dynamic=False,
                fullgraph=False,
            )
        return _COMPILED_SPLIT_ATTN(
            q_cnt,
            k_cnt,
            q_pos,
            k_pos,
            v,
            allow_mask,
            live_counts,
            taus,
            n_ref,
            decay,
            fp16_scores,
        )
    return split_horizon_attention(
        q_cnt,
        k_cnt,
        q_pos,
        k_pos,
        v,
        allow_mask,
        live_counts,
        taus,
        n_ref,
        decay,
        fp16_scores,
    )


def _chunk_decay(
    q_idx: torch.Tensor, k_idx: torch.Tensor, taus: torch.Tensor
) -> torch.Tensor:
    delta = (q_idx.float()[:, None] - k_idx.float()[None, :]).clamp(min=0.0)
    tau = taus.float().view(1, -1, 1, 1)
    return torch.pow(2.0, -delta.view(1, 1, q_idx.numel(), k_idx.numel()) / tau)


def build_chunk_plan(
    r_pos: torch.Tensor,  # [1,T]
    live_counts: torch.Tensor,  # [1,T]
    chunk_size: int,
    taus: torch.Tensor,  # [n]
    n_ref: float,
    include_self: bool = False,
):
    """Build exact query-chunk plans that gather only the active key union.

    Ledger masks are sparse at long lengths (|R(t)| ~ N_ref << T).  For each
    query chunk we take the union of keys that are allowed for at least one
    query in that chunk, and perform the unchanged softmax over that union.
    Every excluded key has mask=False for every query in the chunk, so this
    is mathematically identical to dense chunked attention.
    """
    if r_pos.shape[0] != 1:
        raise ValueError("chunk plan currently supports batch size 1 for extrapolation")
    T = r_pos.shape[1]
    device = r_pos.device
    s_all = torch.arange(T, device=device, dtype=torch.long)
    r = r_pos[0].long()
    plan = []
    for q0 in range(0, T, chunk_size):
        q1 = min(T, q0 + chunk_size)
        q_idx = torch.arange(q0, q1, device=device, dtype=torch.long)
        # Union of key positions allowed for any q in [q0, q1).
        if include_self:
            active = (s_all <= (q1 - 1)) & (r >= q0) & (r >= s_all)
        else:
            active = (s_all < (q1 - 1)) & (r >= q0) & (r >= (s_all + 1))
        key_idx = torch.nonzero(active, as_tuple=False).squeeze(1)
        if include_self:
            mask = (key_idx.view(1, 1, -1) <= q_idx.view(1, -1, 1)) & (
                q_idx.view(1, -1, 1) <= r.index_select(0, key_idx).view(1, 1, -1)
            )
        else:
            mask = (key_idx.view(1, 1, -1) < q_idx.view(1, -1, 1)) & (
                q_idx.view(1, -1, 1) <= r.index_select(0, key_idx).view(1, 1, -1)
            )
        beta = torch.clamp(
            torch.log2(live_counts[:, q0:q1].float().clamp(min=1.0))
            / math.log2(float(n_ref)),
            min=1.0,
        )
        decay = _chunk_decay(q_idx, key_idx, taus) if key_idx.numel() > 0 else None
        plan.append(
            {
                "q0": q0,
                "q1": q1,
                "key_idx": key_idx,
                "mask": mask,
                "decay": decay,
                "beta": beta,
            }
        )
    return plan


def split_horizon_attention_chunked(
    q_cnt: torch.Tensor,
    k_cnt: torch.Tensor,
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    v: torch.Tensor,
    chunk_plan,
    taus: torch.Tensor,
    n_ref: float,
    fp16_scores: bool = False,
) -> torch.Tensor:
    B, n, T, d = v.shape
    out = torch.zeros_like(v)
    for item in chunk_plan:
        q0, q1 = item["q0"], item["q1"]
        key_idx = item["key_idx"]
        if key_idx.numel() == 0:
            continue
        mask = item["mask"]
        decay = item["decay"]
        beta = item["beta"]
        qc = q_cnt[:, :, q0:q1, :]
        qp = q_pos[:, :, q0:q1, :]
        kc = k_cnt.index_select(2, key_idx)
        kp = k_pos.index_select(2, key_idx)
        vc = v.index_select(2, key_idx)
        if fp16_scores and v.dtype == torch.float16:
            scores = torch.matmul(
                qc.to(torch.float16), kc.to(torch.float16).transpose(-2, -1)
            ).float()
            pos_scores = torch.matmul(
                qp.to(torch.float16), kp.to(torch.float16).transpose(-2, -1)
            ).float()
        else:
            scores = torch.matmul(qc.float(), kc.float().transpose(-2, -1)).float()
            pos_scores = torch.matmul(qp.float(), kp.float().transpose(-2, -1)).float()
        b = (beta.view(B, 1, -1, 1) / math.sqrt(float(d))).float()
        # Scale by beta before/while combining with the decayed positional term.
        scores.addcmul_(pos_scores, decay).mul_(b)
        del pos_scores
        has_key = mask.any(dim=-1, keepdim=True)
        scores.masked_fill_(~mask, torch.finfo(torch.float32).min)
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        out[:, :, q0:q1, :] = torch.matmul(attn, vc) * has_key.to(v.dtype)
    return out


# ---------------------------------------------------------------------------
# Group A: Original Ledger baseline
# ---------------------------------------------------------------------------


class LedgerBaselineAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        rope_dim: int,
        taus: Sequence[float],
        n_ref: float,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.d_head = d_head
        self.rope_dim = rope_dim
        self.n_ref = float(n_ref)
        self.eps = eps
        self.q_proj = nn.Linear(dim, n_heads * d_head, bias=False)
        self.k_proj = nn.Linear(dim, n_heads * d_head, bias=False)
        self.v_proj = nn.Linear(dim, n_heads * d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * d_head, dim, bias=False)
        # Shared QK RMSNorm: one for content channels and one for positional.
        self.qk_cnt_norm = RMSNorm(d_head - rope_dim, eps)
        self.qk_pos_norm = RMSNorm(rope_dim, eps)
        self.register_buffer("taus", torch.tensor(list(taus), dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        allow_mask: Optional[torch.Tensor],
        live_counts: torch.Tensor,
        decay: Optional[torch.Tensor] = None,
        fp16_scores: bool = False,
        chunk_plan=None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        n, d, r = self.n_heads, self.d_head, self.rope_dim
        q = self.q_proj(x).view(B, T, n, d)
        k = self.k_proj(x).view(B, T, n, d)
        v = self.v_proj(x).view(B, T, n, d)

        # First r dims: local rotary channel. Last d-r dims: undamped content.
        q_pos = apply_rope(q[..., :r], cos, sin)
        k_pos = apply_rope(k[..., :r], cos, sin)
        q_cnt = self.qk_cnt_norm(q[..., r:])
        k_cnt = self.qk_cnt_norm(k[..., r:])
        q_pos = self.qk_pos_norm(q_pos)
        k_pos = self.qk_pos_norm(k_pos)

        if chunk_plan is not None:
            out = split_horizon_attention_chunked(
                q_cnt.transpose(1, 2),
                k_cnt.transpose(1, 2),
                q_pos.transpose(1, 2),
                k_pos.transpose(1, 2),
                v.transpose(1, 2),
                chunk_plan,
                self.taus,
                self.n_ref,
                fp16_scores=fp16_scores,
            )
        else:
            out = _split_attn_dispatch(
                q_cnt.transpose(1, 2),
                k_cnt.transpose(1, 2),
                q_pos.transpose(1, 2),
                k_pos.transpose(1, 2),
                v.transpose(1, 2),
                allow_mask,
                live_counts,
                self.taus,
                self.n_ref,
                decay=decay,
                fp16_scores=fp16_scores,
            )
        out = out.transpose(1, 2).reshape(B, T, n * d)
        return self.o_proj(out)


class LedgerBaselineBlock(nn.Module):
    def __init__(self, cfg: "Phase1Config"):
        super().__init__()
        self.ln1 = RMSNorm(cfg.dim, cfg.rms_eps)
        self.attn = LedgerBaselineAttention(
            cfg.dim,
            cfg.n_heads,
            cfg.d_head,
            cfg.rope_dim,
            cfg.taus,
            cfg.n_ref,
            cfg.rms_eps,
        )
        self.ln2 = RMSNorm(cfg.dim, cfg.rms_eps)
        self.ffn = SwiGLUFFN(cfg.dim, cfg.ffn_a_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        allow_mask: Optional[torch.Tensor],
        live_counts: torch.Tensor,
        decay: Optional[torch.Tensor] = None,
        fp16_scores: bool = False,
        chunk_plan=None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.ln1(x),
            cos,
            sin,
            allow_mask,
            live_counts,
            decay=decay,
            fp16_scores=fp16_scores,
            chunk_plan=chunk_plan,
        )
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Group B/C: LoomFormer + Ledger fusion
# ---------------------------------------------------------------------------


def _init_orthogonal_rows_(p: torch.Tensor) -> None:
    """Rows of p [n, dk] are orthonormal vectors in R^dk."""
    with torch.no_grad():
        g = torch.randn(p.shape[1], p.shape[0], dtype=torch.float32)
        q, _ = torch.linalg.qr(g)  # columns orthonormal
        p.copy_(q.t().to(p.dtype))


def _stats_record(stats: Optional[dict], key: str, tensor: torch.Tensor) -> None:
    if stats is None:
        return
    with torch.no_grad():
        t = tensor.detach().float()
        mask = stats.get("_token_mask")
        if mask is not None:
            if t.ndim < 2 or t.shape[0] != mask.shape[0] or t.shape[1] != mask.shape[1]:
                raise ValueError(
                    f"probe tensor {key} shape {tuple(t.shape)} incompatible with mask"
                )
            t = t[mask]
            if stats.get("_collect_raw", False):
                stats.setdefault("_raw_values", {}).setdefault(key, []).append(
                    t.reshape(-1).cpu()
                )
        d = stats.setdefault(
            key,
            {
                "sum": 0.0,
                "sumsq": 0.0,
                "count": 0,
                "min": float("inf"),
                "max": -float("inf"),
            },
        )
        d["sum"] += float(t.sum().item())
        d["sumsq"] += float((t * t).sum().item())
        d["count"] += int(t.numel())
        d["min"] = min(d["min"], float(t.min().item()))
        d["max"] = max(d["max"], float(t.max().item()))


def _probe_record(stats: Optional[dict], key: str, tensor: torch.Tensor) -> None:
    """Record a full write-key tensor for mechanistic cosine/rank probes."""
    if stats is None or not stats.get("_collect_raw", False):
        return
    with torch.no_grad():
        stats.setdefault("_raw_tensors", {})[key] = tensor.detach().float().cpu()


def finalize_stats(stats: Optional[dict]) -> Dict[str, dict]:
    if not stats:
        return {}
    out = {}
    for k, d in stats.items():
        if k.startswith("_") or not isinstance(d, dict) or "count" not in d:
            continue
        c = max(1, d["count"])
        mean = d["sum"] / c
        var = max(0.0, d["sumsq"] / c - mean * mean)
        out[k] = {
            "mean": round(mean, 6),
            "std": round(math.sqrt(var), 6),
            "min": round(d["min"], 6),
            "max": round(d["max"], 6),
            "count": int(d["count"]),
        }
    return out


class LoomEmbWrite(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        d_k: int,
        d_r: int,
        static_write: bool,
        gate_floor: float,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim, self.n, self.d = dim, n_heads, d_head
        self.d_k, self.d_r = d_k, d_r
        self.static_write = bool(static_write)
        self.gate_floor = float(gate_floor)
        self.eps = eps
        self.W_e = nn.Linear(dim, dim, bias=False)
        self.W_wg = nn.Linear(dim, n_heads, bias=True)
        if self.static_write:
            self.k_bar = nn.Parameter(torch.empty(n_heads, d_k))
        else:
            self.W_w1 = nn.Linear(dim, d_r, bias=False)
            self.W_w2 = nn.Linear(d_r, n_heads * d_k, bias=False)

    def forward(self, x: torch.Tensor, stats: Optional[dict] = None) -> torch.Tensor:
        B, T, _ = x.shape
        n, d, dk = self.n, self.d, self.d_k
        content = rms_norm_no_weight(
            self.W_e(x).view(B, T, n, d), dims=-1, eps=self.eps
        )
        gate = torch.sigmoid(self.W_wg(x).float())
        if self.gate_floor > 0:
            gate = self.gate_floor + (1.0 - self.gate_floor) * gate
        _stats_record(stats, "write_emb_gate", gate)
        if self.static_write:
            key = rms_norm_no_weight(self.k_bar, dims=-1, eps=self.eps).to(x.dtype)
            k_m = key.view(1, 1, n, dk) * gate.to(x.dtype).unsqueeze(-1)
        else:
            xw = F.gelu(self.W_w1(x))
            raw = self.W_w2(xw).view(B, T, n, dk)
            key = rms_norm_no_weight(raw, dims=-1, eps=self.eps)
            _probe_record(stats, "dyn_write_key_emb", key)
            k_m = key * gate.to(x.dtype).unsqueeze(-1)
        return torch.einsum("btnk,btnd->btkd", k_m, content)


class LoomMHA(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        d_head: int,
        d_k: int,
        d_r: int,
        rope_dim: int,
        taus: Sequence[float],
        n_ref: float,
        static_write: bool,
        gate_floor: float,
        write_m: bool,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.n = n_heads
        self.d = d_head
        self.d_k = d_k
        self.d_r = d_r
        self.r = rope_dim
        self.n_ref = float(n_ref)
        self.eps = eps
        self.static_write = bool(static_write)
        self.gate_floor = float(gate_floor)
        self.write_m = bool(write_m)

        # MShift
        self.W_sg = nn.Linear(dim, d_k, bias=True)
        # Shared low-rank read feature and ports
        self.W_r1 = nn.Linear(dim, d_r, bias=False)
        self.W_r2 = nn.Linear(d_r, 4 * n_heads * d_k, bias=False)
        self.W_rg = nn.Linear(dim, 4 * n_heads, bias=True)  # dynamic read gate
        self.W_rg_bar = nn.Linear(dim, 4 * n_heads, bias=True)  # static read gate
        self.q_bar = nn.Parameter(torch.zeros(4, n_heads, d_k))
        # Vector-stream RoPE projections
        self.W_q_pos = nn.Linear(dim, n_heads * rope_dim, bias=False)
        self.W_k_pos = nn.Linear(dim, n_heads * rope_dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        # Shared QK RMSNorm on content 48 and positional 16 channels.
        self.qk_cnt_norm = RMSNorm(d_head - rope_dim, eps)
        self.qk_pos_norm = RMSNorm(rope_dim, eps)
        self.register_buffer("taus", torch.tensor(list(taus), dtype=torch.float32))

        if self.write_m:
            self.W_wg = nn.Linear(dim, n_heads, bias=True)
            if self.static_write:
                self.k_bar = nn.Parameter(torch.empty(n_heads, d_k))
            else:
                self.W_w1 = nn.Linear(dim, d_r, bias=False)
                self.W_w2 = nn.Linear(d_r, n_heads * d_k, bias=False)

    def forward(
        self,
        h1: torch.Tensor,
        M: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        allow_mask: Optional[torch.Tensor],
        live_counts: torch.Tensor,
        freeze_dynamic_read: bool = False,
        stats: Optional[dict] = None,
        decay: Optional[torch.Tensor] = None,
        fp16_scores: bool = False,
        chunk_plan=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = h1.shape
        n, _d, dk, r = self.n, self.d, self.d_k, self.r

        # --- MShift + MNorm ---
        M_prev = torch.cat([torch.zeros_like(M[:, :1]), M[:, :-1]], dim=1)
        if hasattr(chunk_plan, "shift"):
            M_prev = chunk_plan.shift(self.layer_idx, M, M_prev)
        z = torch.sigmoid(self.W_sg(h1).float()).to(M.dtype)  # [B,T,dk]
        _stats_record(stats, "mshift_z", z)
        mixed = z.unsqueeze(-1) * M_prev + (1.0 - z.unsqueeze(-1)) * M
        M_tilde = rms_norm_no_weight(mixed, dims=(-2, -1), eps=self.eps)

        # --- MRead (4 arms: q, k, v, o) ---
        xr = F.gelu(self.W_r1(h1))
        dyn_raw = self.W_r2(xr).view(B, T, 4, n, dk)
        dyn_norm = rms_norm_no_weight(dyn_raw, dims=-1, eps=self.eps)
        dyn_gate = torch.sigmoid(self.W_rg(h1).float()).view(B, T, 4, n, 1)
        if freeze_dynamic_read:
            dyn_gate = torch.zeros_like(dyn_gate)
        _stats_record(stats, "dyn_read_gate", dyn_gate)

        stat_p = torch.sigmoid(self.W_rg_bar(h1).float()).view(B, T, 4, n, 1)
        # Arm order q=0, k=1, v=2, o=3.  Only static read arms k and v get floor.
        arm_floor = torch.tensor(
            [0.0, 1.0, 1.0, 0.0], device=h1.device, dtype=torch.float32
        )
        arm_floor = arm_floor.view(1, 1, 4, 1, 1)
        if self.gate_floor > 0:
            stat_gate = stat_p + arm_floor * self.gate_floor * (1.0 - stat_p)
        else:
            stat_gate = stat_p
        _stats_record(stats, "static_read_gate", stat_gate)
        _stats_record(stats, "static_read_gate_kv", stat_gate[:, :, 1:3, :, :])
        _stats_record(stats, "static_read_gate_qo", stat_gate[:, :, [0, 3], :, :])

        q_arms = dyn_norm * dyn_gate + self.q_bar.view(1, 1, 4, n, dk) * stat_gate
        q_m, k_m_read, v_m, o_m = (q_arms[:, :, i] for i in range(4))
        q_tilde = torch.einsum("btnk,btkd->btnd", q_m, M_tilde)  # [B,T,n,d]
        k_tilde = torch.einsum("btnk,btkd->btnd", k_m_read, M_tilde)
        v_m = torch.einsum("btnk,btkd->btnd", v_m, M_tilde)
        o_m = torch.einsum("btnk,btkd->btnd", o_m, M_tilde)

        # --- RoPE Overwrite: first 16 dims positional, last 48 content ---
        q_pos = apply_rope(self.W_q_pos(h1).view(B, T, n, r), cos, sin)
        k_pos = apply_rope(self.W_k_pos(h1).view(B, T, n, r), cos, sin)
        q_cnt = self.qk_cnt_norm(q_tilde[..., r:])
        k_cnt = self.qk_cnt_norm(k_tilde[..., r:])
        q_pos = self.qk_pos_norm(q_pos)
        k_pos = self.qk_pos_norm(k_pos)

        if hasattr(chunk_plan, "attend"):
            attn_out = chunk_plan.attend(
                self.layer_idx, q_cnt, k_cnt, q_pos, k_pos, v_m
            )
        elif chunk_plan is not None:
            attn_out = split_horizon_attention_chunked(
                q_cnt.transpose(1, 2),
                k_cnt.transpose(1, 2),
                q_pos.transpose(1, 2),
                k_pos.transpose(1, 2),
                v_m.transpose(1, 2),
                chunk_plan,
                self.taus,
                self.n_ref,
                fp16_scores=fp16_scores,
            ).transpose(1, 2)  # [B,T,n,d]
        else:
            attn_out = _split_attn_dispatch(
                q_cnt.transpose(1, 2),
                k_cnt.transpose(1, 2),
                q_pos.transpose(1, 2),
                k_pos.transpose(1, 2),
                v_m.transpose(1, 2),
                allow_mask,
                live_counts,
                self.taus,
                self.n_ref,
                decay=decay,
                fp16_scores=fp16_scores,
            ).transpose(1, 2)  # [B,T,n,d]
        o = attn_out + o_m
        dx = self.W_o(o.reshape(B, T, self.dim))

        dM = None
        if self.write_m:
            content = rms_norm_no_weight(o, dims=-1, eps=self.eps)
            wgate = torch.sigmoid(self.W_wg(h1).float())
            if self.gate_floor > 0:
                wgate = self.gate_floor + (1.0 - self.gate_floor) * wgate
            _stats_record(stats, "write_attn_gate", wgate)
            if self.static_write:
                key_norm = rms_norm_no_weight(self.k_bar, dims=-1, eps=self.eps).to(
                    h1.dtype
                )
                write_key = key_norm.view(1, 1, n, dk) * wgate.to(h1.dtype).unsqueeze(
                    -1
                )
            else:
                xw = F.gelu(self.W_w1(h1))
                raw = self.W_w2(xw).view(B, T, n, dk)
                key_norm = rms_norm_no_weight(raw, dims=-1, eps=self.eps)
                _probe_record(
                    stats,
                    f"dyn_write_key_attn_{getattr(self, 'layer_idx', -1)}",
                    key_norm,
                )
                write_key = key_norm * wgate.to(h1.dtype).unsqueeze(-1)
            dM = torch.einsum("btnk,btnd->btkd", write_key, content)
        return dx, dM


class LoomBlock(nn.Module):
    def __init__(self, cfg: "Phase1Config", layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.write_m = layer_idx < (cfg.n_layers - 1)
        self.n = cfg.n_heads
        self.d = cfg.d_head
        self.d_k = cfg.d_k
        self.d_r = cfg.d_r
        self.eps = cfg.rms_eps
        self.static_write = bool(cfg.static_write)
        self.gate_floor = float(cfg.gate_floor)
        self.ln1 = RMSNorm(cfg.dim, cfg.rms_eps)
        self.mha = LoomMHA(
            cfg.dim,
            cfg.n_heads,
            cfg.d_head,
            cfg.d_k,
            cfg.d_r,
            cfg.rope_dim,
            cfg.taus,
            cfg.n_ref,
            cfg.static_write,
            cfg.gate_floor,
            write_m=self.write_m,
            eps=cfg.rms_eps,
        )
        self.mha.layer_idx = layer_idx
        self.ln2 = RMSNorm(cfg.dim, cfg.rms_eps)
        ffn_x_dim = (
            cfg.last_ffn_x_dim if layer_idx == cfg.n_layers - 1 else cfg.ffn_x_dim
        )
        self.ffn_x = SwiGLUFFN(cfg.dim, ffn_x_dim)
        if self.write_m:
            self.ffn_m = SwiGLUFFN(cfg.dim, cfg.ffn_m_dim)
            self.ffn_W_wg = nn.Linear(cfg.dim, cfg.n_heads, bias=True)
            if self.static_write:
                self.k_bar_ffn = nn.Parameter(torch.empty(cfg.n_heads, cfg.d_k))
            else:
                self.ffn_W_w1 = nn.Linear(cfg.dim, cfg.d_r, bias=False)
                self.ffn_W_w2 = nn.Linear(cfg.d_r, cfg.n_heads * cfg.d_k, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        M: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        allow_mask: Optional[torch.Tensor],
        live_counts: torch.Tensor,
        freeze_dynamic_read: bool = False,
        stats: Optional[dict] = None,
        decay: Optional[torch.Tensor] = None,
        fp16_scores: bool = False,
        chunk_plan=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        n, d, dk = self.n, self.d, self.d_k
        h1 = self.ln1(x)
        dx, dM_attn = self.mha(
            h1,
            M,
            cos,
            sin,
            allow_mask,
            live_counts,
            freeze_dynamic_read=freeze_dynamic_read,
            stats=stats,
            decay=decay,
            fp16_scores=fp16_scores,
            chunk_plan=chunk_plan,
        )
        x_mid = x + dx
        M_mid = M + dM_attn if dM_attn is not None else M

        h2 = self.ln2(x_mid)
        x_new = x_mid + self.ffn_x(h2)

        if self.write_m:
            vals = self.ffn_m(h2).view(B, T, n, d)
            content = rms_norm_no_weight(vals, dims=-1, eps=self.eps)
            wgate = torch.sigmoid(self.ffn_W_wg(h2).float())
            if self.gate_floor > 0:
                wgate = self.gate_floor + (1.0 - self.gate_floor) * wgate
            _stats_record(stats, "write_ffn_gate", wgate)
            if self.static_write:
                key_norm = rms_norm_no_weight(self.k_bar_ffn, dims=-1, eps=self.eps).to(
                    h2.dtype
                )
                write_key = key_norm.view(1, 1, n, dk) * wgate.to(h2.dtype).unsqueeze(
                    -1
                )
            else:
                xw = F.gelu(self.ffn_W_w1(h2))
                raw = self.ffn_W_w2(xw).view(B, T, n, dk)
                key_norm = rms_norm_no_weight(raw, dims=-1, eps=self.eps)
                _probe_record(stats, f"dyn_write_key_ffn_{self.layer_idx}", key_norm)
                write_key = key_norm * wgate.to(h2.dtype).unsqueeze(-1)
            dM_ffn = torch.einsum("btnk,btnd->btkd", write_key, content)
            M_new = M_mid + dM_ffn
        else:
            M_new = M_mid
        return x_new, M_new


# ---------------------------------------------------------------------------
# Config and top-level models
# ---------------------------------------------------------------------------


@dataclass
class Phase1Config:
    arch: str = "A"  # A, B, C
    vocab_size: int = 50257
    n_layers: int = 8
    dim: int = 256
    n_heads: int = 4
    d_head: int = 64
    rope_dim: int = 16
    d_k: int = 8
    d_r: int = 32
    window: int = 128
    max_len: int = 16384
    rope_theta: float = 100000.0
    rms_eps: float = 1e-6
    taus: Tuple[float, ...] = (32.0, 64.0, 128.0, 256.0)
    n_ref: float = 768.0
    ffn_a_dim: int = 688
    ffn_x_dim: int = 555
    ffn_m_dim: int = 278
    last_ffn_x_dim: int = 831
    static_write: bool = False
    gate_floor: float = 0.0
    tie_embeddings: bool = True
    fp16_attn: bool = True


class LedgerBaselineModel(nn.Module):
    def __init__(self, cfg: Phase1Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            [LedgerBaselineBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.dim, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        cos, sin = precompute_rope_table(cfg.rope_dim, cfg.max_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        allow_mask: torch.Tensor,
        live_counts: torch.Tensor,
        return_hidden: bool = False,
        collect_gates: bool = False,
        probe_mask: Optional[torch.Tensor] = None,
    ):
        B, T = input_ids.shape
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        x = self.embed_tokens(input_ids)
        decay = precompute_decay(T, self.layers[0].attn.taus, device=x.device)
        use_ckpt = (
            self.training and (not collect_gates) and (_torch_checkpoint is not None)
        )
        for block in self.layers:
            if use_ckpt:
                x = _torch_checkpoint(
                    block,
                    x,
                    cos,
                    sin,
                    allow_mask,
                    live_counts,
                    decay,
                    self.cfg.fp16_attn,
                    None,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    cos,
                    sin,
                    allow_mask,
                    live_counts,
                    decay=decay,
                    fp16_scores=self.cfg.fp16_attn,
                )
        x = self.norm(x)
        if collect_gates:
            return x, {}
        if return_hidden:
            return x
        return F.linear(x, self.lm_head.weight)

    def forward_long(
        self,
        input_ids: torch.Tensor,
        r_pos: torch.Tensor,
        chunk_size: int = 256,
        return_hidden: bool = False,
    ):
        """Exact chunked-attention inference/eval path for 4k/8k/16k."""
        from .ledger_mask import live_counts_from_rpos

        B, T = input_ids.shape
        include_self = True  # original Ledger mask s <= t <= r(s)
        live_counts = live_counts_from_rpos(r_pos, include_self=include_self)
        plan = build_chunk_plan(
            r_pos,
            live_counts,
            chunk_size,
            self.layers[0].attn.taus,
            self.cfg.n_ref,
            include_self=include_self,
        )
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        x = self.embed_tokens(input_ids)
        for block in self.layers:
            x = block(
                x,
                cos,
                sin,
                None,
                live_counts,
                decay=None,
                fp16_scores=self.cfg.fp16_attn,
                chunk_plan=plan,
            )
        x = self.norm(x)
        if return_hidden:
            return x
        return F.linear(x, self.lm_head.weight)


class LoomLedgerModel(nn.Module):
    def __init__(self, cfg: Phase1Config):
        super().__init__()
        self.cfg = cfg
        self.arch = cfg.arch
        self.freeze_dynamic_read = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embed_write = LoomEmbWrite(
            cfg.dim,
            cfg.n_heads,
            cfg.d_head,
            cfg.d_k,
            cfg.d_r,
            cfg.static_write,
            cfg.gate_floor,
            cfg.rms_eps,
        )
        self.layers = nn.ModuleList([LoomBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.rms_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        cos, sin = precompute_rope_table(cfg.rope_dim, cfg.max_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        # Base initialization.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)

        # Gate projections: weight=0, bias sets initial opening.
        dyn_read_bias = math.log(0.05 / 0.95)  # ~ -2.944
        static_read_bias = math.log(0.90 / 0.10)  # ~  2.197
        floor_static_bias = math.log(7.0)  # 0.875 -> 0.90 after eps=0.2
        write_bias = math.log(0.10 / 0.90)  # ~ -2.197
        q_bar_std = 1.0 / math.sqrt(self.cfg.d_k)

        for layer in self.layers:
            mha: LoomMHA = layer.mha
            with torch.no_grad():
                nn.init.zeros_(mha.W_sg.weight)
                nn.init.zeros_(mha.W_sg.bias)  # sigmoid -> 0.50
                nn.init.zeros_(mha.W_rg.weight)
                nn.init.constant_(mha.W_rg.bias, dyn_read_bias)
                nn.init.zeros_(mha.W_rg_bar.weight)
                bias_4n = mha.W_rg_bar.bias.view(4, self.cfg.n_heads)
                for arm in range(4):
                    if self.cfg.gate_floor > 0 and arm in (1, 2):
                        val = floor_static_bias
                    else:
                        val = static_read_bias
                    nn.init.constant_(bias_4n[arm], val)
                nn.init.zeros_(mha.q_bar)
                mha.q_bar[2].normal_(0.0, q_bar_std)  # value arm only
                if mha.write_m:
                    nn.init.zeros_(mha.W_wg.weight)
                    nn.init.constant_(mha.W_wg.bias, write_bias)
                    if self.cfg.static_write:
                        _init_orthogonal_rows_(mha.k_bar)
                if layer.write_m:
                    nn.init.zeros_(layer.ffn_W_wg.weight)
                    nn.init.constant_(layer.ffn_W_wg.bias, write_bias)
                    if self.cfg.static_write:
                        _init_orthogonal_rows_(layer.k_bar_ffn)

        with torch.no_grad():
            nn.init.zeros_(self.embed_write.W_wg.weight)
            nn.init.constant_(self.embed_write.W_wg.bias, write_bias)
            if self.cfg.static_write:
                _init_orthogonal_rows_(self.embed_write.k_bar)

    def set_freeze_dynamic_read(self, flag: bool = True):
        """Two-stage unfreeze interface: freeze/unfreeze all dynamic read ports."""
        self.freeze_dynamic_read = bool(flag)
        for layer in self.layers:
            mha: LoomMHA = layer.mha
            req = not bool(flag)
            mha.W_r1.requires_grad_(req)
            mha.W_r2.requires_grad_(req)
            mha.W_rg.requires_grad_(req)

    def forward(
        self,
        input_ids: torch.Tensor,
        allow_mask: torch.Tensor,
        live_counts: torch.Tensor,
        return_hidden: bool = False,
        collect_gates: bool = False,
        probe_mask: Optional[torch.Tensor] = None,
    ):
        B, T = input_ids.shape
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        stats = None
        if collect_gates:
            stats = {}
            if probe_mask is not None:
                stats["_token_mask"] = probe_mask.bool()
                stats["_collect_raw"] = True
                stats["_record_M"] = True
        x = self.embed_tokens(input_ids)
        M = self.embed_write(x, stats=stats)
        decay = precompute_decay(T, self.layers[0].mha.taus, device=x.device)
        use_ckpt = (
            self.training and (not collect_gates) and (_torch_checkpoint is not None)
        )
        for block in self.layers:
            if use_ckpt:
                x, M = _torch_checkpoint(
                    block,
                    x,
                    M,
                    cos,
                    sin,
                    allow_mask,
                    live_counts,
                    self.freeze_dynamic_read,
                    None,
                    decay,
                    self.cfg.fp16_attn,
                    None,
                    use_reentrant=False,
                )
            else:
                x, M = block(
                    x,
                    M,
                    cos,
                    sin,
                    allow_mask,
                    live_counts,
                    freeze_dynamic_read=self.freeze_dynamic_read,
                    stats=stats,
                    decay=decay,
                    fp16_scores=self.cfg.fp16_attn,
                )
            if stats is not None and stats.get("_record_M") and probe_mask is not None:
                stats.setdefault("_M_layers", []).append(
                    M[probe_mask.bool()].detach().float().cpu()
                )
        x = self.norm(x)
        if collect_gates:
            finalized = finalize_stats(stats)
            if probe_mask is not None:
                finalized["_raw_values"] = {
                    k: torch.cat(v).cpu().numpy()
                    for k, v in stats.get("_raw_values", {}).items()
                }
                finalized["_raw_tensors"] = stats.get("_raw_tensors", {})
                finalized["_M_layers"] = stats.get("_M_layers", [])
            return x, finalized
        if return_hidden:
            return x
        return F.linear(x, self.lm_head.weight)

    def forward_long(
        self,
        input_ids: torch.Tensor,
        r_pos: torch.Tensor,
        chunk_size: int = 256,
        return_hidden: bool = False,
    ):
        """Exact chunked-attention inference/eval path for 4k/8k/16k."""
        from .ledger_mask import live_counts_from_rpos

        B, T = input_ids.shape
        include_self = False  # strict Ledger mask s < t <= r(s)
        live_counts = live_counts_from_rpos(r_pos, include_self=include_self)
        plan = build_chunk_plan(
            r_pos,
            live_counts,
            chunk_size,
            self.layers[0].mha.taus,
            self.cfg.n_ref,
            include_self=include_self,
        )
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        x = self.embed_tokens(input_ids)
        M = self.embed_write(x, stats=None)
        for block in self.layers:
            x, M = block(
                x,
                M,
                cos,
                sin,
                None,
                live_counts,
                freeze_dynamic_read=self.freeze_dynamic_read,
                stats=None,
                decay=None,
                fp16_scores=self.cfg.fp16_attn,
                chunk_plan=plan,
            )
        x = self.norm(x)
        if return_hidden:
            return x
        return F.linear(x, self.lm_head.weight)


def build_model(cfg: Phase1Config):
    if cfg.arch == "A":
        return LedgerBaselineModel(cfg)
    if cfg.arch in ("B", "C"):
        return LoomLedgerModel(cfg)
    raise ValueError(f"unknown arch: {cfg.arch}")


def baseline_cfg(n_ref: float, **overrides) -> Phase1Config:
    base = dict(arch="A", n_ref=float(n_ref))
    base.update(overrides)
    return Phase1Config(**base)


def group_b_cfg(n_ref: float, **overrides) -> Phase1Config:
    base = dict(
        arch="B",
        n_ref=float(n_ref),
        static_write=False,
        gate_floor=0.0,
        ffn_x_dim=555,
        ffn_m_dim=278,
        last_ffn_x_dim=858,
    )
    base.update(overrides)
    return Phase1Config(**base)


def group_c_cfg(n_ref: float, **overrides) -> Phase1Config:
    base = dict(
        arch="C",
        n_ref=float(n_ref),
        static_write=True,
        gate_floor=0.2,
        ffn_x_dim=572,
        ffn_m_dim=286,
        last_ffn_x_dim=862,
    )
    base.update(overrides)
    return Phase1Config(**base)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_breakdown(model: nn.Module) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name, p in model.named_parameters():
        key = name.split(".")[0]
        out[key] = out.get(key, 0) + int(p.numel())
    return out
