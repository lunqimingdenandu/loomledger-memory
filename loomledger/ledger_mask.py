# SPDX-License-Identifier: Apache-2.0
# LoomLedger modifications: Group B routing, streaming inference and evaluation. See NOTICE.
"""Ledger access masks and active-key accounting.

Two masks are supported:
  * include_self=False: LoomFormer / strict Ledger mask  s < t <= r(s)
  * include_self=True : original Ledger mask             s <= t <= r(s)

r(s) = min(T - 1, max(s + W, next_occurrence(s))), where next_occurrence is T
when the token type never appears again in the sequence.
"""

from __future__ import annotations

from typing import Tuple

import torch


def compute_rpos(input_ids: torch.Tensor, window: int) -> torch.Tensor:
    """Return r_pos [B, T] (long) for a batch of token ids."""
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [B,T], got {tuple(input_ids.shape)}")
    B, T = input_ids.shape
    device = input_ids.device
    rows = input_ids.detach().cpu().tolist()
    r_all = []
    for seq in rows:
        next_occ = {}
        r_b = [0] * T
        for s in range(T - 1, -1, -1):
            tok = seq[s]
            nxt = next_occ.get(tok, T)
            r_b[s] = min(T - 1, max(s + window, nxt))
            next_occ[tok] = s
        r_all.append(r_b)
    return torch.tensor(r_all, dtype=torch.long, device=device)


def build_allow_mask(
    input_ids: torch.Tensor,
    window: int,
    include_self: bool = False,
    r_pos: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build bool allow mask [B,T,T] and live_counts [B,T].

    allow[b, t, s] is True iff query position t may read key position s.
    live_counts is clamped to >= 1 for safe beta(n) computation.
    """
    if r_pos is None:
        r_pos = compute_rpos(input_ids, window)
    allow, live = build_allow_mask_from_rpos(r_pos, include_self=include_self)
    return allow, live, r_pos


def build_allow_mask_from_rpos(
    r_pos: torch.Tensor,
    include_self: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized mask construction from precomputed r_pos [B,T].

    This is the GPU-friendly path used by the asynchronous data loader: the
    serial Python next-occurrence loop runs in CPU workers, while the O(T^2)
    boolean mask is materialized with vectorized tensor ops on the target
    device.  The interval-coverage formula for live_counts is algebraically
    identical to allow.sum(dim=-1).clamp(min=1) but O(B*T).
    """
    if r_pos.ndim != 2:
        raise ValueError(f"r_pos must be [B,T], got {tuple(r_pos.shape)}")
    B, T = r_pos.shape
    device = r_pos.device
    t_idx = torch.arange(T, device=device).view(1, T, 1)
    s_idx = torch.arange(T, device=device).view(1, 1, T)
    causal = (s_idx <= t_idx) if include_self else (s_idx < t_idx)
    allow = causal & (t_idx <= r_pos.long().unsqueeze(1))
    live = live_counts_from_rpos(r_pos, include_self=include_self)
    return allow, live


def live_counts_from_rpos(
    r_pos: torch.Tensor,
    include_self: bool = False,
) -> torch.Tensor:
    """Exact number of readable keys per query position via interval coverage.

    For strict mask key s is alive for query positions t in [s+1, r(s)]; for
    inclusive self-mask it is [s, r(s)].  A difference array + cumsum therefore
    produces |R(t)| in O(B*T) without constructing the [B,T,T] mask.
    """
    B, T = r_pos.shape
    device = r_pos.device
    s = torch.arange(T, device=device).long()
    start = (s if include_self else (s + 1)).unsqueeze(0).expand(B, T)
    end = r_pos.long().clamp(min=-1, max=T - 1)
    valid = (start <= end) & (start < T)
    vf = valid.to(torch.float32)
    diff = torch.zeros((B, T + 1), device=device, dtype=torch.float32)
    src = torch.where(valid, start, torch.zeros_like(start))
    diff.scatter_add_(1, src, vf)
    e_idx = (end + 1).clamp(min=0, max=T)
    diff.scatter_add_(1, e_idx, -vf)
    return torch.cumsum(diff[:, :T], dim=1).clamp(min=1.0)


def live_count_for_times(
    r_pos_row: torch.Tensor, times: torch.Tensor | list[int], include_self: bool = False
) -> torch.Tensor:
    """Count readable keys at specified query positions for one sequence.

    r_pos_row: [T] long tensor.  times: [Q] positions in [0,T-1].
    Returns counts [Q] long.  For strict masks keys are s<t; for inclusive s<=t.
    """
    T = r_pos_row.numel()
    t = torch.as_tensor(times, dtype=torch.long, device=r_pos_row.device).view(-1)
    s = torch.arange(T, device=r_pos_row.device).view(1, T)
    causal = (s <= t.view(-1, 1)) if include_self else (s < t.view(-1, 1))
    return (causal & (t.view(-1, 1) <= r_pos_row.view(1, T))).sum(dim=-1)


def active_keys_at_position(
    r_pos_row: torch.Tensor, t: int, include_self: bool = False
) -> int:
    """Number of active keys at one query position t (inclusive index)."""
    return int(
        live_count_for_times(r_pos_row, [t], include_self=include_self)[0].item()
    )
