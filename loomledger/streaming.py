# SPDX-License-Identifier: Apache-2.0
# LoomLedger modifications: Group B routing, streaming inference and evaluation. See NOTICE.
"""Single-sequence Group B. Persistent cache contains only keys needed for the next query."""

import math
import torch
from .model import build_model, Phase1Config


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = Phase1Config(**ck["config"])
    if cfg.arch != "B":
        raise ValueError("Group B only")
    cfg.fp16_attn = False
    m = build_model(cfg)
    m.load_state_dict(ck["model"], strict=True)
    return m.eval().to(device)


class LedgerStream:
    def __init__(self, model, block=128):
        self.model = model
        self.device = model.embed_tokens.weight.device
        self.cfg = model.cfg
        self.block = block
        if block < 1 or self.cfg.arch != "B" or model.training:
            raise ValueError("need eval Group B and positive block")
        self.reset()

    def reset(self):
        self.t = 0
        self.entries = []
        self.kv = {}
        self.prev = {}

    def shift(self, layer, m, prev):
        if layer in self.prev:
            prev[:, 0].copy_(self.prev[layer])
        self.prev[layer] = m[:, -1].clone()
        return prev

    def attend(self, layer, q, k, qp, kp, v):
        # Concatenate compact [position, head, channel] arrays only for this layer.
        if layer in self.kv:
            allkv = tuple(
                torch.cat((a, b[0]), 0) for a, b in zip(self.kv[layer], (k, kp, v))
            )
        else:
            allkv = (k[0], kp[0], v[0])
        self.kv[layer] = tuple(a.index_select(0, self.keep) for a in allkv)
        kt, kpt, vt = (a.transpose(0, 1) for a in allkv)
        scores = q[0].transpose(0, 1) @ kt.transpose(1, 2)
        pos = qp[0].transpose(0, 1) @ kpt.transpose(1, 2)
        scores.addcmul_(pos, self.decay).mul_(self.scale)
        scores.masked_fill_(~self.mask, torch.finfo(scores.dtype).min)
        out = (scores.softmax(-1) @ vt) * self.valid
        return out.transpose(0, 1).unsqueeze(0)

    def _advance(self, tokens):
        start = self.t
        end = start + len(tokens)
        items = self.entries + list(enumerate(tokens, start))
        # A duplicate at u displaces its predecessor AFTER query u.
        next_pos = {}
        expiry = [end] * len(items)
        for i in reversed(range(len(items))):
            s, x = items[i]
            expiry[i] = max(s + self.cfg.window, next_pos.get(x, end))
            next_pos[x] = s
        keep = [i for i, e in enumerate(expiry) if e >= end]
        dev = self.device
        self.keep = torch.tensor(keep, device=dev, dtype=torch.long)
        qi = torch.arange(start, end, device=dev)
        ki = torch.tensor([s for s, _ in items], device=dev)
        delta = qi[:, None] - ki[None, :]
        self.mask = (delta > 0) & (qi[:, None] <= torch.tensor(expiry, device=dev))
        live = self.mask.sum(-1)
        self.valid = (live > 0)[:, None]
        self.scale = (
            live.float().clamp_min(1).log2() / math.log2(self.cfg.n_ref)
        ).clamp_min(1)[:, None] / math.sqrt(self.cfg.d_head)
        taus = self.model.layers[0].mha.taus.float()[:, None, None]
        self.decay = torch.pow(2.0, -delta.float().clamp_min_(0) / taus)
        freq = 1.0 / (
            self.cfg.rope_theta
            ** (
                torch.arange(0, self.cfg.rope_dim, 2, device=dev, dtype=torch.float32)
                / self.cfg.rope_dim
            )
        )
        angles = torch.outer(qi.float(), freq).repeat(1, 2)
        cos, sin = angles.cos(), angles.sin()
        x = self.model.embed_tokens(torch.tensor([tokens], device=dev))
        m = self.model.embed_write(x, stats=None)
        for layer in self.model.layers:
            x, m = layer(
                x,
                m,
                cos,
                sin,
                None,
                None,
                freeze_dynamic_read=self.model.freeze_dynamic_read,
                chunk_plan=self,
            )
        self.t = end
        self.entries = [items[i] for i in keep]
        del self.keep, self.mask, self.valid, self.scale, self.decay
        return self.model.norm(x)

    @torch.inference_mode()
    def push(self, ids, all_hidden=False):
        if isinstance(ids, torch.Tensor):
            ids = ids.flatten().tolist()
        if len(ids) == 0:
            raise ValueError("empty input")
        out = []
        for lo in range(0, len(ids), self.block):
            h = self._advance(list(map(int, ids[lo : lo + self.block])))
            if all_hidden:
                out.append(h)
        if all_hidden:
            return torch.cat(out, 1)
        return self.model.lm_head(h[:, -1])

    def step(self, token):
        return self.push([token])

    def tensors(self):
        return [a for kv in self.kv.values() for a in kv], list(self.prev.values())
