"""HyDreaT: Hybrid Shared-Dense + Stage-Elastic Top.Ic SOM MoE Language Model (IGCT).

Copyright (c) 2026 Petros Petrakis (Πέτρος Πετράκης). All Rights Reserved.
Proprietary research model part of the Top.Ic / Lightstorm project. No license is granted
for copying, modification, redistribution, or commercial/non-commercial use without explicit
written permission from the author.

Architecture (Improved Top.Ic model for Incremental Grade-by-Grade Continual Training - IGCT):
  - Outer Shared Dense layers (RMSNorm, RoPE, SwiGLU) to anchor syntax & subject-binding
    and prevent MoE bypass ('suburb effect') at larger parameter scales.
  - Middle Mixture-of-Experts layers supporting:
      * router='topic'  : Topographic SOM MoE on a 2D torus (winner + 4 cardinal neighbors, k=5)
                          with Stage-Elastic sigma_floor (pulsing e.g. 1.25 -> 0.85 per Grade)
                          and persistent `sigma_buf` inside `state_dict`.
      * router='softmax': Standard Softmax Top-K MoE baseline with Switch load-balancing loss.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MasterMoEConfig:
    vocab_size: int = 8194
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.0
    moe_layers: tuple[int, ...] = (2, 3)  # Middle layers are MoE; outer layers are Shared Dense
    side: int = 8                         # 8x8 = 64 experts on a 2D torus
    k: int = 5                            # Winner + 4 cardinal torus neighbors
    expert_hidden: int = 96
    router: str = "topic"                 # 'topic' or 'softmax'
    lb_coef: float = 0.01


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(max_seq_len).float()
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def torus_distances(side: int) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij"), dim=-1).reshape(-1, 2).float()
    diff = (coords[:, None, :] - coords[None, :, :]).abs()
    diff = torch.minimum(diff, side - diff)
    return diff.pow(2).sum(-1).sqrt()


def torus_cross(side: int) -> torch.Tensor:
    idx = torch.arange(side * side).reshape(side, side)
    up = torch.roll(idx, 1, dims=0)
    down = torch.roll(idx, -1, dims=0)
    left = torch.roll(idx, 1, dims=1)
    right = torch.roll(idx, -1, dims=1)
    return torch.stack([idx, up, down, left, right], dim=-1).reshape(-1, 5)


class SparseExperts(nn.Module):
    def __init__(self, n_experts: int, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n_experts, d_model, hidden) * (d_model ** -0.5))
        self.w2 = nn.Parameter(torch.randn(n_experts, hidden, d_model) * (hidden ** -0.5))

    def forward(self, x: torch.Tensor, idx: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        N, k = idx.shape
        out = torch.zeros_like(x)
        flat_idx, flat_w = idx.reshape(-1), weight.reshape(-1)
        tok = torch.arange(N, device=x.device).repeat_interleave(k)
        for e in torch.unique(flat_idx).tolist():
            sel = (flat_idx == e).nonzero(as_tuple=True)[0]
            t = tok[sel]
            h = F.silu(x[t] @ self.w1[e]) @ self.w2[e]
            out.index_add_(0, t, (h * flat_w[sel, None]).to(out.dtype))
        return out


class SoftmaxMoELayer(nn.Module):
    def __init__(self, cfg: MasterMoEConfig) -> None:
        super().__init__()
        self.n = cfg.side * cfg.side
        self.k = cfg.k
        self.gate = nn.Linear(cfg.d_model, self.n, bias=False)
        self.experts = SparseExperts(self.n, cfg.d_model, cfg.expert_hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        x_flat = x.reshape(-1, shape[-1])
        probs = self.gate(x_flat).float().softmax(-1)
        w, idx = probs.topk(self.k, dim=-1)
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        y = self.experts(x_flat, idx, w)
        frac = F.one_hot(idx[:, 0], self.n).float().mean(0)
        lb = self.n * (frac * probs.mean(0)).sum()
        return y.reshape(shape), lb


class ElasticTopIcMoELayer(nn.Module):
    """Topographic SOM MoE with Stage-Elastic sigma_floor for IGCT continual learning."""

    def __init__(self, cfg: MasterMoEConfig, layer_seed: int = 0) -> None:
        super().__init__()
        self.n = cfg.side * cfg.side
        self.k = cfg.k
        self.experts = SparseExperts(self.n, cfg.d_model, cfg.expert_hidden)
        g = torch.Generator().manual_seed(1234 + layer_seed)
        self.register_buffer("keys", torch.randn(self.n, cfg.d_model, generator=g) * 0.1)
        self.register_buffer("D", torus_distances(cfg.side))
        self.register_buffer("cross", torus_cross(cfg.side))
        self.register_buffer("sigma_buf", torch.tensor(1.25))
        self.eta: float = 0.03
        self.last_x: torch.Tensor | None = None
        self.last_win: torch.Tensor | None = None

    @property
    def sigma(self) -> float:
        return float(self.sigma_buf.item())

    @sigma.setter
    def sigma(self, val: float) -> None:
        self.sigma_buf.fill_(val)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = x.shape
        x_flat = x.reshape(-1, shape[-1])
        dist = torch.cdist(x_flat.detach().float(), self.keys)
        win = dist.argmin(-1)
        members = self.cross[win]
        d = self.D[win[:, None], members]
        sig = float(self.sigma_buf.item())
        w = torch.exp(-d.pow(2) / (2 * (sig ** 2)))
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        y = self.experts(x_flat, members, w)
        if self.training:
            self.last_x = x_flat.detach().float()
            self.last_win = win
        return y.reshape(shape), torch.tensor(0.0, device=x.device)

    @torch.no_grad()
    def som_step(self) -> None:
        if self.last_x is None or self.last_win is None:
            return
        sig = float(self.sigma_buf.item())
        h = torch.exp(-self.D[self.last_win].pow(2) / (2 * (sig ** 2)))
        mass = h.sum(0)
        target = (h.T @ self.last_x) / mass.clamp_min(1e-8)[:, None]
        self.keys += self.eta * (mass > 1e-8).float()[:, None] * (target - self.keys)
        self.last_x = None
        self.last_win = None


class MasterBlock(nn.Module):
    def __init__(self, cfg: MasterMoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.is_moe = layer_idx in cfg.moe_layers
        if not self.is_moe:
            self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)
        elif cfg.router == "softmax":
            self.mlp = SoftmaxMoELayer(cfg)
        else:
            self.mlp = ElasticTopIcMoELayer(cfg, layer_seed=layer_idx * 17)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.is_moe:
            y, aux_lb = self.mlp(self.norm2(x))
            return x + y, aux_lb
        return x + self.mlp(self.norm2(x)), torch.tensor(0.0, device=x.device)


class DevelopmentalMoELM(nn.Module):
    def __init__(self, cfg: MasterMoEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MasterBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02 / math.sqrt(2 * self.cfg.n_layers))
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_som_schedule(self, sigma: float, eta: float) -> None:
        for blk in self.blocks:
            if blk.is_moe and isinstance(blk.mlp, ElasticTopIcMoELayer):
                blk.mlp.sigma = sigma
                blk.mlp.eta = eta

    def som_step(self) -> None:
        for blk in self.blocks:
            if blk.is_moe and isinstance(blk.mlp, ElasticTopIcMoELayer):
                blk.mlp.som_step()

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.tok_emb(idx)
        lb_total = torch.tensor(0.0, device=idx.device)
        for blk in self.blocks:
            x, lb = blk(x, self.rope_cos, self.rope_sin)
            lb_total = lb_total + lb
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = ce + (self.cfg.lb_coef * lb_total if self.cfg.router == "softmax" else 0.0)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.01,
        top_k: int = 1,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k == 1:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if eos_id is not None and idx.size(0) == 1 and next_id.item() == eos_id:
                break
        return idx
