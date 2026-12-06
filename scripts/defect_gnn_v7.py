#!/usr/bin/env python3
"""V7 GNN_LightBoard Core: Hierarchical Lattice GraphMAE + Test-Time Adaptation (TTA).

Direction 1: Models PV cell sub-grids as an explicit topological lattice graph
(4-connected cell neighbors + same-row/col string skip edges) using a pure-PyTorch
Multi-Head Graph Attention Masked Autoencoder (LatticeGraphMAE).

Direction 4: Supports zero-label Test-Time Adaptation (TTA) by updating only the
lightweight input projection adapter on incoming domain-shifted panels.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_subcell_lattice_adjacency(rows: int = 4, cols: int = 8) -> torch.Tensor:
    """Build (32, 32) binary adjacency matrix with self-loops, 4-neighbors, and string edges."""
    n = rows * cols
    adj = torch.eye(n, dtype=torch.bool)
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            # 4-connected physical neighbors
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    adj[u, nr * cols + nc] = True
            # String/busbar periodic skip edges (2-hop along row/col)
            for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    adj[u, nr * cols + nc] = True
    return adj


class LatticeGraphAttentionLayer(nn.Module):
    """Multi-head Graph Attention layer masked by explicit lattice adjacency."""

    def __init__(self, dim: int, nhead: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.nhead = nhead
        self.head_dim = dim // nhead
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D), adj: (N, N) bool."""
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, N, Hd)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Mask out non-neighbors in the lattice graph
        attn = attn.masked_fill(~adj.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.drop(F.softmax(attn, dim=-1))
        agg = (attn @ v).transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop(self.out(agg))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class LatticeGraphMAE(nn.Module):
    """Graph Masked Autoencoder over PV cell DINOv2 lattice graphs."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.in_adapter = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 32, hidden_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.register_buffer("adj", build_subcell_lattice_adjacency(4, 8))
        self.encoder = nn.ModuleList([
            LatticeGraphAttentionLayer(hidden_dim, nhead=nhead) for _ in range(num_layers)
        ])
        self.decoder = LatticeGraphAttentionLayer(hidden_dim, nhead=nhead)
        self.head = nn.Linear(hidden_dim, in_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.in_adapter(x)
        mask_exp = mask.unsqueeze(-1).expand_as(h)
        h = torch.where(mask_exp, self.mask_token.expand_as(h), h)
        h = h + self.pos_emb
        for layer in self.encoder:
            h = layer(h, self.adj)
        h = self.decoder(h, self.adj)
        return F.normalize(self.head(h), p=2, dim=-1)


def train_lattice_graphmae(
    descriptors_list: list[np.ndarray],
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[LatticeGraphMAE, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cells = np.concatenate([d.reshape(-1, 32, 768) for d in descriptors_list], axis=0).astype(np.float32)
    tensor_cells = torch.from_numpy(cells)
    n_cells = tensor_cells.shape[0]

    model = LatticeGraphMAE()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_cells)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_cells, batch_size):
            batch = tensor_cells[perm[start : start + batch_size]]
            mask = torch.rand(batch.shape[0], 32) < 0.25
            mask[:, 0] = True
            pred = model(batch, mask)
            target = F.normalize(batch, p=2, dim=-1)
            cos_loss = (1.0 - (pred[mask] * target[mask]).sum(dim=-1)).mean()
            mse_loss = F.mse_loss(pred[mask], target[mask])
            loss = cos_loss + 0.25 * mse_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        losses.append(round(ep_loss / max(1, n_batches), 5))

    return model, {
        "total_unlabeled_cells": int(n_cells),
        "epochs": epochs,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "train_seconds": round(time.time() - t0, 2),
    }


@torch.no_grad()
def score_lattice_graphmae(model: LatticeGraphMAE, descriptors: np.ndarray) -> np.ndarray:
    """Compute (N_cells, 4, 8) graph reconstruction anomaly score via 4-phase masking."""
    model.eval()
    n_cells = descriptors.shape[0]
    x = torch.from_numpy(descriptors.reshape(n_cells, 32, 768).astype(np.float32))
    target = F.normalize(x, p=2, dim=-1)
    scores = torch.zeros(n_cells, 32, dtype=torch.float32)

    for phase in range(4):
        mask_2d = np.zeros((4, 8), dtype=bool)
        dr, dc = phase // 2, phase % 2
        mask_2d[dr::2, dc::2] = True
        mask = torch.from_numpy(mask_2d.reshape(1, 32)).expand(n_cells, 32)
        pred = model(x, mask)
        err = 1.0 - (pred * target).sum(dim=-1)
        scores[:, mask_2d.reshape(32)] = err[:, mask_2d.reshape(32)]
    return scores.numpy().reshape(n_cells, 4, 8)


def adapt_at_test_time(
    base_model: LatticeGraphMAE,
    target_descriptors: np.ndarray,
    steps: int = 12,
    lr: float = 5e-4,
) -> tuple[LatticeGraphMAE, dict[str, Any]]:
    """Direction 4: Unsupervised Test-Time Adaptation (TTA) on a domain-shifted panel.

    Freezes the GAT encoder/decoder and adapts only the lightweight input adapter
    (in_adapter) over the incoming panel's unlabeled lattice cells.
    """
    import copy

    tta_model = copy.deepcopy(base_model)
    for param in tta_model.parameters():
        param.requires_grad = False
    for param in tta_model.in_adapter.parameters():
        param.requires_grad = True

    x = torch.from_numpy(target_descriptors.reshape(-1, 32, 768).astype(np.float32))
    target = F.normalize(x, p=2, dim=-1)
    opt = torch.optim.AdamW(tta_model.in_adapter.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    tta_model.train()
    losses = []
    for _ in range(steps):
        mask = torch.rand(x.shape[0], 32) < 0.25
        mask[:, 0] = True
        pred = tta_model(x, mask)
        loss = (1.0 - (pred[mask] * target[mask]).sum(dim=-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 5))

    return tta_model, {
        "tta_steps": steps,
        "tta_seconds": round(time.time() - t0, 3),
        "loss_before": losses[0],
        "loss_after": losses[-1],
    }
