#!/usr/bin/env python3
"""Two-Level Hierarchical Lattice GraphMAE for GNN_LightBoard.

Level 1 (Intra-Cell Sub-Grid GAT):
  Models the 4x8 sub-cell grid inside each PV cell (32 nodes, 4-neighbors +
  busbar skip edges) to detect fine local defects (white marks, cracks, spots).

Level 2 (Inter-Cell Panel-String GAT):
  Models all N_cells across the PV panel (e.g., 6x12 = 72 cells) connected by
  same-row/same-col string edges, detecting whole-cell darkening or string-level
  anomalies that intra-cell context alone cannot see.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_grid_adjacency(rows: int, cols: int, include_2hop: bool = True) -> torch.Tensor:
    """Build (rows*cols, rows*cols) boolean adjacency matrix with self-loops."""
    n = rows * cols
    adj = torch.eye(n, dtype=torch.bool)
    hops = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if include_2hop:
        hops = hops + ((-2, 0), (2, 0), (0, -2), (0, 2))
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in hops:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    adj[u, nr * cols + nc] = True
    return adj


class GATBlock(nn.Module):
    """Multi-head Graph Attention block with explicit adjacency masking."""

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
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.masked_fill(~adj.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.drop(F.softmax(attn, dim=-1))
        agg = (attn @ v).transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.drop(self.out(agg))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class HierarchicalLatticeGNN(nn.Module):
    """Two-level Graph Masked Autoencoder (Sub-Cell Graph + Inter-Cell String Graph)."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.in_adapter = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim))

        # Level 1: Intra-cell 4x8 sub-grid
        self.sub_pos = nn.Parameter(torch.randn(1, 32, hidden_dim) * 0.02)
        self.sub_mask = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.register_buffer("sub_adj", build_grid_adjacency(4, 8, include_2hop=True))
        self.sub_enc = nn.ModuleList([GATBlock(hidden_dim, nhead) for _ in range(2)])
        self.sub_dec = GATBlock(hidden_dim, nhead)
        self.sub_head = nn.Linear(hidden_dim, in_dim)

        # Level 2: Inter-cell panel lattice (dynamic size via 2D normalized coords + GAT)
        self.cell_mask = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.cell_pos_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.cell_enc = GATBlock(hidden_dim, nhead)
        self.cell_dec = GATBlock(hidden_dim, nhead)
        self.cell_head = nn.Linear(hidden_dim, hidden_dim)

    def forward_subcell(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 32, 768), mask: (B, 32) bool -> (pred_tokens, pooled_cell_emb)."""
        h = self.in_adapter(x)
        h_masked = torch.where(mask.unsqueeze(-1).expand_as(h), self.sub_mask.expand_as(h), h)
        h_masked = h_masked + self.sub_pos
        for layer in self.sub_enc:
            h_masked = layer(h_masked, self.sub_adj)
        dec = self.sub_dec(h_masked, self.sub_adj)
        pred = F.normalize(self.sub_head(dec), p=2, dim=-1)

        # Clean unmasked pooled cell embedding for Level-2 graph
        with torch.no_grad():
            h_clean = self.in_adapter(x) + self.sub_pos
            for layer in self.sub_enc:
                h_clean = layer(h_clean, self.sub_adj)
            cell_emb = F.normalize(h_clean.mean(dim=1), p=2, dim=-1)
        return pred, cell_emb

    def forward_panel_graph(
        self,
        cell_embs: torch.Tensor,
        cell_coords: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """cell_embs: (1, N_cells, D), cell_coords: (1, N_cells, 2) in [0,1], adj: (N_cells, N_cells)."""
        pos = self.cell_pos_mlp(cell_coords)
        h = torch.where(mask.unsqueeze(-1).expand_as(cell_embs), self.cell_mask.expand_as(cell_embs), cell_embs)
        h = h + pos
        h = self.cell_enc(h, adj)
        h = self.cell_dec(h, adj)
        return F.normalize(self.cell_head(h), p=2, dim=-1)


def infer_panel_cell_graph(n_cells: int, aspect_hw: float = 0.67) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer (rows, cols) cell lattice geometry & normalized (r, c) coords for N_cells."""
    best_r, best_c = 1, n_cells
    best_err = 1e9
    for r in range(1, n_cells + 1):
        if n_cells % r == 0:
            c = n_cells // r
            err = abs((r / max(c, 1)) - aspect_hw)
            if err < best_err:
                best_err = err
                best_r, best_c = r, c
    adj = build_grid_adjacency(best_r, best_c, include_2hop=True)
    coords = []
    for r in range(best_r):
        for c in range(best_c):
            coords.append([r / max(best_r - 1, 1), c / max(best_c - 1, 1)])
    return adj, torch.tensor(coords, dtype=torch.float32).unsqueeze(0)


def train_hierarchical_gnn(
    panel_descriptors: list[np.ndarray],
    epochs_lvl1: int = 20,
    epochs_lvl2: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[HierarchicalLatticeGNN, dict[str, Any]]:
    """Train Level-1 (sub-cell) and Level-2 (inter-cell string) purely unsupervised."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HierarchicalLatticeGNN()

    # Stage 1: Train Level-1 Sub-Cell GAT
    all_cells = np.concatenate([d.reshape(-1, 32, 768) for d in panel_descriptors], axis=0).astype(np.float32)
    t_cells = torch.from_numpy(all_cells)
    n_total = t_cells.shape[0]
    opt1 = torch.optim.AdamW(
        list(model.in_adapter.parameters()) + [model.sub_pos, model.sub_mask]
        + list(model.sub_enc.parameters()) + list(model.sub_dec.parameters()) + list(model.sub_head.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    t0 = time.time()
    model.train()
    l1_losses = []
    for _ in range(epochs_lvl1):
        perm = torch.randperm(n_total)
        ep_loss, nb = 0.0, 0
        for s in range(0, n_total, batch_size):
            b = t_cells[perm[s : s + batch_size]]
            mask = torch.rand(b.shape[0], 32) < 0.25
            mask[:, 0] = True
            pred, _ = model.forward_subcell(b, mask)
            tgt = F.normalize(b, p=2, dim=-1)
            loss = (1.0 - (pred[mask] * tgt[mask]).sum(dim=-1)).mean() + 0.25 * F.mse_loss(pred[mask], tgt[mask])
            opt1.zero_grad()
            loss.backward()
            opt1.step()
            ep_loss += float(loss.item())
            nb += 1
        l1_losses.append(round(ep_loss / max(1, nb), 5))

    # Precompute Level-1 cell embeddings per panel for Stage 2
    model.eval()
    panel_graphs = []
    with torch.no_grad():
        for d in panel_descriptors:
            nc = d.shape[0]
            x = torch.from_numpy(d.reshape(nc, 32, 768).astype(np.float32))
            _, c_emb = model.forward_subcell(x, torch.zeros(nc, 32, dtype=torch.bool))
            adj, coords = infer_panel_cell_graph(nc)
            panel_graphs.append((c_emb.unsqueeze(0), coords, adj))

    # Stage 2: Train Level-2 Inter-Cell String GAT
    opt2 = torch.optim.AdamW(
        [model.cell_mask] + list(model.cell_pos_mlp.parameters())
        + list(model.cell_enc.parameters()) + list(model.cell_dec.parameters()) + list(model.cell_head.parameters()),
        lr=lr, weight_decay=1e-4,
    )
    model.train()
    l2_losses = []
    for _ in range(epochs_lvl2):
        ep_loss = 0.0
        for c_emb, coords, adj in panel_graphs:
            nc = c_emb.shape[1]
            mask = torch.rand(1, nc) < 0.20
            mask[0, 0] = True
            pred = model.forward_panel_graph(c_emb, coords, adj, mask)
            loss = (1.0 - (pred[mask] * c_emb[mask]).sum(dim=-1)).mean()
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            ep_loss += float(loss.item())
        l2_losses.append(round(ep_loss / max(1, len(panel_graphs)), 5))

    return model, {
        "total_unlabeled_panels": len(panel_descriptors),
        "total_unlabeled_cells": int(n_total),
        "lvl1_loss": [l1_losses[0], l1_losses[-1]],
        "lvl2_loss": [l2_losses[0], l2_losses[-1]],
        "train_seconds": round(time.time() - t0, 2),
    }


@torch.no_grad()
def score_hierarchical_gnn(model: HierarchicalLatticeGNN, descriptors: np.ndarray) -> dict[str, np.ndarray]:
    """Return subcell_score (N,4,8), cell_string_score (N,), and fused_score (N,4,8)."""
    model.eval()
    nc = descriptors.shape[0]
    x = torch.from_numpy(descriptors.reshape(nc, 32, 768).astype(np.float32))
    tgt = F.normalize(x, p=2, dim=-1)

    sub_scores = torch.zeros(nc, 32, dtype=torch.float32)
    for phase in range(4):
        m2 = np.zeros((4, 8), dtype=bool)
        m2[phase // 2 :: 2, phase % 2 :: 2] = True
        mask = torch.from_numpy(m2.reshape(1, 32)).expand(nc, 32)
        pred, c_emb = model.forward_subcell(x, mask)
        err = 1.0 - (pred * tgt).sum(dim=-1)
        sub_scores[:, m2.reshape(32)] = err[:, m2.reshape(32)]

    # Level-2 leave-one-out / 4-phase cell masking
    adj, coords = infer_panel_cell_graph(nc)
    c_emb_in = c_emb.unsqueeze(0)
    cell_scores = torch.zeros(nc, dtype=torch.float32)
    for phase in range(4):
        cmask = torch.zeros(1, nc, dtype=torch.bool)
        cmask[0, phase::4] = True
        cpred = model.forward_panel_graph(c_emb_in, coords, adj, cmask)
        cerr = 1.0 - (cpred[0] * c_emb).sum(dim=-1)
        cell_scores[phase::4] = cerr[phase::4]

    sub_np = sub_scores.numpy().reshape(nc, 4, 8)
    cell_np = cell_scores.numpy()
    # Combine fine intra-cell score with inter-cell string context score
    fused = sub_np + 0.35 * cell_np[:, None, None]
    return {
        "subcell_score": sub_np,
        "cell_string_score": cell_np,
        "fused_score": fused,
    }
