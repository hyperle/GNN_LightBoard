#!/usr/bin/env python3
"""Gauge-Invariant Cross-Cell Symmetry-Breaking & Order-Preserving Anytime UAD.

Decisive architecture after component ablation:
  1. Isolated Full-Budget Backbone (b = 1.00):
     Trains purely with NormalTailSuppressionLoss (zero interference from
     degraded budgets), matching full-capacity reconstruction fidelity.
  2. Additive Cross-Cell Periodic Symmetry-Breaking Gate:
     Preserves low-contrast defect signals under low_light/motion_blur (no
     multiplicative attenuation), while boosting localized structural outliers
     that break the panel-wide (4x8) periodic consensus.
  3. True Lightweight Anytime Branches (b in {0.25, 0.50}):
     Dedicated compact sub-cell GAT branches (32-D / 64-D, 1-layer at b=0.25)
     distilled from the frozen b=1.00 teacher, calibrated via OrderPreservingAdapter.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gnn_lightboard.hierarchical_gnn import GATBlock, build_grid_adjacency, infer_panel_cell_graph


VALID_BUDGETS = (0.25, 0.50, 1.00)


class SymmetryBreakingGatedBlock(nn.Module):
    """Additive Cross-Cell Periodic Symmetry-Breaking Gate on (N_cells, 1, 4, 8).

    Never attenuates weak/diffused defect residuals; instead adds a gated
    positive contrast term where a sub-cell breaks the panel-wide periodic
    consensus at (r, c) AND exceeds its cell-local baseline.
    """

    def __init__(self):
        super().__init__()
        self.gate_conv = nn.Conv2d(2, 1, kernel_size=1)
        self.alpha = nn.Parameter(torch.tensor(0.25))
        nn.init.constant_(self.gate_conv.bias, -1.0)
        nn.init.constant_(self.gate_conv.weight, 0.5)

    def forward(self, err_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """err_grid: (N_cells, 1, 4, 8) -> (enhanced_err, gate_map)."""
        periodic_med = err_grid.median(dim=0, keepdim=True).values
        periodic_mad = (err_grid - periodic_med).abs().median(dim=0, keepdim=True).values + 1e-4

        flat = err_grid.flatten(2)
        cell_med = flat.median(dim=-1).values.view(-1, 1, 1, 1)
        cell_mad = (flat - cell_med.view(-1, 1, 1)).abs().median(dim=-1).values.view(-1, 1, 1, 1) + 1e-4

        excess_periodic = F.relu(err_grid - periodic_med)
        sym_break = (excess_periodic / periodic_mad).clamp(max=8.0)
        env_excess = (F.relu(err_grid - cell_med) / cell_mad).clamp(max=8.0)

        gate = torch.sigmoid(self.gate_conv(torch.cat([sym_break, env_excess], dim=1)))
        alpha = torch.clamp(self.alpha, 0.0, 0.6)
        out = err_grid + alpha * gate * excess_periodic
        return out, gate


class SubcellBranch(nn.Module):
    """Sub-cell 4x8 Lattice GAT-MAE for a specific compute budget."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, nhead: int = 4, n_enc_layers: int = 2):
        super().__init__()
        self.in_adapter = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.sub_pos = nn.Parameter(torch.randn(1, 32, hidden_dim) * 0.02)
        self.sub_mask = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.register_buffer("sub_adj", build_grid_adjacency(4, 8, include_2hop=True))
        self.sub_enc = nn.ModuleList([GATBlock(hidden_dim, nhead) for _ in range(n_enc_layers)])
        self.sub_dec = GATBlock(hidden_dim, nhead)
        self.sub_head = nn.Linear(hidden_dim, in_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        h = self.in_adapter(x)
        h_masked = torch.where(mask.unsqueeze(-1), self.sub_mask.expand(b, 32, -1), h)
        z = h_masked + self.sub_pos
        for blk in self.sub_enc:
            z = blk(z, self.sub_adj)
        pooled = F.normalize(z.mean(dim=1), p=2, dim=-1)
        dec = self.sub_dec(z, self.sub_adj)
        pred = F.normalize(self.sub_head(dec), p=2, dim=-1)
        return pred, pooled


class DegradableGatedLatticeModel(nn.Module):
    """Unified Anytime Symmetry-Breaking Gated Lattice GraphMAE with isolated budgets."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        self.branches = nn.ModuleDict({
            "b_100": SubcellBranch(in_dim, hidden_dim, nhead=nhead, n_enc_layers=2),
            "b_50": SubcellBranch(in_dim, max(16, hidden_dim // 2), nhead=nhead, n_enc_layers=2),
            "b_25": SubcellBranch(in_dim, max(16, hidden_dim // 4), nhead=max(2, nhead // 2), n_enc_layers=1),
        })
        self.gated_block = SymmetryBreakingGatedBlock()

        self.cell_mask = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.cell_pos_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.cell_enc = GATBlock(hidden_dim, nhead)
        self.cell_dec = GATBlock(hidden_dim, nhead)
        self.cell_head = nn.Linear(hidden_dim, hidden_dim)

    @staticmethod
    def _bkey(budget: float) -> str:
        return f"b_{int(round(budget * 100))}"

    def forward_subcell(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        budget: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred, pooled = self.branches[self._bkey(budget)](x, mask)
        tgt = F.normalize(x, p=2, dim=-1)
        raw_err = (1.0 - (pred * tgt).sum(dim=-1)).view(x.shape[0], 1, 4, 8)
        _, gate_map = self.gated_block(raw_err)
        return pred, pooled, gate_map.squeeze(1)

    def forward_panel_cells(
        self,
        cell_embs: torch.Tensor,
        coords: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor,
        budget: float = 1.0,
    ) -> torch.Tensor:
        pos = self.cell_pos_mlp(coords)
        if pos.dim() == 2:
            pos = pos.unsqueeze(0)
        h = torch.where(mask.unsqueeze(-1), self.cell_mask.expand_as(cell_embs), cell_embs)
        z = self.cell_enc(h + pos, adj)
        dec = self.cell_dec(z, adj)
        return F.normalize(self.cell_head(dec), p=2, dim=-1)


class NormalTailSuppressionLoss(nn.Module):
    """Reconstruction loss + quantile-targeted upper-tail penalty on normal samples."""

    def __init__(self, tail_quantile: float = 0.90, tail_weight: float = 0.20):
        super().__init__()
        self.tail_quantile = tail_quantile
        self.tail_weight = tail_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        tgt = F.normalize(target, p=2, dim=-1)
        pred_n = F.normalize(pred, p=2, dim=-1)
        cos_err = 1.0 - (pred_n * tgt).sum(dim=-1)
        mse_err = F.mse_loss(pred_n, tgt, reduction="none").mean(dim=-1)
        node_err = cos_err + 0.25 * mse_err
        base_loss = node_err.mean()

        flat = node_err.reshape(-1)
        if flat.numel() >= 10:
            q_val = torch.quantile(flat.detach(), self.tail_quantile)
            tail_excess = F.relu(flat - q_val)
            return base_loss + self.tail_weight * tail_excess.mean()
        return base_loss


class OrderPreservingAdapter(nn.Module):
    """Lightweight unsupervised projection aligning budget b < 1.0 scores to b = 1.0."""

    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(self, scores_low: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_scale) * scores_low + self.shift


def mmd_1d_rbf(x: torch.Tensor, y: torch.Tensor, bandwidths: tuple[float, ...] = (0.02, 0.05, 0.15)) -> torch.Tensor:
    """1D RBF-MMD between two score distributions."""
    x = x.reshape(-1, 1)[:512]
    y = y.reshape(-1, 1)[:512]
    loss = torch.zeros((), device=x.device, dtype=x.dtype)
    dxx = (x - x.T) ** 2
    dyy = (y - y.T) ** 2
    dxy = (x - y.T) ** 2
    for bw in bandwidths:
        gamma = 1.0 / (2.0 * bw * bw)
        loss = loss + torch.exp(-gamma * dxx).mean() + torch.exp(-gamma * dyy).mean() - 2.0 * torch.exp(-gamma * dxy).mean()
    return loss / len(bandwidths)


def train_degradable_gated_model(
    panel_descriptors_list: list[np.ndarray],
    epochs_lvl1: int = 25,
    epochs_lvl2: int = 30,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[DegradableGatedLatticeModel, dict[float, OrderPreservingAdapter], dict[str, Any]]:
    """Train isolated b=1.00 backbone cleanly, then distill b=0.50 and b=0.25."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = DegradableGatedLatticeModel(in_dim=768, hidden_dim=128, nhead=4)
    criterion = NormalTailSuppressionLoss(tail_quantile=0.90, tail_weight=0.20)

    all_cells = np.concatenate([d.reshape(-1, 32, 768) for d in panel_descriptors_list], axis=0)
    cells_t = torch.from_numpy(all_cells.astype(np.float32))
    n_cells = cells_t.shape[0]
    batch_size = min(64, n_cells)

    t0 = time.time()
    model.train()

    # Stage 1a: Train full-budget b=1.00 + SymmetryBreakingGatedBlock cleanly
    opt_full = torch.optim.AdamW(
        list(model.branches["b_100"].parameters()) + list(model.gated_block.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    lvl1_losses: list[float] = []
    for _ in range(epochs_lvl1):
        perm = rng.permutation(n_cells)
        ep_loss, steps = 0.0, 0
        for s in range(0, n_cells, batch_size):
            batch = cells_t[perm[s : s + batch_size]]
            mask = torch.rand(batch.shape[0], 32) < 0.25
            mask[:, 0] = True
            opt_full.zero_grad()
            pred, _, _ = model.forward_subcell(batch, mask, budget=1.0)
            loss_rec = criterion(pred[mask], batch[mask])
            tgt = F.normalize(batch, p=2, dim=-1)
            raw_err = (1.0 - (pred * tgt).sum(dim=-1)).view(batch.shape[0], 1, 4, 8)
            gated_err, _ = model.gated_block(raw_err)
            # Mildly penalize normal gate inflation without suppressing base error
            loss = loss_rec + 0.05 * (gated_err - raw_err).mean()
            loss.backward()
            opt_full.step()
            ep_loss += float(loss_rec.item())
            steps += 1
        lvl1_losses.append(ep_loss / max(steps, 1))

    # Stage 1b: Distill compact b=0.50 and b=0.25 branches from FROZEN b=1.00 teacher
    for p in model.branches["b_100"].parameters():
        p.requires_grad_(False)
    for p in model.gated_block.parameters():
        p.requires_grad_(False)

    opt_deg = torch.optim.AdamW(
        list(model.branches["b_50"].parameters()) + list(model.branches["b_25"].parameters()),
        lr=lr * 1.5,
        weight_decay=1e-4,
    )
    for _ in range(max(12, epochs_lvl1)):
        perm = rng.permutation(n_cells)
        for s in range(0, n_cells, batch_size):
            batch = cells_t[perm[s : s + batch_size]]
            mask = torch.rand(batch.shape[0], 32) < 0.25
            mask[:, 0] = True
            with torch.no_grad():
                pred_teacher, _, _ = model.forward_subcell(batch, mask, budget=1.0)
            opt_deg.zero_grad()
            loss_d = torch.zeros(())
            for bud in (0.50, 0.25):
                pred_b, _, _ = model.forward_subcell(batch, mask, budget=bud)
                loss_d = loss_d + 0.6 * criterion(pred_b[mask], batch[mask]) + 0.4 * F.mse_loss(pred_b[mask], pred_teacher[mask])
            loss_d.backward()
            opt_deg.step()

    # Stage 2: Level-2 panel string training at b=1.00
    model.eval()
    panel_graphs = []
    with torch.no_grad():
        for d in panel_descriptors_list:
            n_c = d.shape[0]
            p_cells = torch.from_numpy(d.reshape(n_c, 32, 768).astype(np.float32))
            _, cell_embs, _ = model.forward_subcell(p_cells, torch.zeros((n_c, 32), dtype=torch.bool), budget=1.0)
            adj, coords = infer_panel_cell_graph(n_c)
            panel_graphs.append((cell_embs.unsqueeze(0), coords, adj))

    model.train()
    opt_l2 = torch.optim.AdamW(
        [model.cell_mask]
        + list(model.cell_pos_mlp.parameters())
        + list(model.cell_enc.parameters())
        + list(model.cell_dec.parameters())
        + list(model.cell_head.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    lvl2_losses: list[float] = []
    for _ in range(epochs_lvl2):
        ep_loss = 0.0
        for c_emb, coords, adj in panel_graphs:
            n_c = c_emb.shape[1]
            mask = torch.rand(1, n_c) < 0.20
            mask[0, 0] = True
            opt_l2.zero_grad()
            pred_emb = model.forward_panel_cells(c_emb, coords, adj, mask, budget=1.0)
            loss = (1.0 - (pred_emb[mask] * c_emb[mask]).sum(dim=-1)).mean()
            loss.backward()
            opt_l2.step()
            ep_loss += float(loss.item())
        lvl2_losses.append(ep_loss / max(len(panel_graphs), 1))

    # Stage 3: Fit OrderPreservingAdapters for b < 1.0
    model.eval()
    adapters: dict[float, OrderPreservingAdapter] = {}
    with torch.no_grad():
        sample_cells = cells_t[: min(256, n_cells)]
        tgt_s = F.normalize(sample_cells, p=2, dim=-1)
        m2 = np.zeros((4, 8), dtype=bool)
        m2[0::2, 0::2] = True
        cal_mask = torch.from_numpy(m2.reshape(1, 32)).expand(sample_cells.shape[0], 32)
        pred_full, _, _ = model.forward_subcell(sample_cells, cal_mask, budget=1.0)
        s_full = (1.0 - (pred_full * tgt_s).sum(dim=-1))[cal_mask].detach()

        for bud in (0.25, 0.50):
            pred_low, _, _ = model.forward_subcell(sample_cells, cal_mask, budget=bud)
            s_low = (1.0 - (pred_low * tgt_s).sum(dim=-1))[cal_mask].detach()
            adapter = OrderPreservingAdapter()
            with torch.enable_grad():
                ad_opt = torch.optim.Adam(adapter.parameters(), lr=5e-2)
                for _ in range(80):
                    ad_opt.zero_grad()
                    s_cal = adapter(s_low)
                    loss_ad = mmd_1d_rbf(s_cal, s_full) + 2.0 * F.l1_loss(torch.sort(s_cal)[0], torch.sort(s_full)[0])
                    loss_ad.backward()
                    ad_opt.step()
            adapters[bud] = adapter

    return model, adapters, {
        "total_unlabeled_panels": len(panel_descriptors_list),
        "total_unlabeled_cells": int(n_cells),
        "lvl1_loss": [round(lvl1_losses[0], 5), round(lvl1_losses[-1], 5)],
        "lvl2_loss": [round(lvl2_losses[0], 5), round(lvl2_losses[-1], 5)],
        "train_seconds": round(time.time() - t0, 2),
    }


@torch.no_grad()
def score_degradable_gated_model(
    model: DegradableGatedLatticeModel,
    panel_descriptors: np.ndarray,
    budget: float = 1.0,
    adapter: OrderPreservingAdapter | None = None,
    use_gate: bool = True,
) -> dict[str, np.ndarray]:
    """Score a panel at compute budget b in {0.25, 0.50, 1.00} using 4-phase checkerboard masking."""
    model.eval()
    n_c = panel_descriptors.shape[0]
    p_cells = torch.from_numpy(panel_descriptors.reshape(n_c, 32, 768).astype(np.float32))
    tgt = F.normalize(p_cells, p=2, dim=-1)

    sub_err_flat = torch.zeros(n_c, 32, dtype=torch.float32)
    cell_embs = None
    for phase in range(4):
        m2 = np.zeros((4, 8), dtype=bool)
        m2[phase // 2 :: 2, phase % 2 :: 2] = True
        mask = torch.from_numpy(m2.reshape(1, 32)).expand(n_c, 32)
        pred_sub, c_emb, _ = model.forward_subcell(p_cells, mask, budget=budget)
        err = 1.0 - (pred_sub * tgt).sum(dim=-1)
        sub_err_flat[:, m2.reshape(32)] = err[:, m2.reshape(32)]
        cell_embs = c_emb if cell_embs is None else (cell_embs + c_emb)
    cell_embs = F.normalize(cell_embs / 4.0, p=2, dim=-1)

    raw_err = sub_err_flat.view(n_c, 1, 4, 8)
    gated_err, gate_map = model.gated_block(raw_err)
    sub_err = gated_err.squeeze(1) if use_gate else raw_err.squeeze(1)

    if adapter is not None and budget < 1.0:
        sub_err = adapter(sub_err)

    if budget >= 1.0:
        adj, coords_t = infer_panel_cell_graph(n_c)
        c_emb_in = cell_embs.unsqueeze(0)
        cell_err = torch.zeros(n_c, dtype=torch.float32)
        for phase in range(4):
            cmask = torch.zeros(1, n_c, dtype=torch.bool)
            cmask[0, phase::4] = True
            pred_cell = model.forward_panel_cells(c_emb_in, coords_t, adj, cmask, budget=1.0)
            cerr = 1.0 - (pred_cell[0] * cell_embs).sum(dim=-1)
            cell_err[phase::4] = cerr[phase::4]
        fused = sub_err + 0.35 * cell_err.view(n_c, 1, 1)
    else:
        cell_err = sub_err.mean(dim=(1, 2))
        fused = sub_err

    return {
        "subcell_score": sub_err.cpu().numpy(),
        "cell_string_score": cell_err.cpu().numpy(),
        "fused_score": fused.cpu().numpy(),
        "gate_map": gate_map.squeeze(1).cpu().numpy(),
    }
