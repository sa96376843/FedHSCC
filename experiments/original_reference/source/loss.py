# *************************************************************************
# Copyright 2023 ByteDance and/or its affiliates
#
# Copyright 2023 FedDecorr Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# *************************************************************************

# =========================================================================
# MODIFICATIONS by Jianhang Feng on 2026-04-05
# - Added class FedHSCCLoss (Hypergraph Structural Consistency Constraint loss)
# =========================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class FedDecorrLoss(nn.Module):

    def __init__(self):
        super(FedDecorrLoss, self).__init__()
        self.eps = 1e-8

    def _off_diagonal(self, mat):
        # return a flattened view of the off-diagonal elements of a square matrix
        n, m = mat.shape
        assert n == m
        return mat.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward(self, x):
        N, C = x.shape
        if N == 1:
            return 0.0

        x = x - x.mean(dim=0, keepdim=True)
        x = x / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))

        corr_mat = torch.matmul(x.t(), x)

        loss = (self._off_diagonal(corr_mat).pow(2)).mean()
        loss = loss / N

        return loss


class FedHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75):
        super(FedHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.beta = beta
        self.gamma = gamma
        self.tau = tau

    def forward(self, x, beta=None, gamma=None, tau=None,
                mask_source_abs=None, return_corr_abs=False):
        N, C = x.shape
        if N <= 1 or C <= 1:
            loss = torch.tensor(0.0, device=x.device)
            if return_corr_abs:
                return loss, None
            return loss

        # Standardize and compute correlation matrix
        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))
        corr_mat = torch.mm(x_norm.T, x_norm) / (N - 1)

        # Get off-diagonal elements
        mask_offdiag = ~torch.eye(C, dtype=torch.bool, device=x.device)
        corr_offdiag = corr_mat[mask_offdiag]
        corr_abs = torch.abs(corr_mat.detach())
        corr_abs.fill_diagonal_(0.0)

        # Compute percentile threshold of absolute off-diagonal values as tau.
        # With default tau=0.75, strong correlations are the top 25%.
        if tau is None:
            tau_value = self.tau
        elif torch.is_tensor(tau):
            tau_value = float(tau.detach().clamp(0.0, 1.0).item())
        else:
            tau_value = tau
        if mask_source_abs is None:
            mask_source_offdiag = torch.abs(corr_offdiag.detach())
        else:
            mask_source_offdiag = mask_source_abs.to(device=x.device, dtype=x.dtype)[mask_offdiag]
        tau = torch.quantile(mask_source_offdiag, tau_value)

        # Hierarchical penalty used by the FedHSCC experiments:
        # strong correlations use gamma * a_ij^2, weak correlations use
        # beta * |a_ij|. The external objective is CE + HSCC.
        if beta is None:
            beta = self.beta
        if gamma is None:
            gamma = self.gamma

        mask_strong = mask_source_offdiag > tau
        loss_strong = gamma * torch.sum(corr_offdiag[mask_strong] ** 2)
        loss_weak = beta * torch.sum(torch.abs(corr_offdiag[~mask_strong]))

        # Original FedHSCC: author-confirmed 2026-09-09, no extra 1/2.
        # The unmodified RC-experiment snapshot is stored in ../provenance/.
        loss = (loss_strong + loss_weak) / (C * (C - 1))
        if return_corr_abs:
            return loss, corr_abs
        return loss


class FedThermoHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75,
                 entropy_weight=0.05, temp_base=1.0,
                 temp_scale=5.0, temp_max=5.0):
        super(FedThermoHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.entropy_weight = entropy_weight
        self.temp_base = temp_base
        self.temp_scale = temp_scale
        self.temp_max = temp_max

    def forward(self, x, prev_corr_abs=None, beta=None, gamma=None, tau=None,
                entropy_weight=None, temp_base=None, temp_scale=None,
                temp_max=None, return_stats=False):
        N, C = x.shape
        if N <= 1 or C <= 1:
            loss = torch.tensor(0.0, device=x.device)
            if return_stats:
                stats = {
                    'corr_energy': 0.0,
                    'entropy_gap': 0.0,
                    'spectral_entropy': 0.0,
                    'temperature': 0.0,
                    'cov_drift': 0.0,
                    'tau': 0.0,
                    'effective_rank': 0.0,
                }
                return loss, None, stats
            return loss

        if beta is None:
            beta = self.beta
        if gamma is None:
            gamma = self.gamma
        if entropy_weight is None:
            entropy_weight = self.entropy_weight
        if temp_base is None:
            temp_base = self.temp_base
        if temp_scale is None:
            temp_scale = self.temp_scale
        if temp_max is None:
            temp_max = self.temp_max

        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))
        corr_mat = torch.mm(x_norm.T, x_norm) / (N - 1)

        mask_offdiag = ~torch.eye(C, dtype=torch.bool, device=x.device)
        corr_offdiag = corr_mat[mask_offdiag]
        corr_abs = torch.abs(corr_mat.detach())
        corr_abs.fill_diagonal_(0.0)

        if tau is None:
            tau_value = self.tau
        elif torch.is_tensor(tau):
            tau_value = float(tau.detach().clamp(0.0, 1.0).item())
        else:
            tau_value = tau

        tau_tensor = torch.quantile(torch.abs(corr_offdiag.detach()), tau_value)
        mask_strong = torch.abs(corr_offdiag.detach()) > tau_tensor
        loss_strong = gamma * torch.sum(corr_offdiag[mask_strong] ** 2)
        loss_weak = beta * torch.sum(torch.abs(corr_offdiag[~mask_strong]))
        corr_energy = (loss_strong + loss_weak) / (C * (C - 1)) / 2

        trace = torch.diagonal(corr_mat).sum().clamp_min(self.eps)
        frob_sq = torch.sum(corr_mat ** 2).clamp_min(self.eps)
        # Renyi-2 spectral entropy: log((sum lambda)^2 / sum lambda^2).
        # It avoids an eigendecomposition and is stable on CPU-only builds.
        spectral_entropy = torch.log((trace ** 2) / frob_sq + self.eps)
        max_entropy = torch.log(torch.tensor(float(C), device=x.device, dtype=x.dtype))
        entropy_gap = torch.clamp(max_entropy - spectral_entropy, min=0.0)

        if prev_corr_abs is None or prev_corr_abs.shape != corr_abs.shape:
            cov_drift = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        else:
            prev_corr_abs = prev_corr_abs.to(device=x.device, dtype=x.dtype)
            cov_drift = torch.sqrt(torch.mean((corr_abs - prev_corr_abs) ** 2))

        temperature = temp_base + temp_scale * cov_drift
        temperature = torch.clamp(temperature, min=0.0, max=temp_max)

        # This is F = U - T*S up to the constant T*log(C). Minimizing this
        # keeps the physical meaning while making the regularizer non-negative.
        thermo_penalty = entropy_weight * temperature * entropy_gap
        loss = corr_energy + thermo_penalty

        if return_stats:
            stats = {
                'corr_energy': float(corr_energy.detach().item()),
                'entropy_gap': float(entropy_gap.detach().item()),
                'spectral_entropy': float(spectral_entropy.detach().item()),
                'temperature': float(temperature.detach().item()),
                'cov_drift': float(cov_drift.detach().item()),
                'tau': float(tau_tensor.detach().item()),
                'effective_rank': float(torch.exp(spectral_entropy.detach()).item()),
            }
            return loss, corr_abs, stats
        return loss


class FedPhysHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75,
                 temp_scale=5.0, temp_max=2.0,
                 gamma_order_scale=2.0, beta_temp_scale=2.0,
                 tau_order_scale=0.15, tau_temp_scale=0.10,
                 tau_min=0.50, tau_max=0.90):
        super(FedPhysHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.temp_scale = temp_scale
        self.temp_max = temp_max
        self.gamma_order_scale = gamma_order_scale
        self.beta_temp_scale = beta_temp_scale
        self.tau_order_scale = tau_order_scale
        self.tau_temp_scale = tau_temp_scale
        self.tau_min = tau_min
        self.tau_max = tau_max

    def forward(self, x, prev_corr_abs=None, return_stats=False):
        N, C = x.shape
        if N <= 1 or C <= 1:
            loss = torch.tensor(0.0, device=x.device)
            if return_stats:
                stats = {
                    'beta': self.beta,
                    'gamma': self.gamma,
                    'tau': self.tau,
                    'temperature': 0.0,
                    'collapse_order': 0.0,
                    'spectral_entropy': 0.0,
                    'entropy_gap': 0.0,
                    'effective_rank': 0.0,
                    'cov_drift': 0.0,
                    'strong_ratio': 0.0,
                    'corr_energy': 0.0,
                }
                return loss, None, stats
            return loss

        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))
        corr_mat = torch.mm(x_norm.T, x_norm) / (N - 1)

        mask_offdiag = ~torch.eye(C, dtype=torch.bool, device=x.device)
        corr_offdiag = corr_mat[mask_offdiag]
        corr_abs = torch.abs(corr_mat.detach())
        corr_abs.fill_diagonal_(0.0)

        trace = torch.diagonal(corr_mat).sum().clamp_min(self.eps)
        frob_sq = torch.sum(corr_mat ** 2).clamp_min(self.eps)
        spectral_entropy = torch.log((trace ** 2) / frob_sq + self.eps)
        max_entropy = torch.log(torch.tensor(float(C), device=x.device, dtype=x.dtype))
        entropy_gap = torch.clamp(max_entropy - spectral_entropy, min=0.0)
        collapse_order = torch.clamp(entropy_gap / (max_entropy + self.eps), min=0.0, max=1.0)

        if prev_corr_abs is None or prev_corr_abs.shape != corr_abs.shape:
            cov_drift = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        else:
            prev_corr_abs = prev_corr_abs.to(device=x.device, dtype=x.dtype)
            cov_drift = torch.sqrt(torch.mean((corr_abs - prev_corr_abs) ** 2))

        temperature = torch.clamp(self.temp_scale * cov_drift, min=0.0, max=self.temp_max)
        gamma_t = self.gamma * (1.0 + self.gamma_order_scale * collapse_order)
        beta_t = self.beta / (1.0 + self.beta_temp_scale * temperature)
        tau_t = self.tau - self.tau_order_scale * collapse_order + self.tau_temp_scale * temperature
        tau_t = torch.clamp(tau_t, min=self.tau_min, max=self.tau_max)

        tau_value = float(tau_t.detach().item())
        tau_tensor = torch.quantile(torch.abs(corr_offdiag.detach()), tau_value)
        mask_strong = torch.abs(corr_offdiag.detach()) > tau_tensor
        loss_strong = gamma_t * torch.sum(corr_offdiag[mask_strong] ** 2)
        loss_weak = beta_t * torch.sum(torch.abs(corr_offdiag[~mask_strong]))
        loss = (loss_strong + loss_weak) / (C * (C - 1)) / 2

        if return_stats:
            stats = {
                'beta': float(beta_t.detach().item()),
                'gamma': float(gamma_t.detach().item()),
                'tau': tau_value,
                'temperature': float(temperature.detach().item()),
                'collapse_order': float(collapse_order.detach().item()),
                'spectral_entropy': float(spectral_entropy.detach().item()),
                'entropy_gap': float(entropy_gap.detach().item()),
                'effective_rank': float(torch.exp(spectral_entropy.detach()).item()),
                'cov_drift': float(cov_drift.detach().item()),
                'strong_ratio': float(mask_strong.float().mean().detach().item()),
                'corr_energy': float(loss.detach().item()),
            }
            return loss, corr_abs, stats
        return loss


class BoundaryAttentionHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75,
                 attn_temp=0.25, margin_threshold=0.5,
                 beta_scale=0.3, gamma_scale=1.0,
                 tau_shift=0.12, tau_min=0.50, tau_max=0.90):
        super(BoundaryAttentionHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.attn_temp = attn_temp
        self.margin_threshold = margin_threshold
        self.beta_scale = beta_scale
        self.gamma_scale = gamma_scale
        self.tau_shift = tau_shift
        self.tau_min = tau_min
        self.tau_max = tau_max

    def _boundary_attention(self, features, logits, target, classifier_weight=None):
        target = target.view(-1).long()
        logits_detached = logits.detach()
        true_logits = logits_detached.gather(1, target.view(-1, 1)).squeeze(1)
        competitor_logits = logits_detached.clone()
        competitor_logits.scatter_(1, target.view(-1, 1), float('-inf'))
        comp_logits, comp_class = competitor_logits.max(dim=1)
        margin = true_logits - comp_logits

        if classifier_weight is not None:
            weight = classifier_weight.detach().to(device=features.device, dtype=features.dtype)
            if weight.ndim == 2 and weight.shape[0] > int(target.max().item()):
                normal = weight[target] - weight[comp_class]
                normal_norm = torch.norm(normal, dim=1).clamp_min(self.eps)
                boundary_distance = margin / normal_norm
            else:
                boundary_distance = margin
        else:
            boundary_distance = margin

        temp = max(self.attn_temp, self.eps)
        scores = -boundary_distance / temp
        attention = torch.softmax(scores, dim=0)
        return attention.detach(), margin.detach(), boundary_distance.detach(), comp_class.detach()

    def forward(self, features, logits, target, classifier_weight=None, return_stats=False):
        N, C = features.shape
        if N <= 1 or C <= 1:
            loss = torch.tensor(0.0, device=features.device)
            if return_stats:
                stats = {
                    'beta': self.beta,
                    'gamma': self.gamma,
                    'tau': self.tau,
                    'attn_entropy': 0.0,
                    'boundary_focus': 0.0,
                    'mean_margin': 0.0,
                    'mean_distance': 0.0,
                    'confusion_ratio': 0.0,
                    'effective_rank': 0.0,
                    'strong_ratio': 0.0,
                }
                return loss, stats
            return loss

        attention, margin, distance, _ = self._boundary_attention(
            features, logits, target, classifier_weight=classifier_weight)
        weight = attention.view(-1, 1)

        mean = torch.sum(weight * features, dim=0, keepdim=True)
        centered = features - mean
        var = torch.sum(weight * centered ** 2, dim=0, keepdim=True)
        x_norm = centered / torch.sqrt(var + self.eps)
        corr_mat = torch.mm(x_norm.t(), x_norm * weight)

        mask_offdiag = ~torch.eye(C, dtype=torch.bool, device=features.device)
        corr_offdiag = corr_mat[mask_offdiag]

        trace = torch.diagonal(corr_mat).sum().clamp_min(self.eps)
        frob_sq = torch.sum(corr_mat ** 2).clamp_min(self.eps)
        spectral_entropy = torch.log((trace ** 2) / frob_sq + self.eps)
        max_feature_entropy = torch.log(torch.tensor(float(C), device=features.device, dtype=features.dtype))
        entropy_gap = torch.clamp(max_feature_entropy - spectral_entropy, min=0.0)
        collapse_order = torch.clamp(entropy_gap / (max_feature_entropy + self.eps), min=0.0, max=1.0)

        attn_entropy = -torch.sum(attention * torch.log(attention + self.eps))
        max_attn_entropy = torch.log(torch.tensor(float(N), device=features.device, dtype=features.dtype))
        boundary_focus = torch.clamp(1.0 - attn_entropy / (max_attn_entropy + self.eps), min=0.0, max=1.0)
        confusion_ratio = (margin < self.margin_threshold).float().mean()
        boundary_pressure = torch.clamp(
            0.5 * boundary_focus + 0.5 * confusion_ratio,
            min=0.0,
            max=1.0
        )

        beta_t = self.beta * (1.0 + self.beta_scale * boundary_pressure)
        gamma_t = self.gamma * (1.0 + self.gamma_scale * (0.5 * boundary_pressure + 0.5 * collapse_order))
        tau_t = self.tau - self.tau_shift * boundary_pressure
        tau_t = torch.clamp(tau_t, min=self.tau_min, max=self.tau_max)

        tau_value = float(tau_t.detach().item())
        tau_tensor = torch.quantile(torch.abs(corr_offdiag.detach()), tau_value)
        mask_strong = torch.abs(corr_offdiag.detach()) > tau_tensor
        loss_strong = gamma_t * torch.sum(corr_offdiag[mask_strong] ** 2)
        loss_weak = beta_t * torch.sum(torch.abs(corr_offdiag[~mask_strong]))
        loss = (loss_strong + loss_weak) / (C * (C - 1)) / 2

        if return_stats:
            stats = {
                'beta': float(beta_t.detach().item()),
                'gamma': float(gamma_t.detach().item()),
                'tau': tau_value,
                'attn_entropy': float(attn_entropy.detach().item()),
                'boundary_focus': float(boundary_focus.detach().item()),
                'boundary_pressure': float(boundary_pressure.detach().item()),
                'mean_margin': float(margin.mean().detach().item()),
                'mean_distance': float(distance.mean().detach().item()),
                'confusion_ratio': float(confusion_ratio.detach().item()),
                'effective_rank': float(torch.exp(spectral_entropy.detach()).item()),
                'strong_ratio': float(mask_strong.float().mean().detach().item()),
                'collapse_order': float(collapse_order.detach().item()),
                'corr_energy': float(loss.detach().item()),
            }
            return loss, stats
        return loss


class MultiObjectiveBoundaryHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75,
                 attn_temp=0.5, margin_threshold=0.3,
                 beta_scale=0.15, gamma_scale=0.5,
                 tau_shift=0.06, tau_min=0.60, tau_max=0.85,
                 anchor_weight=1.0, boundary_weight=0.15,
                 rank_weight=0.01, margin_weight=0.01,
                 margin_temp=1.0):
        super(MultiObjectiveBoundaryHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.anchor_weight = anchor_weight
        self.boundary_weight = boundary_weight
        self.rank_weight = rank_weight
        self.margin_weight = margin_weight
        self.margin_temp = margin_temp
        self.anchor_hscc = FedHSCCLoss(beta=beta, gamma=gamma, tau=tau)
        self.boundary_hscc = BoundaryAttentionHSCCLoss(
            beta=beta,
            gamma=gamma,
            tau=tau,
            attn_temp=attn_temp,
            margin_threshold=margin_threshold,
            beta_scale=beta_scale,
            gamma_scale=gamma_scale,
            tau_shift=tau_shift,
            tau_min=tau_min,
            tau_max=tau_max
        )

    def _rank_loss(self, features):
        N, C = features.shape
        if N <= 1 or C <= 1:
            return torch.tensor(0.0, device=features.device, dtype=features.dtype), 0.0, 0.0

        centered = features - features.mean(dim=0, keepdim=True)
        x_norm = centered / torch.sqrt(self.eps + features.var(dim=0, keepdim=True))
        corr_mat = torch.mm(x_norm.t(), x_norm) / (N - 1)
        trace = torch.diagonal(corr_mat).sum().clamp_min(self.eps)
        frob_sq = torch.sum(corr_mat ** 2).clamp_min(self.eps)
        spectral_entropy = torch.log((trace ** 2) / frob_sq + self.eps)
        max_entropy = torch.log(torch.tensor(float(C), device=features.device, dtype=features.dtype))
        rank_gap = torch.clamp(1.0 - spectral_entropy / (max_entropy + self.eps), min=0.0, max=1.0)
        effective_rank = torch.exp(spectral_entropy.detach())
        return rank_gap, float(effective_rank.item()), float(rank_gap.detach().item())

    def _margin_loss(self, logits, target, attention):
        target = target.view(-1).long()
        true_logits = logits.gather(1, target.view(-1, 1)).squeeze(1)
        competitor_logits = logits.detach().clone()
        competitor_logits.scatter_(1, target.view(-1, 1), float('-inf'))
        comp_class = competitor_logits.argmax(dim=1)
        comp_logits = logits.gather(1, comp_class.view(-1, 1)).squeeze(1)
        margin = true_logits - comp_logits
        temp = max(self.margin_temp, self.eps)
        loss = torch.sum(attention * F.softplus(-margin / temp)) * temp
        return loss, margin

    def forward(self, features, logits, target, classifier_weight=None, return_stats=False):
        anchor_loss = self.anchor_hscc(features)
        boundary_loss, boundary_stats = self.boundary_hscc(
            features,
            logits,
            target,
            classifier_weight=classifier_weight,
            return_stats=True
        )
        attention, _, _, _ = self.boundary_hscc._boundary_attention(
            features,
            logits,
            target,
            classifier_weight=classifier_weight
        )
        rank_loss, effective_rank, rank_gap = self._rank_loss(features)
        margin_loss, margin = self._margin_loss(logits, target, attention)

        boundary_pressure = boundary_stats.get('boundary_pressure', 0.0)
        collapse_order = boundary_stats.get('collapse_order', 0.0)
        boundary_weight_t = self.boundary_weight * boundary_pressure
        rank_weight_t = self.rank_weight * collapse_order
        margin_weight_t = self.margin_weight * boundary_pressure

        loss = (
            self.anchor_weight * anchor_loss +
            boundary_weight_t * boundary_loss +
            rank_weight_t * rank_loss +
            margin_weight_t * margin_loss
        )

        if return_stats:
            stats = {
                'anchor': float(anchor_loss.detach().item()),
                'boundary': float(boundary_loss.detach().item()),
                'rank': float(rank_loss.detach().item()),
                'margin_loss': float(margin_loss.detach().item()),
                'total': float(loss.detach().item()),
                'boundary_weight': float(boundary_weight_t),
                'rank_weight': float(rank_weight_t),
                'margin_weight': float(margin_weight_t),
                'beta': boundary_stats['beta'],
                'gamma': boundary_stats['gamma'],
                'tau': boundary_stats['tau'],
                'boundary_focus': boundary_stats['boundary_focus'],
                'boundary_pressure': boundary_stats['boundary_pressure'],
                'mean_margin': float(margin.detach().mean().item()),
                'confusion_ratio': boundary_stats['confusion_ratio'],
                'effective_rank': effective_rank,
                'rank_gap': rank_gap,
                'strong_ratio': boundary_stats['strong_ratio'],
                'collapse_order': boundary_stats['collapse_order'],
            }
            return loss, stats
        return loss


class SparseConceptProjector(nn.Module):
    def __init__(self, feature_dim, concept_dim=512, topk=32):
        super(SparseConceptProjector, self).__init__()
        self.feature_dim = feature_dim
        self.concept_dim = concept_dim
        self.topk = topk
        self.encoder = nn.Linear(feature_dim, concept_dim)
        self.decoder = nn.Linear(concept_dim, feature_dim, bias=False)

    def forward(self, x):
        dense_code = F.relu(self.encoder(x))
        k = min(self.topk, dense_code.shape[1])
        if k <= 0:
            sparse_code = dense_code
        else:
            top_values, top_indices = torch.topk(dense_code, k=k, dim=1)
            sparse_code = torch.zeros_like(dense_code)
            sparse_code.scatter_(1, top_indices, top_values)
        recon = self.decoder(sparse_code)
        return sparse_code, recon


class FedSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75,
                 rec_weight=0.01, usage_weight=0.01,
                 scc_weight=1.0, l1_weight=0.0,
                 use_code_hscc=True, use_rec=True, use_usage=True):
        super(FedSCCLoss, self).__init__()
        self.eps = 1e-8
        self.rec_weight = rec_weight
        self.usage_weight = usage_weight
        self.scc_weight = scc_weight
        self.l1_weight = l1_weight
        self.use_code_hscc = use_code_hscc
        self.use_rec = use_rec
        self.use_usage = use_usage
        self.hscc = FedHSCCLoss(beta=beta, gamma=gamma, tau=tau)

    def forward(self, features, projector, return_stats=False):
        code, recon = projector(features)
        if self.use_code_hscc and self.scc_weight > 0:
            loss_scc = self.hscc(code)
        else:
            loss_scc = torch.tensor(0.0, device=features.device, dtype=features.dtype)
        loss_rec = F.mse_loss(recon, features.detach())

        atom_mass = code.mean(dim=0)
        total_mass = atom_mass.sum().clamp_min(self.eps)
        usage_prob = atom_mass / total_mass
        usage_entropy = -torch.sum(usage_prob * torch.log(usage_prob + self.eps))
        max_entropy = torch.log(torch.tensor(
            float(code.shape[1]), device=code.device, dtype=code.dtype))
        loss_usage = torch.clamp(max_entropy - usage_entropy, min=0.0)
        loss_l1 = code.mean()

        rec_weight = self.rec_weight if self.use_rec else 0.0
        usage_weight = self.usage_weight if self.use_usage else 0.0

        loss = (self.scc_weight * loss_scc +
                rec_weight * loss_rec +
                usage_weight * loss_usage +
                self.l1_weight * loss_l1)

        if return_stats:
            with torch.no_grad():
                active_ratio = (code > 0).float().mean()
                dead_atom_ratio = (atom_mass <= self.eps).float().mean()
                stats = {
                    'scc': float(loss_scc.detach().item()),
                    'rec': float(loss_rec.detach().item()),
                    'usage_gap': float(loss_usage.detach().item()),
                    'usage_entropy': float(usage_entropy.detach().item()),
                    'active_ratio': float(active_ratio.detach().item()),
                    'dead_atom_ratio': float(dead_atom_ratio.detach().item()),
                    'l1': float(loss_l1.detach().item()),
                }
            return loss, stats
        return loss


class ClassBalancedFedHSCCLoss(nn.Module):
    def __init__(self, beta=5, gamma=10, tau=0.75, min_samples=2):
        super(ClassBalancedFedHSCCLoss, self).__init__()
        self.base_loss = FedHSCCLoss(beta=beta, gamma=gamma, tau=tau)
        self.min_samples = min_samples

    def forward(self, x, target, beta=None, gamma=None, tau=None,
                return_class_count=False):
        target = target.view(-1)
        class_losses = []

        for cls in torch.unique(target):
            class_mask = target == cls
            if int(class_mask.sum().item()) < self.min_samples:
                continue
            class_losses.append(self.base_loss(
                x[class_mask],
                beta=beta,
                gamma=gamma,
                tau=tau
            ))

        if len(class_losses) == 0:
            loss = self.base_loss(x, beta=beta, gamma=gamma, tau=tau)
            class_count = 0
        else:
            loss = torch.stack(class_losses).mean()
            class_count = len(class_losses)

        if return_class_count:
            return loss, class_count
        return loss
