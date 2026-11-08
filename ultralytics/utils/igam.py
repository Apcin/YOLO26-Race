# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Training-only information-guided angular auxiliary classification for dense detection.

BCE logits, quality targets, assignment and inference remain unchanged. The auxiliary
normalizes the existing classifier weights, omits their biases, and uses one matched GT
representative per batch. Statistics are separate for each branch and feature level.
Equation (6)'s printed sum normalization is used literally, rather than a mean.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import autocast


class ClassMoments:
    """Mergeable FP32 centered moments, independent of the model and its autograd graph."""

    def __init__(self, nc: int, dim: int, device):
        """Allocate counts, means and centered sums of squares for one feature space."""
        self.count = torch.zeros(nc, dtype=torch.long, device=device)
        self.mean = torch.zeros(nc, dim, dtype=torch.float32, device=device)
        self.m2 = torch.zeros(nc, dim, dim, dtype=torch.float32, device=device)

    @torch.no_grad()
    def add(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        """Accumulate centered moments without cancellation from raw second moments."""
        features = features.detach().float()
        finite = features.isfinite().all(1)
        features, labels = features[finite], labels[finite]
        for cls in labels.unique().tolist():
            x = features[labels == cls]
            n = len(x)
            mean = x.mean(0)
            centered = x - mean
            total = self.count[cls] + n
            delta = mean - self.mean[cls]
            self.m2[cls].add_(centered.T @ centered + delta.outer(delta) * (self.count[cls] * n / total))
            self.mean[cls].add_(delta * (n / total))
            self.count[cls] = total

    @torch.no_grad()
    def merge(self, other: ClassMoments) -> None:
        """Include the between-mean correction when merging independent blocks (Appendix A)."""
        total = self.count + other.count
        denominator = total.clamp_min(1)
        delta = other.mean - self.mean
        correction = self.count * other.count / denominator
        self.m2.add_(other.m2 + delta.unsqueeze(2) * delta.unsqueeze(1) * correction[:, None, None])
        self.mean.add_(delta * (other.count / denominator)[:, None])
        self.count.copy_(total)

    @torch.no_grad()
    def synchronize(self) -> None:
        """Merge this epoch's rank-local statistics, without re-reducing global carried history."""
        if not (dist.is_available() and dist.is_initialized()):
            return
        total = self.count.clone()
        weighted_mean = self.mean * self.count[:, None]
        dist.all_reduce(total)
        dist.all_reduce(weighted_mean)
        global_mean = weighted_mean / total.clamp_min(1)[:, None]
        delta = self.mean - global_mean
        self.m2.add_(delta.unsqueeze(2) * delta.unsqueeze(1) * self.count[:, None, None])
        dist.all_reduce(self.m2)
        self.count.copy_(total)
        self.mean.copy_(global_mean)

    def clear(self, mask=None) -> None:
        """Clear all classes, or just classes whose information was successfully refreshed."""
        if mask is None:
            self.count.zero_()
            self.mean.zero_()
            self.m2.zero_()
        else:
            self.count[mask] = 0
            self.mean[mask] = 0
            self.m2[mask] = 0

    def state_dict(self) -> dict:
        """Return full-precision detached CPU copies for training checkpoints."""
        return {key: getattr(self, key).detach().cpu().clone() for key in ("count", "mean", "m2")}

    def load_state_dict(self, state: dict) -> None:
        """Restore tensors while preserving the destination device and dtype."""
        for key in ("count", "mean", "m2"):
            value = getattr(self, key)
            if value.shape != state[key].shape:
                raise ValueError(f"IGAM {key} shape mismatch: {value.shape} versus {state[key].shape}")
            value.copy_(state[key].to(value))


class IGAMAuxiliary:
    """Information-guided angular CE in addition to the original detector BCE."""

    def __init__(self, heads, nc: int, hyp, branch: str = "one2many"):
        """Reuse classifier parameters and allocate separate moments for each feature level."""
        self.heads, self.nc, self.hyp, self.branch = heads, nc, hyp, branch
        self.dims = tuple(head[-1].in_channels for head in heads)
        device = heads[0][-1].weight.device
        self.local = [ClassMoments(nc, dim, device) for dim in self.dims]
        self.pending = [ClassMoments(nc, dim, device) for dim in self.dims]
        self.information = torch.zeros(len(heads), nc, device=device, dtype=torch.float32)
        self.ready = torch.zeros(len(heads), nc, device=device, dtype=torch.bool)
        self.margins = torch.zeros(len(heads), nc, nc, device=device, dtype=torch.float32)
        self.epoch = 0  # Completed epochs, not optimizer steps.

    @property
    def gain(self) -> float:
        """Collect statistics during warmup, then ramp the independent auxiliary gain."""
        elapsed = self.epoch - self.hyp.igam_warmup_epochs
        if elapsed < 0:
            return 0.0
        ramp = self.hyp.igam_ramp_epochs
        return self.hyp.igam_gain * (min((elapsed + 1) / ramp, 1.0) if ramp else 1.0)

    @staticmethod
    @torch.no_grad()
    def representatives(fg_mask, gt_idx, target_scores):
        """Select the highest-quality anchor per (image, GT), across all detection levels."""
        batch_idx, anchor_idx = fg_mask.nonzero(as_tuple=True)
        quality = target_scores[batch_idx, anchor_idx].amax(-1)
        if not len(batch_idx):
            return batch_idx, anchor_idx, quality
        pairs = torch.stack((batch_idx, gt_idx[batch_idx, anchor_idx]), 1)
        _, inverse = pairs.unique(dim=0, return_inverse=True)
        groups = int(inverse.max()) + 1
        best_quality = quality.new_full((groups,), -1)
        best_quality.scatter_reduce_(0, inverse, quality, reduce="amax", include_self=True)
        positions = torch.arange(len(inverse), device=inverse.device)
        candidates = torch.where(quality == best_quality[inverse], positions, len(inverse))
        selected = inverse.new_full((groups,), len(inverse))
        selected.scatter_reduce_(0, inverse, candidates, reduce="amin", include_self=True)
        return batch_idx[selected], anchor_idx[selected], quality[selected]

    def __call__(self, features, fg_mask, gt_idx, target_scores, gt_labels):
        """Collect clean-path raw features and return quality-weighted, gained angular loss."""
        if len(features) != len(self.heads):
            raise ValueError("IGAM classification feature levels do not match the detector")
        with autocast(enabled=False, device=features[0].device.type):
            batch_idx, anchor_idx, quality = self.representatives(fg_mask, gt_idx, target_scores)
            labels = gt_labels[batch_idx, gt_idx[batch_idx, anchor_idx], 0].long()
            loss = features[0].new_zeros((), dtype=torch.float32)
            offset = 0
            for level, feature in enumerate(features):
                size = feature.shape[-2] * feature.shape[-1]
                selected = (anchor_idx >= offset) & (anchor_idx < offset + size)
                indices = anchor_idx[selected] - offset
                x = feature.flatten(2).transpose(1, 2)[batch_idx[selected], indices].float()
                cls = labels[selected]
                self.local[level].add(x, cls)
                offset += size
                if not self.gain or not len(x):
                    continue
                weight = self.heads[level][-1].weight[:, :, 0, 0].float()
                cosine = F.linear(F.normalize(x, dim=1), F.normalize(weight, dim=1)).clamp(-1 + 1e-6, 1 - 1e-6)
                margin = self.margins[level, cls]
                # cos(theta+m), saturated at pi for monotonicity; the target's m_ii is zero.
                adjusted = cosine * margin.cos() - (1 - cosine.square()).clamp_min(1e-12).sqrt() * margin.sin()
                adjusted = torch.where(cosine < -margin.cos(), -torch.ones_like(adjusted), adjusted)
                ce = F.cross_entropy(self.hyp.igam_scale * adjusted, cls, reduction="none")
                loss = loss + (ce * quality[selected].detach().float()).sum()
            return loss * self.gain / quality.detach().float().sum().clamp_min(1.0)

    @torch.no_grad()
    def refresh_margins(self) -> None:
        """Follow Eq. (6)'s printed sum normalization, leaving unknown class pairs neutral."""
        self.margins.zero_()
        for level in range(len(self.heads)):
            valid = self.ready[level]
            count = int(valid.sum())
            if count < 2:
                continue
            info = self.information[level, valid]
            normalized = (info / (info.sum().clamp_min(1e-12) * math.sqrt(count))).softmax(0) * count + 1
            log_info = self.information.new_zeros(self.nc)
            log_info[valid] = normalized.log()
            margin = (log_info[:, None] - log_info[None, :]).clamp_min(0) / math.pi
            margin *= valid[:, None] & valid[None, :]
            self.margins[level].copy_((margin * self.hyp.igam_margin).clamp_max(math.pi / 2))

    @torch.no_grad()
    def update(self) -> None:
        """Merge an epoch, refresh reliable classes, and continue accumulating sparse classes."""
        for level, (local, pending, dim) in enumerate(zip(self.local, self.pending, self.dims)):
            local.synchronize()
            pending.merge(local)
            local.clear()
            eligible = pending.count >= max(self.hyp.igam_min_samples, dim + 1)
            indices = eligible.nonzero().flatten()
            if not len(indices):
                continue
            covariance = pending.m2[indices] / pending.count[indices, None, None]
            covariance = (covariance + covariance.transpose(-1, -2)) * 0.5
            finite = covariance.isfinite().all(-1).all(-1)
            indices, covariance = indices[finite], covariance[finite]
            if not len(indices):
                continue
            eigenvalues = torch.linalg.eigvalsh(covariance)
            floor = (1 - (dim / pending.count[indices].float()).sqrt()).square()
            info = eigenvalues.clamp_min(floor[:, None]).log1p().sum(-1) / (2 * math.log(2))
            valid_info = info.isfinite()
            indices, info = indices[valid_info], info[valid_info]
            old = self.information[level, indices]
            self.information[level, indices] = torch.where(
                self.ready[level, indices], self.hyp.igam_ema * old + (1 - self.hyp.igam_ema) * info, info
            )
            self.ready[level, indices] = True
            reset = eligible.new_zeros(self.nc)
            reset[indices] = True
            pending.clear(reset)
        self.epoch += 1
        self.refresh_margins()
        LOGGER.info(
            f"IGAM {self.branch}: completed={self.epoch}, next_gain={self.gain:.4g}, "
            f"ready_classes_by_level={self.ready.sum(1).tolist()}, max_margin={self.margins.max().item():.4g}"
        )

    def state_dict(self) -> dict:
        """Save full-precision statistics separately from the half-precision inference snapshot."""
        return {
            "version": 1,
            "epoch": self.epoch,
            "dims": self.dims,
            "information": self.information.detach().cpu().clone(),
            "ready": self.ready.cpu().clone(),
            "local": [moments.state_dict() for moments in self.local],
            "pending": [moments.state_dict() for moments in self.pending],
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore statistics and recompute margins using the resumed auxiliary settings."""
        if state.get("version") != 1 or tuple(state["dims"]) != self.dims:
            raise ValueError("Incompatible IGAM checkpoint statistics")
        if state["information"].shape != self.information.shape:
            raise ValueError("IGAM checkpoint class count does not match this dataset")
        self.epoch = int(state["epoch"])
        self.information.copy_(state["information"].to(self.information))
        self.ready.copy_(state["ready"].to(self.ready))
        for key in ("local", "pending"):
            saved = state[key]
            if len(saved) != len(self.heads):
                raise ValueError("IGAM checkpoint feature-level count does not match the detector")
            for moments, values in zip(getattr(self, key), saved):
                moments.load_state_dict(values)
        self.refresh_margins()
