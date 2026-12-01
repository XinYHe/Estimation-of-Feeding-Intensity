from typing import Sequence
import torch

def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    denom = mask.sum() + eps
    return (((pred - target) ** 2) * mask).sum() / denom

def temporal_field_slice(x: torch.Tensor, channel_names: Sequence[str], field_channels: Sequence[str]) -> torch.Tensor:

    indexes = [
        channel_names.index(name)
        for name in field_channels
        if name in channel_names
    ]
    if not indexes:
        indexes = [0]
    return x[..., indexes]

def temporal_reliability_gate(x: torch.Tensor, channel_names: Sequence[str]) -> torch.Tensor:
    if "reliable_occupancy" not in channel_names or "uncertain_occupancy" not in channel_names:
        return torch.ones(x.shape[:2], dtype=x.dtype, device=x.device)
    reliable_idx = channel_names.index("reliable_occupancy")
    uncertain_idx = channel_names.index("uncertain_occupancy")
    reliable = x[..., reliable_idx].mean(dim=(2, 3))
    uncertain = x[..., uncertain_idx].mean(dim=(2, 3))
    return reliable / (reliable + uncertain + 1e-6)

def temporal_stability_loss(
    pred: torch.Tensor,
    length_mask: torch.Tensor,
    x: torch.Tensor,
    *,
    channel_names: Sequence[str],
    field_channels: Sequence[str],
    sharpness: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    if pred.shape[1] <= 1:
        return pred.sum() * 0.0

    pair_mask = length_mask[:, 1:] * length_mask[:, :-1]
    if pair_mask.sum().item() <= 0:
        return pred.sum() * 0.0

    field = temporal_field_slice(x, channel_names, field_channels)
    field_delta = (field[:, 1:] - field[:, :-1]).abs().mean(dim=(2, 3, 4))
    field_scale = 0.5 * (field[:, 1:].abs().mean(dim=(2, 3, 4)) + field[:, :-1].abs().mean(dim=(2, 3, 4)))
    relative_change = field_delta / field_scale.clamp_min(1e-6)
    stability_gate = torch.exp(-sharpness * relative_change).detach()

    reliability = temporal_reliability_gate(x, channel_names)
    reliability_gate = (0.5 * (reliability[:, 1:] + reliability[:, :-1])).detach()
    weight = pair_mask * stability_gate * reliability_gate
    denom = weight.sum() + eps
    return (((pred[:, 1:] - pred[:, :-1]) ** 2) * weight).sum() / denom


def feeding_intensity_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    annotation_mask: torch.Tensor,
    length_mask: torch.Tensor,
    x: torch.Tensor,
    *,
    channel_names: Sequence[str],
    field_channels: Sequence[str],
    sharpness: float,
    temporal_weight: float = 0.03,
    eps: float = 1e-6,
) -> torch.Tensor:
    supervised = masked_mse(pred, target, annotation_mask, eps=eps)
    if temporal_weight == 0:
        return supervised
    temporal = temporal_stability_loss(
        pred, length_mask, x, channel_names=channel_names,
        field_channels=field_channels, sharpness=sharpness, eps=eps,
    )
    return supervised + temporal_weight * temporal
