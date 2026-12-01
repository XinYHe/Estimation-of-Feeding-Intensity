from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import nn
except Exception:
    torch = None
    nn = None


PRP_CHANNELS = (
    "occupancy",
    "confidence",
    "standing_score",
    "lying_score",
    "feeding_score",
    "orientation_to_feeder",
    "radial_closeness",
    "area_norm",
    "kpt_visibility",
    "reliable_occupancy",
    "uncertain_occupancy",
    "anchor_uncertainty",
    "kernel_sigma_theta",
    "kernel_sigma_r",
    "approach_score",
    "local_density",
    "angular_crowding",
    "radial_crowding",
    "crowding_probability",
    "feeding_accessibility",

    "head_occupancy",
    "body_occupancy",
    "obb_coverage",
    "obb_overlap_pressure",
    "orientation_confidence",
    "tail_head_orientation",
    "tail_body_orientation",
    "body_head_orientation",
    "geometry_feeding_accessibility",
)


INSTANCE_MEAN_CHANNELS = (
    "confidence",
    "standing_score",
    "lying_score",
    "feeding_score",
    "orientation_to_feeder",
    "radial_closeness",
    "area_norm",
    "kpt_visibility",
    "anchor_uncertainty",
    "kernel_sigma_theta",
    "kernel_sigma_r",
    "approach_score",
)
INSTANCE_MEAN_CHANNEL_INDEXES = tuple(PRP_CHANNELS.index(name) for name in INSTANCE_MEAN_CHANNELS)


@dataclass(frozen=True)
class ScenePRPConfig:

    name: str
    feeder_center: tuple[float, float]
    ring_edges: tuple[float, ...] = (0.0, 190.0, 360.0, 530.0)
    num_slots: int = 12
    sigma_theta: float | None = None
    sigma_r: float = 70.0
    image_size: tuple[int, int] | None = (2304, 1296)
    anchor_mode: str = "head_or_nearest_endpoint"
    radial_geometry: str = "ellipse"
    ellipse_axis_ratio: float = 0.70
    ellipse_angle_degrees: float = 0.0
    contact_margin: float = 35.0
    kernel_weight_floor: float = 0.0
    uncertainty_kernel_scale: float = 1.25
    min_kernel_scale: float = 0.75
    max_kernel_scale: float = 2.50
    confidence_reliability_weight: float = 0.70
    kpt_reliability_weight: float = 0.30
    crowding_neighbor_weight: float = 0.50
    crowding_radial_weight: float = 0.65
    crowding_diagonal_weight: float = 0.25
    projection_mode: str = "head_obb_orientation"
    head_projection_weight: float = 0.60
    obb_projection_weight: float = 0.40
    obb_sample_edge_points: bool = True
    orientation_confidence_floor: float = 0.25

    def __post_init__(self) -> None:
        if len(self.ring_edges) < 2:
            raise ValueError("ring_edges must contain at least two values.")
        if self.num_slots <= 0:
            raise ValueError("num_slots must be positive.")
        if any(b <= a for a, b in zip(self.ring_edges, self.ring_edges[1:])):
            raise ValueError("ring_edges must be strictly increasing.")
        if self.sigma_r <= 0:
            raise ValueError("sigma_r must be positive.")
        if self.radial_geometry not in {"circle", "ellipse"}:
            raise ValueError("radial_geometry must be 'circle' or 'ellipse'.")
        if self.ellipse_axis_ratio <= 0:
            raise ValueError("ellipse_axis_ratio must be positive.")
        if self.contact_margin < 0:
            raise ValueError("contact_margin must be non-negative.")
        if self.kernel_weight_floor < 0:
            raise ValueError("kernel_weight_floor must be non-negative.")
        if self.min_kernel_scale <= 0 or self.max_kernel_scale < self.min_kernel_scale:
            raise ValueError("kernel scale bounds are invalid.")
        if self.projection_mode not in {"head_only", "head_orientation", "head_obb", "head_obb_orientation"}:
            raise ValueError("projection_mode must be 'head_only', 'head_orientation', 'head_obb' or 'head_obb_orientation'.")
        if self.head_projection_weight < 0 or self.obb_projection_weight < 0:
            raise ValueError("projection weights must be non-negative.")
        if self.head_projection_weight + self.obb_projection_weight <= 0:
            raise ValueError("at least one projection weight must be positive.")
        if not 0 <= self.orientation_confidence_floor <= 1:
            raise ValueError("orientation_confidence_floor must be in [0, 1].")

    @property
    def num_rings(self) -> int:
        return len(self.ring_edges) - 1

    @property
    def theta_sigma(self) -> float:
        if self.sigma_theta is not None:
            return float(self.sigma_theta)
        return (2.0 * math.pi / self.num_slots) * 0.85


def load_scene_config(path: str | Path, metadata: Mapping[str, Any] | None = None) -> ScenePRPConfig:

    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)

    metadata = metadata or {}
    text = "\n".join(str(metadata.get(k, "")) for k in ("video_id", "rel_path", "abs_path", "image_path"))
    base = dict(data.get("default", {}))
    chosen: dict[str, Any] = {}

    for scene in data.get("scenes", []):
        matches = [str(x) for x in scene.get("match", []) if str(x)]
        if matches and any(m in text for m in matches):
            chosen = dict(scene)
            break

    merged = {**base, **chosen}
    merged.pop("match", None)
    if "name" not in merged:
        merged["name"] = "default"
    return _scene_config_from_dict(merged)


def _scene_config_from_dict(data: Mapping[str, Any]) -> ScenePRPConfig:
    feeder_center = tuple(float(x) for x in data["feeder_center"])
    ring_edges = tuple(float(x) for x in data.get("ring_edges", (0, 190, 360, 530)))
    image_size = data.get("image_size", (2304, 1296))
    if image_size is not None:
        image_size = tuple(int(x) for x in image_size)
    return ScenePRPConfig(
        name=str(data.get("name", "default")),
        feeder_center=(feeder_center[0], feeder_center[1]),
        ring_edges=ring_edges,
        num_slots=int(data.get("num_slots", 12)),
        sigma_theta=_optional_float(data.get("sigma_theta")),
        sigma_r=float(data.get("sigma_r", 70.0)),
        image_size=image_size,
        anchor_mode=str(data.get("anchor_mode", "head_or_nearest_endpoint")),
        radial_geometry=str(data.get("radial_geometry", "ellipse")),
        ellipse_axis_ratio=float(data.get("ellipse_axis_ratio", 0.70)),
        ellipse_angle_degrees=float(data.get("ellipse_angle_degrees", 0.0)),
        contact_margin=float(data.get("contact_margin", 35.0)),
        kernel_weight_floor=float(data.get("kernel_weight_floor", 0.0)),
        uncertainty_kernel_scale=float(data.get("uncertainty_kernel_scale", 1.25)),
        min_kernel_scale=float(data.get("min_kernel_scale", 0.75)),
        max_kernel_scale=float(data.get("max_kernel_scale", 2.50)),
        confidence_reliability_weight=float(data.get("confidence_reliability_weight", 0.70)),
        kpt_reliability_weight=float(data.get("kpt_reliability_weight", 0.30)),
        crowding_neighbor_weight=float(data.get("crowding_neighbor_weight", 0.50)),
        crowding_radial_weight=float(data.get("crowding_radial_weight", 0.65)),
        crowding_diagonal_weight=float(data.get("crowding_diagonal_weight", 0.25)),
        projection_mode=str(data.get("projection_mode", "head_obb_orientation")),
        head_projection_weight=float(data.get("head_projection_weight", 0.60)),
        obb_projection_weight=float(data.get("obb_projection_weight", 0.40)),
        obb_sample_edge_points=_bool_value(data.get("obb_sample_edge_points", True)),
        orientation_confidence_floor=float(data.get("orientation_confidence_floor", 0.25)),
    )


class PRPProjector:

    channels = PRP_CHANNELS

    def __init__(self, config: ScenePRPConfig):
        self.config = config
        self.feeder_center = np.asarray(config.feeder_center, dtype=np.float32)
        self.ring_edges = np.asarray(config.ring_edges, dtype=np.float32)
        self.ring_centers = 0.5 * (self.ring_edges[:-1] + self.ring_edges[1:])
        self.slot_angles = np.linspace(0.0, 2.0 * np.pi, config.num_slots, endpoint=False).astype(np.float32)
        angle = math.radians(config.ellipse_angle_degrees)
        self._ellipse_rotation = np.asarray(
            [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
            dtype=np.float32,
        )

    def project_instances(self, instances: Sequence[Mapping[str, Any]]) -> np.ndarray:

        r_count = self.config.num_rings
        k_count = self.config.num_slots
        field = np.zeros((r_count, k_count, len(self.channels)), dtype=np.float32)
        occupancy = np.zeros((r_count, k_count), dtype=np.float32)
        mean_weight = np.zeros((r_count, k_count), dtype=np.float32)
        head_occupancy = np.zeros((r_count, k_count), dtype=np.float32)
        body_occupancy = np.zeros((r_count, k_count), dtype=np.float32)
        overlap_inputs: list[np.ndarray] = []
        overlap_reliability: list[float] = []

        for instance in instances:
            explicit_head = self._head_point(instance)
            anchor = self._anchor_point(instance)
            footprint_points = self._obb_projection_points(instance)
            if anchor is None and not footprint_points:
                continue
            if anchor is None:
                anchor = footprint_points[0]
            if not self._touches_projection_area(instance, anchor, footprint_points):
                continue

            reliability = self._instance_reliability(instance)
            uncertainty = 1.0 - reliability
            sigma_theta, sigma_r = self._adaptive_kernel_sigmas(uncertainty)
            radius, theta = self._polar(anchor)
            head_weights = self._soft_weights(radius, theta, sigma_theta, sigma_r)
            if explicit_head is not None:
                head_radius, head_theta = self._polar(explicit_head)
                explicit_head_weights = self._soft_weights(
                    head_radius, head_theta, sigma_theta, sigma_r
                )
            else:
                explicit_head_weights = np.zeros_like(head_weights)
            body_weights = self._footprint_weights(
                footprint_points or [anchor], sigma_theta, sigma_r
            )
            mode = self.config.projection_mode
            if mode in {"head_only", "head_orientation"}:
                body_weights = np.zeros_like(head_weights)
            elif mode == "head_obb_orientation" and not footprint_points:
                body_weights = np.zeros_like(head_weights)
            fused_weights = self._fuse_projection_weights(head_weights, body_weights)
            features = self._instance_features(
                instance,
                anchor,
                radius,
                uncertainty,
                sigma_theta,
                sigma_r,
            )

            occupancy += fused_weights
            head_occupancy += explicit_head_weights
            body_occupancy = np.maximum(body_occupancy, body_weights)
            field[..., 0] += fused_weights
            field[..., 9] += fused_weights * reliability
            field[..., 10] += fused_weights * uncertainty
            mean_weight += fused_weights
            for idx, value in zip(INSTANCE_MEAN_CHANNEL_INDEXES, features):
                field[..., idx] += fused_weights * value

            if mode in {"head_orientation", "head_obb_orientation"}:
                orientation_features = self._orientation_features(instance, anchor)
            else:
                orientation_features = (0.0, 0.0, 0.0, 0.0)
            for idx, value in zip(range(25, 29), orientation_features[1:]):
                field[..., idx] += fused_weights * value
            field[..., 24] += fused_weights * orientation_features[0]
            if mode not in {"head_only", "head_orientation"} and np.any(body_weights):
                overlap_inputs.append(body_weights)
                overlap_reliability.append(reliability)

        if np.any(mean_weight > 0):
            denom = np.maximum(mean_weight, 1e-6)
            for idx in range(1, 9):
                field[..., idx] = np.where(mean_weight > 0, field[..., idx] / denom, 0.0)
            for idx in range(11, 15):
                field[..., idx] = np.where(mean_weight > 0, field[..., idx] / denom, 0.0)
            for idx in range(24, 28):
                field[..., idx] = np.where(mean_weight > 0, field[..., idx] / denom, 0.0)

        body_occupancy = np.clip(body_occupancy, 0.0, 1.0)
        overlap_pressure = self._projected_overlap_pressure(overlap_inputs, overlap_reliability)
        field[..., 20] = np.clip(head_occupancy, 0.0, None)
        field[..., 21] = body_occupancy
        field[..., 22] = np.clip(body_occupancy / np.maximum(occupancy, 1e-6), 0.0, 1.0)
        field[..., 23] = overlap_pressure

        field = self._append_relation_channels(field)

        return field

    def _polar(self, point: np.ndarray) -> tuple[float, float]:
        delta = self._metric_delta(point)
        radius = float(np.linalg.norm(delta))
        theta = float(math.atan2(float(delta[1]), float(delta[0])) % (2.0 * math.pi))
        return radius, theta

    def point_from_polar(self, radius: float, theta: float) -> tuple[int, int]:
        metric_delta = np.asarray([radius * math.cos(theta), radius * math.sin(theta)], dtype=np.float32)
        image_delta = self._image_delta(metric_delta)
        point = self.feeder_center + image_delta
        return int(round(float(point[0]))), int(round(float(point[1])))

    def _metric_delta(self, point: np.ndarray) -> np.ndarray:
        delta = np.asarray(point, dtype=np.float32) - self.feeder_center
        if self.config.radial_geometry != "ellipse":
            return delta
        local = self._ellipse_rotation.T @ delta
        local[1] /= float(self.config.ellipse_axis_ratio)
        return local.astype(np.float32)

    def _metric_vector(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32)
        if self.config.radial_geometry != "ellipse":
            return vector
        local = self._ellipse_rotation.T @ vector
        local[1] /= float(self.config.ellipse_axis_ratio)
        return local.astype(np.float32)

    def _image_delta(self, metric_delta: np.ndarray) -> np.ndarray:
        metric_delta = np.asarray(metric_delta, dtype=np.float32).copy()
        if self.config.radial_geometry == "ellipse":
            metric_delta[1] *= float(self.config.ellipse_axis_ratio)
            metric_delta = self._ellipse_rotation @ metric_delta
        return metric_delta.astype(np.float32)

    def _soft_weights(self, radius: float, theta: float, sigma_theta: float, sigma_r: float) -> np.ndarray:
        dtheta = _angle_delta(theta, self.slot_angles)[None, :]
        dr = (radius - self.ring_centers)[:, None]
        logits = -0.5 * (((dtheta / sigma_theta) ** 2) + ((dr / sigma_r) ** 2))
        weights = np.exp(logits - np.max(logits)).astype(np.float32)
        weights /= weights.sum()
        if self.config.kernel_weight_floor > 0:
            retained = np.where(weights >= float(self.config.kernel_weight_floor), weights, 0.0)
            if retained.sum() > 0:
                weights = retained / retained.sum()
        return weights

    def _touches_projection_area(
        self,
        instance: Mapping[str, Any],
        anchor: np.ndarray,
        footprint_points: Sequence[np.ndarray] | None = None,
    ) -> bool:
        points = self._instance_points(instance, anchor)
        points.extend(footprint_points or ())
        if not points:
            return False
        radii = [self._polar(point)[0] for point in points]
        inner = float(self.ring_edges[0]) - float(self.config.contact_margin)
        outer = float(self.ring_edges[-1]) + float(self.config.contact_margin)
        return max(radii) >= inner and min(radii) <= outer

    def _fuse_projection_weights(
        self,
        head_weights: np.ndarray,
        body_weights: np.ndarray,
    ) -> np.ndarray:

        if self.config.projection_mode == "head_only":
            return head_weights
        h = float(self.config.head_projection_weight)
        b = float(self.config.obb_projection_weight)
        denom = max(h + b, 1e-6)
        if not np.any(body_weights):
            return head_weights
        return (h * head_weights + b * body_weights) / denom

    def _footprint_weights(
        self,
        points: Sequence[np.ndarray],
        sigma_theta: float,
        sigma_r: float,
    ) -> np.ndarray:

        result = np.zeros((self.config.num_rings, self.config.num_slots), dtype=np.float32)
        for point in points:
            radius, theta = self._polar(point)
            result = np.maximum(result, self._soft_weights(radius, theta, sigma_theta, sigma_r))
        return result

    def _obb_projection_points(self, instance: Mapping[str, Any]) -> list[np.ndarray]:
        corners = _obb_corners(instance)
        if not corners:
            return []
        points = list(corners)
        center = _xy(instance, "obb_cx", "obb_cy")
        points.append(center)
        if self.config.obb_sample_edge_points:
            for first, second in ((corners[0], corners[1]), (corners[0], corners[2]),
                                  (corners[3], corners[1]), (corners[3], corners[2])):
                points.append(0.5 * (first + second))
        return points

    def _projected_overlap_pressure(
        self,
        body_maps: Sequence[np.ndarray],
        reliabilities: Sequence[float],
    ) -> np.ndarray:
        pressure = np.zeros((self.config.num_rings, self.config.num_slots), dtype=np.float32)
        for i in range(len(body_maps)):
            for j in range(i + 1, len(body_maps)):
                left = body_maps[i]
                right = body_maps[j]
                overlap = np.minimum(left, right)
                scale = min(float(reliabilities[i]), float(reliabilities[j]))
                pressure = np.maximum(pressure, overlap * scale)
        return np.clip(pressure, 0.0, 1.0)

    def _instance_points(self, instance: Mapping[str, Any], anchor: np.ndarray) -> list[np.ndarray]:
        points = [anchor]
        for point in _visible_keypoints(instance):
            if point is not None:
                points.append(point)
        for x_key, y_key in (
            ("head_x", "head_y"),
            ("obb_cx", "obb_cy"),
            ("axis_x1", "axis_y1"),
            ("axis_x2", "axis_y2"),
            ("anchor_x", "anchor_y"),
        ):
            if _has_xy(instance, x_key, y_key):
                points.append(_xy(instance, x_key, y_key))
        points.extend(_obb_corners(instance))
        return points

    def _anchor_point(self, instance: Mapping[str, Any]) -> np.ndarray | None:
        mode = self.config.anchor_mode
        if mode.startswith("head"):
            head = _visible_keypoint(instance, 0)
            if head is not None:
                return head
            if _has_xy(instance, "head_x", "head_y"):
                return _xy(instance, "head_x", "head_y")
        if mode == "exported_anchor" and _has_xy(instance, "anchor_x", "anchor_y"):
            return _xy(instance, "anchor_x", "anchor_y")
        if mode == "obb_center" and _has_xy(instance, "obb_cx", "obb_cy"):
            return _xy(instance, "obb_cx", "obb_cy")
        if _has_xy(instance, "axis_x1", "axis_y1") and _has_xy(instance, "axis_x2", "axis_y2"):
            p1 = _xy(instance, "axis_x1", "axis_y1")
            p2 = _xy(instance, "axis_x2", "axis_y2")
            d1 = float(np.linalg.norm(p1 - self.feeder_center))
            d2 = float(np.linalg.norm(p2 - self.feeder_center))
            if mode.endswith("farthest_endpoint"):
                return p1 if d1 >= d2 else p2
            return p1 if d1 <= d2 else p2
        if _has_xy(instance, "anchor_x", "anchor_y"):
            return _xy(instance, "anchor_x", "anchor_y")
        if _has_xy(instance, "obb_cx", "obb_cy"):
            return _xy(instance, "obb_cx", "obb_cy")
        return None

    @staticmethod
    def _head_point(instance: Mapping[str, Any]) -> np.ndarray | None:
        head = _visible_keypoint(instance, 0)
        if head is not None:
            return head
        if _has_xy(instance, "head_x", "head_y"):
            return _xy(instance, "head_x", "head_y")
        return None

    def _instance_features(
        self,
        instance: Mapping[str, Any],
        anchor: np.ndarray,
        radius: float,
        uncertainty: float,
        sigma_theta: float,
        sigma_r: float,
    ) -> np.ndarray:
        conf = _float_value(instance.get("conf"), 1.0)
        class_name = str(instance.get("class_name", "")).lower()
        cls_id = int(_float_value(instance.get("cls"), -1.0))

        standing = 1.0 if "standing" in class_name or cls_id == 0 else 0.0
        lying = 1.0 if "lying" in class_name else 0.0
        feeding = 1.0 if "feed" in class_name and "no" not in class_name else 0.0
        orientation = self._orientation_to_feeder(instance, anchor)
        radial_closeness = max(0.0, 1.0 - radius / max(float(self.ring_edges[-1]), 1.0))
        area_norm = self._area_norm(instance)
        kpt_visibility = _float_value(instance.get("kp_vis_mean"), 0.0)
        approach = float(np.clip(orientation * radial_closeness * (1.0 - uncertainty), 0.0, 1.0))

        return np.asarray(
            [
                conf,
                standing,
                lying,
                feeding,
                orientation,
                radial_closeness,
                area_norm,
                kpt_visibility,
                uncertainty,
                sigma_theta,
                sigma_r,
                approach,
            ],
            dtype=np.float32,
        )

    def _instance_reliability(self, instance: Mapping[str, Any]) -> float:
        conf = float(np.clip(_float_value(instance.get("conf"), 1.0), 0.0, 1.0))
        kpt_visibility = float(np.clip(_float_value(instance.get("kp_vis_mean"), conf), 0.0, 1.0))
        c_weight = max(float(self.config.confidence_reliability_weight), 0.0)
        k_weight = max(float(self.config.kpt_reliability_weight), 0.0)
        denom = max(c_weight + k_weight, 1e-6)
        reliability = (c_weight * conf + k_weight * kpt_visibility) / denom
        return float(np.clip(reliability, 0.0, 1.0))

    def _adaptive_kernel_sigmas(self, uncertainty: float) -> tuple[float, float]:
        scale = 1.0 + float(self.config.uncertainty_kernel_scale) * float(np.clip(uncertainty, 0.0, 1.0))
        scale = float(np.clip(scale, self.config.min_kernel_scale, self.config.max_kernel_scale))
        return self.config.theta_sigma * scale, self.config.sigma_r * scale

    def _append_relation_channels(self, field: np.ndarray) -> np.ndarray:
        occupancy = field[..., 0]
        reliable_occupancy = field[..., 9]
        local_density = self._neighbor_density(occupancy)
        angular_crowding = 0.5 * (np.roll(occupancy, 1, axis=1) + np.roll(occupancy, -1, axis=1))
        radial_crowding = np.zeros_like(occupancy)
        if occupancy.shape[0] > 1:
            radial_sum = np.zeros_like(occupancy)
            radial_count = np.zeros_like(occupancy)
            radial_sum[1:] += occupancy[:-1]
            radial_count[1:] += 1.0
            radial_sum[:-1] += occupancy[1:]
            radial_count[:-1] += 1.0
            radial_crowding = radial_sum / np.maximum(radial_count, 1.0)

        crowding_pressure = (
            occupancy
            + float(self.config.crowding_neighbor_weight) * angular_crowding
            + float(self.config.crowding_radial_weight) * radial_crowding
            + float(self.config.crowding_diagonal_weight) * local_density
            + 0.60 * np.clip(field[..., 23], 0.0, 1.0)
        )
        crowding_probability = 1.0 - np.exp(-np.maximum(crowding_pressure, 0.0))
        approach_signal = np.clip(field[..., 14], 0.0, 1.0)
        standing_signal = np.clip(field[..., 2] * (1.0 - field[..., 3]), 0.0, 1.0)
        feeding_prior = np.maximum(np.clip(field[..., 4], 0.0, 1.0), standing_signal)
        crowding_gate = 1.0 - 0.25 * np.clip(crowding_probability, 0.0, 1.0)
        feeding_accessibility = (
            reliable_occupancy
            * approach_signal
            * feeding_prior
            * crowding_gate
        )
        orientation_gate = np.clip(
            np.maximum(field[..., 24], float(self.config.orientation_confidence_floor)),
            0.0,
            1.0,
        )
        geometry_feeding_accessibility = (
            reliable_occupancy
            * approach_signal
            * (0.65 * feeding_prior + 0.35 * np.clip(field[..., 21], 0.0, 1.0))
            * orientation_gate
            * crowding_gate
        )
        if self.config.projection_mode == "head_only":
            geometry_feeding_accessibility = np.zeros_like(geometry_feeding_accessibility)

        field[..., 15] = local_density
        field[..., 16] = angular_crowding
        field[..., 17] = radial_crowding
        field[..., 18] = np.clip(crowding_probability, 0.0, 1.0)
        field[..., 19] = np.clip(feeding_accessibility, 0.0, 1.0)
        field[..., 28] = np.clip(geometry_feeding_accessibility, 0.0, 1.0)
        return field

    def _neighbor_density(self, occupancy: np.ndarray) -> np.ndarray:
        density = 0.5 * (np.roll(occupancy, 1, axis=1) + np.roll(occupancy, -1, axis=1))
        count = np.full_like(occupancy, 1.0)
        if occupancy.shape[0] > 1:
            density[1:] += occupancy[:-1]
            count[1:] += 1.0
            density[:-1] += occupancy[1:]
            count[:-1] += 1.0
            density[1:] += 0.5 * np.roll(occupancy[:-1], 1, axis=1)
            density[1:] += 0.5 * np.roll(occupancy[:-1], -1, axis=1)
            count[1:] += 1.0
            density[:-1] += 0.5 * np.roll(occupancy[1:], 1, axis=1)
            density[:-1] += 0.5 * np.roll(occupancy[1:], -1, axis=1)
            count[:-1] += 1.0
        return density / np.maximum(count, 1.0)

    def _orientation_to_feeder(self, instance: Mapping[str, Any], anchor: np.ndarray) -> float:
        keypoint_orientation = _orientation_from_keypoints(instance)
        if keypoint_orientation is not None:
            start, end, reference = keypoint_orientation
            direction = self._metric_vector(end - start)
            feeder_vec = self._metric_vector(self.feeder_center - reference)
            return _cosine_score(direction, feeder_vec)

        if not _has_xy(instance, "obb_cx", "obb_cy"):
            return 0.0
        body = _xy(instance, "obb_cx", "obb_cy")
        head_vec = self._metric_vector(anchor - body)
        feeder_vec = self._metric_vector(self.feeder_center - body)
        return _cosine_score(head_vec, feeder_vec)

    def _orientation_features(
        self,
        instance: Mapping[str, Any],
        anchor: np.ndarray,
    ) -> tuple[float, float, float, float]:

        points = _visible_keypoints(instance)
        head = points[0] if len(points) > 0 else None
        body = points[1] if len(points) > 1 else None
        tail = points[2] if len(points) > 2 else None
        orientation = self._orientation_to_feeder(instance, anchor)
        if head is not None and tail is not None:
            return 1.0, orientation, 0.0, 0.0
        if tail is not None and body is not None:
            return 0.70, 0.0, orientation, 0.0
        if body is not None and head is not None:
            return 0.70, 0.0, 0.0, orientation
        if _has_xy(instance, "obb_cx", "obb_cy") and _has_xy(instance, "head_x", "head_y"):
            return 0.45, orientation, 0.0, 0.0
        return 0.0, 0.0, 0.0, 0.0

    def _area_norm(self, instance: Mapping[str, Any]) -> float:
        w = _float_value(instance.get("obb_w"), 0.0)
        h = _float_value(instance.get("obb_h"), 0.0)
        if self.config.image_size:
            image_w, image_h = self.config.image_size
            denom = max(float(image_w * image_h), 1.0)
        else:
            denom = max(float(self.ring_edges[-1] ** 2), 1.0)
        return float(np.clip((w * h) / denom, 0.0, 1.0))


if torch is not None:

    class TorchPRPLayer(nn.Module):

        def __init__(
            self,
            ring_edges: Sequence[float],
            num_slots: int = 12,
            sigma_theta: float | None = None,
            sigma_r: float = 70.0,
            learnable_sigma: bool = False,
            uncertainty_kernel_scale: float = 1.25,
            min_kernel_scale: float = 0.75,
            max_kernel_scale: float = 2.50,
        ) -> None:
            super().__init__()
            if len(ring_edges) < 2:
                raise ValueError("ring_edges must contain at least two values.")
            self.num_slots = int(num_slots)
            self.uncertainty_kernel_scale = float(uncertainty_kernel_scale)
            self.min_kernel_scale = float(min_kernel_scale)
            self.max_kernel_scale = float(max_kernel_scale)
            ring_edges_tensor = torch.as_tensor(ring_edges, dtype=torch.float32)
            ring_centers = 0.5 * (ring_edges_tensor[:-1] + ring_edges_tensor[1:])
            slot_angles = torch.linspace(0.0, 2.0 * math.pi, self.num_slots + 1, dtype=torch.float32)[:-1]
            self.register_buffer("ring_centers", ring_centers)
            self.register_buffer("slot_angles", slot_angles)
            theta = sigma_theta if sigma_theta is not None else (2.0 * math.pi / self.num_slots) * 0.85
            if learnable_sigma:
                self.log_sigma_theta = nn.Parameter(torch.log(torch.tensor(float(theta))))
                self.log_sigma_r = nn.Parameter(torch.log(torch.tensor(float(sigma_r))))
            else:
                self.register_buffer("log_sigma_theta", torch.log(torch.tensor(float(theta))))
                self.register_buffer("log_sigma_r", torch.log(torch.tensor(float(sigma_r))))

        def forward(
            self,
            points: "torch.Tensor",
            features: "torch.Tensor",
            valid: "torch.Tensor | None" = None,
            feeder_center: "torch.Tensor | Sequence[float] | None" = None,
            reliability: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            if points.ndim != 4 or points.shape[-1] != 2:
                raise ValueError("points must have shape B x T x N x 2.")
            if features.ndim != 4 or features.shape[:3] != points.shape[:3]:
                raise ValueError("features must have shape B x T x N x C and match points.")
            if reliability is not None and reliability.shape != points.shape[:3]:
                raise ValueError("reliability must have shape B x T x N.")

            if feeder_center is None:
                center = torch.zeros((1, 1, 1, 2), dtype=points.dtype, device=points.device)
            else:
                center = torch.as_tensor(feeder_center, dtype=points.dtype, device=points.device)
                if center.ndim == 1:
                    center = center.view(1, 1, 1, 2)
                elif center.ndim == 2:
                    center = center.view(center.shape[0], 1, 1, 2)
                else:
                    raise ValueError("feeder_center must have shape 2 or B x 2.")

            delta = points - center
            radius = torch.linalg.norm(delta, dim=-1)
            theta = torch.atan2(delta[..., 1], delta[..., 0]).remainder(2.0 * math.pi)

            dtheta = _torch_angle_delta(theta[..., None], self.slot_angles.to(points.device))
            dr = radius[..., None] - self.ring_centers.to(points.device)
            sigma_theta = self.log_sigma_theta.exp()
            sigma_r = self.log_sigma_r.exp()
            if reliability is not None:
                uncertainty = (1.0 - reliability.to(dtype=points.dtype, device=points.device)).clamp(0.0, 1.0)
                scale = (1.0 + self.uncertainty_kernel_scale * uncertainty).clamp(
                    self.min_kernel_scale,
                    self.max_kernel_scale,
                )
                sigma_theta = sigma_theta * scale
                sigma_r = sigma_r * scale
                angular_logits = -((dtheta[..., None, :] / sigma_theta[..., None, None]) ** 2)
                radial_logits = -((dr[..., :, None] / sigma_r[..., None, None]) ** 2)
            else:
                angular_logits = -((dtheta[..., None, :] / sigma_theta) ** 2)
                radial_logits = -((dr[..., :, None] / sigma_r) ** 2)
            logits = 0.5 * (angular_logits + radial_logits)
            weights = torch.softmax(logits.flatten(-2), dim=-1).view_as(logits)

            if valid is not None:
                weights = weights * valid.to(dtype=weights.dtype, device=weights.device)[..., None, None]

            occupancy = weights.sum(dim=2)
            feature_sum = (weights[..., None] * features[..., None, None, :]).sum(dim=2)
            feature_mean = feature_sum / occupancy[..., None].clamp_min(1e-6)
            return torch.cat([occupancy[..., None], feature_mean], dim=-1)


else:

    class TorchPRPLayer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("TorchPRPLayer requires PyTorch.")


def _angle_delta(theta: float, centers: np.ndarray) -> np.ndarray:
    return np.angle(np.exp(1j * (theta - centers))).astype(np.float32)


def _torch_angle_delta(theta: "torch.Tensor", centers: "torch.Tensor") -> "torch.Tensor":
    return torch.atan2(torch.sin(theta - centers), torch.cos(theta - centers))


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off", ""}:
            return False
    return bool(value)


def _float_value(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _has_xy(row: Mapping[str, Any], x_key: str, y_key: str) -> bool:
    return _is_finite(row.get(x_key)) and _is_finite(row.get(y_key))


def _xy(row: Mapping[str, Any], x_key: str, y_key: str) -> np.ndarray:
    return np.asarray([_float_value(row.get(x_key)), _float_value(row.get(y_key))], dtype=np.float32)


def _is_finite(value: Any) -> bool:
    if value is None or value == "":
        return False
    try:
        out = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(out)


def _visible_keypoints(row: Mapping[str, Any], threshold: float = 0.5) -> list[np.ndarray | None]:
    raw = row.get("keypoints_json")
    if not raw:
        return []
    try:
        values = json.loads(str(raw))
    except json.JSONDecodeError:
        return []

    points: list[np.ndarray | None] = []
    for item in values:
        if len(item) < 3:
            points.append(None)
            continue
        x, y, conf = float(item[0]), float(item[1]), float(item[2])
        if math.isfinite(x) and math.isfinite(y) and conf >= threshold:
            points.append(np.asarray([x, y], dtype=np.float32))
        else:
            points.append(None)
    return points


def _visible_keypoint(row: Mapping[str, Any], index: int, threshold: float = 0.5) -> np.ndarray | None:
    points = _visible_keypoints(row, threshold)
    if index < len(points):
        return points[index]
    return None


def _obb_corners(row: Mapping[str, Any]) -> list[np.ndarray]:
    if not (
        _has_xy(row, "obb_cx", "obb_cy")
        and _is_finite(row.get("obb_w"))
        and _is_finite(row.get("obb_h"))
        and _is_finite(row.get("obb_angle"))
    ):
        return []
    center = _xy(row, "obb_cx", "obb_cy")
    width = _float_value(row.get("obb_w"))
    height = _float_value(row.get("obb_h"))
    angle = _float_value(row.get("obb_angle"))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    axis_w = np.asarray([cos_a, sin_a], dtype=np.float32) * (0.5 * width)
    axis_h = np.asarray([-sin_a, cos_a], dtype=np.float32) * (0.5 * height)
    return [
        center + axis_w + axis_h,
        center + axis_w - axis_h,
        center - axis_w + axis_h,
        center - axis_w - axis_h,
    ]


def _orientation_from_keypoints(
    row: Mapping[str, Any],
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:

    points = _visible_keypoints(row, threshold)
    if len(points) < 3:
        return None
    head, body, tail = points[0], points[1], points[2]
    if head is not None and tail is not None:
        reference = body if body is not None else head
        return tail, head, reference
    if head is not None and body is not None:
        return body, head, body
    if body is not None and tail is not None:
        return tail, body, body
    return None


def _cosine_score(direction: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.linalg.norm(direction) * np.linalg.norm(target))
    if denom <= 1e-6:
        return 0.0
    return float(np.clip(np.dot(direction, target) / denom, -1.0, 1.0) * 0.5 + 0.5)
