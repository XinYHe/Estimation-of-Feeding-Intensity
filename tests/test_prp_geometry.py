import json
import unittest

import numpy as np

from feeding_intensity.prp import PRP_CHANNELS, PRPProjector, ScenePRPConfig


def instance(
    cx: float,
    cy: float,
    *,
    head=(120.0, 100.0, 0.95),
    body=(150.0, 100.0, 0.95),
    tail=(185.0, 100.0, 0.95),
    width=80.0,
    height=32.0,
):
    return {
        "obb_cx": cx,
        "obb_cy": cy,
        "obb_w": width,
        "obb_h": height,
        "obb_angle": 0.0,
        "head_x": head[0] if head is not None else "",
        "head_y": head[1] if head is not None else "",
        "keypoints_json": json.dumps([head, body, tail]),
        "conf": 0.9,
        "kp_vis_mean": 0.95,
        "class_name": "standing_feeding",
    }


class GeometryAwarePRPTests(unittest.TestCase):
    def config(self, mode="head_obb_orientation"):
        return ScenePRPConfig(
            name="synthetic",
            feeder_center=(100.0, 100.0),
            ring_edges=(0.0, 60.0, 140.0, 260.0),
            num_slots=24,
            sigma_r=20.0,
            sigma_theta=0.12,
            projection_mode=mode,
            image_size=(400, 300),
        )

    def test_output_shape_and_finite_values(self):
        field = PRPProjector(self.config()).project_instances([instance(150.0, 100.0)])
        self.assertEqual(field.shape, (3, 24, len(PRP_CHANNELS)))
        self.assertTrue(np.isfinite(field).all())

    def test_obb_projection_spreads_body_evidence(self):
        row = instance(165.0, 100.0, width=120.0, height=40.0)
        head_only = PRPProjector(self.config("head_only")).project_instances([row])
        geometry = PRPProjector(self.config()).project_instances([row])
        head_support = np.count_nonzero(head_only[..., 0] > 0.1)
        body_support = np.count_nonzero(geometry[..., 21] > 0.1)
        self.assertGreater(body_support, head_support)
        self.assertLessEqual(float(geometry[..., 21].max()), 1.0)

    def test_overlapping_obb_generates_overlap_pressure(self):
        first = instance(150.0, 100.0)
        second = instance(
            158.0,
            105.0,
            head=(128.0, 105.0, 0.95),
            body=(158.0, 105.0, 0.95),
            tail=(193.0, 105.0, 0.95),
        )
        field = PRPProjector(self.config()).project_instances([first, second])
        self.assertGreater(float(field[..., 23].max()), 0.1)
        self.assertGreater(float(field[..., 18].max()), 0.0)

    def test_orientation_relation_fallback_order(self):
        projector = PRPProjector(self.config())
        tail_head = projector.project_instances([instance(150.0, 100.0)])
        body_head = projector.project_instances(
            [instance(150.0, 100.0, tail=(185.0, 100.0, 0.1))]
        )
        tail_body = projector.project_instances(
            [instance(150.0, 100.0, head=(120.0, 100.0, 0.1))]
        )
        self.assertGreater(float(tail_head[..., 25].max()), 0.0)
        self.assertEqual(float(tail_head[..., 26].max()), 0.0)
        self.assertGreater(float(body_head[..., 27].max()), 0.0)
        self.assertGreater(float(tail_body[..., 26].max()), 0.0)

    def test_head_only_ablation_disables_new_geometry_channels(self):
        field = PRPProjector(self.config("head_only")).project_instances(
            [instance(150.0, 100.0)]
        )
        self.assertEqual(float(field[..., 21].max()), 0.0)
        self.assertEqual(float(field[..., 23].max()), 0.0)
        self.assertEqual(float(field[..., 24].max()), 0.0)
        self.assertEqual(float(field[..., 28].max()), 0.0)


if __name__ == "__main__":
    unittest.main()
