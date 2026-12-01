import json

import numpy as np
import torch

from feeding_intensity import PRP_CHANNELS, PRPProjector, ScenePRPConfig
from feeding_intensity.models import PRPTCNRegressor


def main():
    config = ScenePRPConfig(
        name="synthetic", feeder_center=(100.0, 100.0),
        image_size=(400, 300),
    )
    instance = {
        "obb_cx": 150.0, "obb_cy": 100.0, "obb_w": 80.0,
        "obb_h": 32.0, "obb_angle": 0.0, "conf": 0.9,
        "kp_vis_mean": 0.95, "class_name": "standing_feeding",
        "keypoints_json": json.dumps([
            [120.0, 100.0, 0.95], [150.0, 100.0, 0.95],
            [185.0, 100.0, 0.95],
        ]),
    }
    field = PRPProjector(config).project_instances([instance])
    x = torch.from_numpy(np.stack([field] * 5)).unsqueeze(0)
    model = PRPTCNRegressor()
    model.eval()
    with torch.no_grad():
        prediction = model(x)
    assert prediction.shape == (1, 5)
    assert torch.isfinite(prediction).all()
    print(f"Synthetic field: {field.shape}; untrained model output: {tuple(prediction.shape)}")


if __name__ == "__main__":
    main()
