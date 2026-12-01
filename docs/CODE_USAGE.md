# Code usage

## Included implementation

- `feeding_intensity/prp.py`: feeder-centered radial projection, uncertainty-adaptive kernels, OBB footprints and overlap, directed pose relations, and accessibility channels.
- `feeding_intensity/models.py`: residual dilated temporal convolution and nonnegative regression output.
- `feeding_intensity/losses.py`: masked regression loss and field-change/reliability-gated temporal regularization.
- `examples/synthetic_forward.py`: synthetic input and a randomly initialized model for checking interfaces.
- `tests/test_prp_geometry.py`: synthetic geometry checks.

The NumPy `PRPProjector` produces the full 29-channel field. `TorchPRPLayer` is a separate differentiable point-projection primitive; it does not implement the full geometry-aware 29-channel pipeline.

## Interface check

Use Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m examples.synthetic_forward
python -m unittest discover -s tests -v
```

These are interface and geometry checks, not experiments. The example uses synthetic geometry and an untrained small model; its output is not an estimated count from a trained system. Dependency ranges describe the library requirements, not the original experiment environment.

## Inputs and outputs

`ScenePRPConfig` specifies the feeder center, ring boundaries, angular slots, and optional elliptical geometry in the same image coordinate system as the detections. Defaults follow Section 2.3: three radial regions with boundaries `(0, 190, 360, 530)`, 12 angular slots, elliptical geometry with axis ratio 0.70, and image size `(2304, 1296)`. The feeder center remains an explicit scene-specific input.

Each detection is a mapping. OBB geometry uses `obb_cx`, `obb_cy`, `obb_w`, `obb_h`, and `obb_angle` (radians). `keypoints_json` is a JSON-encoded list of `[x, y, confidence]` entries in head, body, tail order. Detection reliability uses `conf` and `kp_vis_mean`; `class_name` supplies behavior-class evidence. Supported fallback coordinates and optional class scores are handled in the projector.

`PRPProjector.project_instances(instances)` returns `[R, K, 29]`. The channel order is available as `PRP_CHANNELS`. The projection modes are `head_only`, `head_orientation`, `head_obb`, and `head_obb_orientation`.

`PRPTCNRegressor` accepts `[B, T, R, K, C]` and returns nonnegative `[B, T]` predictions. The defaults are 29 channels, hidden width 128, four residual blocks with dilation rates 1/2/4/8, and dropout 0.15. Each block contains two kernel-3 convolutions, giving a receptive field of 61 time points. Its symmetric temporal padding uses both earlier and later context.

`masked_mse(pred, target, mask)` excludes unlabelled positions. `temporal_stability_loss(pred, length_mask, x, channel_names=..., field_channels=..., sharpness=...)` returns an unweighted regularizer. The caller selects the gating channels and sharpness, and supplies the regularization coefficient when combining losses. `length_mask` identifies valid sequence positions, including any valid unlabelled positions. When regularization is disabled, the caller can omit this loss.


## Paper-aligned numerical conventions

Point kernels use `exp(-0.5 * ((delta_theta / sigma_theta)**2 + (delta_r / sigma_r)**2))`, normalized across radial-angular cells. A maximum-logit shift prevents underflow without changing the normalized distribution. Kernel truncation is disabled by default.

Normalized OBB point projections are max-pooled cellwise, then combined with the anchor projection using the stated weighted fusion. Each point kernel has unit mass. The max-pooled footprint is coverage evidence; no additional post-pooling normalization is introduced because the paper does not specify that operation.

Both losses divide by their respective mask/weight sums plus `eps` (default `1e-6`). `feeding_intensity_loss` combines the supervised and temporal terms using the paper's default coefficient `0.03`. Gating channel selection and field-change sharpness remain explicit inputs; their exact values are not specified in the main-text equations. Other channel heuristics retain the source implementation where the paper describes them qualitatively.

`TorchPRPLayer` uses the same normalized Gaussian point kernel in circular coordinates. It remains a separate primitive, not a substitute for the NumPy geometry-aware projector with elliptical coordinates and 29 channels.

This revision follows the published equations and stated architecture. Normalized projections change the input distribution relative to the earlier unnormalized implementation; existing weights from that implementation should not be reused without retraining. The reported paper metrics have not been revalidated with this revision.
