<div align="center">

# PRP-TCN

### Continuous video-based estimation of group feeding intensity in group-housed pigs using a feeder-centered spatiotemporal representation

**Xinyuan He · Weijia Lin · Ziwei Li · Yanhua Liu · Yizhi Luo · Enli Lyu · Zhixiong Zeng**

*Computers and Electronics in Agriculture*, **258** (2027), 112696

[![Paper](https://img.shields.io/badge/Paper-10.1016%2Fj.compag.2026.112696-2563eb)](https://doi.org/10.1016/j.compag.2026.112696)
[![Dataset](https://img.shields.io/badge/Dataset-Available_by_request-168a75)](#dataset-access)
[![Code](https://img.shields.io/badge/Code-Core_implementation-555555)](#code)

[Overview](#framework-overview) · [Results](#main-results) · [Dataset](#dataset) · [Dataset access](#dataset-access) · [Code](#code) · [Citation](#citation)

</div>

This is the official repository for **PRP-TCN**, a framework for continuous video-based estimation of group feeding intensity in group-housed pigs. It contains the core method implementation and information on requesting access to the research dataset.

## Framework overview

PRP-TCN estimates the number of pigs engaged in sustained feeding at **1-second resolution**. It combines probabilistic radial projection (PRP) with a temporal convolutional network (TCN) to represent feeder-centered spatial relationships and their evolution over time.

<p align="center">
  <a href="assets/framework.jpg"><img src="assets/framework.jpg" alt="PRP-TCN framework: oriented detection and pose estimation, feeder-centered elliptical polar projection, multichannel relation fields, temporal stacking, and temporal convolutional regression." width="100%"></a>
</p>

The perception front end extracts oriented bounding boxes, head/body/tail keypoints, posture, and confidence. PRP maps the unordered detections into a fixed **3 × 12 × 29** relational field describing occupancy, orientation, crowding, accessibility, and observation reliability. The TCN processes a sequence of these fields to produce nonnegative feeding-intensity estimates.

### Highlights

- **Feeder-centered representation.** Variable numbers of pig detections are mapped into a fixed-dimensional, permutation-invariant relational field.
- **Geometry and pose fusion.** OBB footprints, keypoint orientation, and detection confidence describe how pigs occupy and approach the feeding area.
- **Temporal estimation.** Temporal context helps distinguish sustained feeding from brief probing, passing-by behavior, and frame-level detection fluctuations.
- **Group-level behavioral analysis.** Spatial relation fields support analysis of feeder-directed aggregation and changing occupancy patterns as feeding intensity increases.

## Dataset access

The dataset is available upon request for **non-commercial research use**.

1. Download the [Non-Commercial Use Commitment (PDF)](docs/DATASET_NON_COMMERCIAL_COMMITMENT.pdf), or use the [editable text template](docs/DATASET_NON_COMMERCIAL_COMMITMENT.md).
2. Complete the form with your **full name, institution/organization, department or research group, contact email, and intended research use**. Sign and date the commitment confirming that the dataset will not be used for commercial purposes.
3. Email the signed commitment as a PDF or scanned image to **[xin_yuan_he@163.com](mailto:xin_yuan_he@163.com)**. Include your institutional affiliation in the email. Suggested subject: **[PRP-TCN Dataset Request] Your Name — Institution**.
4. After the request is reviewed, dataset access instructions will be provided by email.

**中文说明：** 数据集用于非商业科研用途。申请人需填写并签署非商业用途承诺书，注明姓名、所属单位、院系或课题组、联系邮箱及研究用途，将承诺书 PDF 或扫描件发送至 **xin_yuan_he@163.com**。

## Code

The public code contains the **geometry-aware PRP projector**, **TCN regressor**, and **temporal stability loss**, together with a synthetic example and geometry tests.

```text
feeding_intensity/
├── prp.py          # Probabilistic radial projection and geometry fusion
├── models.py       # Temporal convolutional regression
└── losses.py       # Masked regression and temporal stability losses
examples/
└── synthetic_forward.py
tests/
└── test_prp_geometry.py
```

With Python 3.10 or newer, run the following from the repository root:

```bash
python -m pip install -r requirements.txt
python -m examples.synthetic_forward
python -m unittest discover -s tests -v
```

## Citation

If you use the method or dataset in your research, please cite:

> Xinyuan He, Weijia Lin, Ziwei Li, Yanhua Liu, Yizhi Luo, Enli Lyu, and Zhixiong Zeng. Continuous video-based estimation of group feeding intensity in group-housed pigs using a feeder-centered spatiotemporal representation. *Computers and Electronics in Agriculture*, 258 (2027), 112696. [doi:10.1016/j.compag.2026.112696](https://doi.org/10.1016/j.compag.2026.112696).

```bibtex
@article{He2027PRPTCN,
  title   = {Continuous video-based estimation of group feeding intensity in group-housed pigs using a feeder-centered spatiotemporal representation},
  author  = {He, Xinyuan and Lin, Weijia and Li, Ziwei and Liu, Yanhua and Luo, Yizhi and Lyu, Enli and Zeng, Zhixiong},
  journal = {Computers and Electronics in Agriculture},
  volume  = {258},
  pages   = {112696},
  year    = {2027},
  doi     = {10.1016/j.compag.2026.112696}
}
```

## Contact

For dataset requests and repository enquiries, please contact **[xin_yuan_he@163.com](mailto:xin_yuan_he@163.com)**.
