# Citations, licenses, and access dates

All resources accessed 2026-11-16.

## Dataset
- **EuroSAT (RGB)** — Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A Novel Dataset and Deep
  Learning Benchmark for Land Use and Land Cover Classification. *IEEE Journal of Selected Topics in Applied Earth
  Observations and Remote Sensing*, 12(7), 2217–2226.
  Also: Helber et al. (2018), Introducing EuroSAT, *IGARSS 2018*.
  License: MIT. Obtained via `torchvision.datasets.EuroSAT` (torchvision 0.29.2).
  Contains modified Copernicus Sentinel-2 data.

## Pretrained models
- **DINOv2 ViT-S/14** (`dinov2_vits14`) — Oquab, M., et al. (2023). DINOv2: Learning Robust Visual Features without
  Supervision. arXiv:2304.07193. Loaded via `torch.hub` from `facebookresearch/dinov2` (main branch).
  License: Apache 2.0. Used frozen, as a feature extractor.
- **ResNet-18, ImageNet weights** (`ResNet18_Weights.IMAGENET1K_V1`) — He, K., Zhang, X., Ren, S., & Sun, J. (2016).
  Deep Residual Learning for Image Recognition. *CVPR 2016*. Weights from torchvision (BSD-3-Clause), pretrained on
  ImageNet (Deng et al., 2009), whose terms restrict use to non-commercial research and education.

## Software
PyTorch, torchvision 0.29.2, scikit-learn, NumPy, pandas, Matplotlib, Pillow, Streamlit.
Exact versions are pinned in `requirements.txt`.