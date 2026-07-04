"""
AI Race 123 — BTS Digital Twin
3D Gaussian Splatting pipeline for BTS reconstruction and novel view synthesis.

Modules:
    data_loader        — Load drone RGB images + COLMAP camera poses
    colmap_preprocess  — Optional COLMAP SfM (when poses not provided)
    gaussian_model     — 3DGS model + Spherical Harmonics (Inria-compatible)
    train              — Training loop with SH, LPIPS, early stopping
    render             — Novel view synthesis (3 strategies: interp/spiral/grid)
    metrics            — PSNR, SSIM, LPIPS, depth consistency
    pipeline           — End-to-end orchestrator
    segmentation       — (Optional) Semantic-aware BTS component segmentation
"""

__version__ = "2.0.0"
__author__ = "AI Race 123 — BTS Digital Twin Team"
