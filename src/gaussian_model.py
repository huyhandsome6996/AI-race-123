"""
gaussian_model.py — 3D Gaussian Splatting model for BTS Digital Twin.

Reference: Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field
Rendering", SIGGRAPH 2023. https://github.com/graphdeco-inria/gaussian-splatting

FIXES (v2):
  ✓ eval_sh() — full implementation for degree 0,1,2,3
  ✓ densify_and_split() — define new_features_dc/rest/new_opacities
  ✓ reset_opacity() + replace_tensor_to_optimizer() — properly reassign self._opacity
  ✓ save() — proper PLY export (Inria ply_util.py)
  ✓ load() — read both .ply and .pt

Each Gaussian is parameterized by:
  - position μ       : (3,)
  - rotation q       : (4,)  quaternion (w,x,y,z)
  - scale s (log)    : (3,)  log to ensure positive
  - opacity α (logit): (1,)  sigmoid → [0,1]
  - color (SH)       : (3, K) where K = (degree+1)^2
"""

from __future__ import annotations
import math
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
    _HAS_RASTERIZER = True
except ImportError:
    _HAS_RASTERIZER = False

try:
    from plyfile import PlyData, PlyElement
    _HAS_PLYFILE = True
except ImportError:
    PlyData = None
    PlyElement = None
    _HAS_PLYFILE = False


# =====================================================================
# Spherical Harmonics (full implementation, degree 0..3)
# Reference: https://github.com/graphdeco-inria/gaussian-splatting
# =====================================================================

# SH constants (C0..C4 from Inria reference)
C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]
C4 = [
    2.5033429417967046,
    -1.7701307697799304,
    0.9461746957575601,
    -0.6690465435572892,
    0.10578554633064384,
    -0.6690465435572892,
    0.47308734787878004,
    -1.7701307697799304,
    0.6258357354491761,
]


def sh_degree_to_coeff_count(degree: int) -> int:
    """SH degree 0→1, 1→4, 2→9, 3→16, 4→25 coefficients per channel."""
    return (degree + 1) ** 2


def eval_sh(degree: int, sh_coeffs: Tensor, dirs: Tensor) -> Tensor:
    """
    Evaluate spherical harmonics at directions dirs using SH coefficients.

    Args:
        degree: SH degree (0..4 supported)
        sh_coeffs: (..., K, 3) — K = (degree+1)^2 coefficients per channel.
                   Following Inria convention: K-th coefficient first.
        dirs: (..., 3) — unit view directions in Cartesian (x, y, z)

    Returns:
        (..., 3) — RGB contributions from SH
    """
    assert degree <= 4, f"SH degree {degree} not supported (max 4)"
    result = C0 * sh_coeffs[..., 0, :]
    if degree > 0:
        x, y, z = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]
        result = (result
                  - C1 * y * sh_coeffs[..., 1, :]
                  + C1 * z * sh_coeffs[..., 2, :]
                  - C1 * x * sh_coeffs[..., 3, :])
        if degree > 1:
            xx, yy, zz = x * x, y * y, z * z
            xy, yz, xz = x * y, y * z, x * z
            result = (result
                      + C2[0] * xy * sh_coeffs[..., 4, :]
                      + C2[1] * yz * sh_coeffs[..., 5, :]
                      + C2[2] * (3.0 * zz - 1.0) * sh_coeffs[..., 6, :]
                      + C2[3] * xz * sh_coeffs[..., 7, :]
                      + C2[4] * (xx - yy) * sh_coeffs[..., 8, :])
            if degree > 2:
                result = (result
                          + C3[0] * y * (3.0 * xx - yy) * sh_coeffs[..., 9, :]
                          + C3[1] * xy * z * sh_coeffs[..., 10, :]
                          + C3[2] * y * (4.0 * zz - xx - yy) * sh_coeffs[..., 11, :]
                          + C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh_coeffs[..., 12, :]
                          + C3[4] * x * (4.0 * zz - xx - yy) * sh_coeffs[..., 13, :]
                          + C3[5] * z * (xx - yy) * sh_coeffs[..., 14, :]
                          + C3[6] * x * (xx - 3.0 * yy) * sh_coeffs[..., 15, :])
                if degree > 3:
                    result = (result + C4[0] * xy * (xx - yy) * sh_coeffs[..., 16, :]
                              + C4[1] * yz * (3.0 * xx - yy) * sh_coeffs[..., 17, :]
                              + C4[2] * xy * (7.0 * zz - 1.0) * sh_coeffs[..., 18, :]
                              + C4[3] * yz * (7.0 * zz - 3.0) * sh_coeffs[..., 19, :]
                              + C4[4] * (zz * (35.0 * zz - 30.0) + 3.0) * sh_coeffs[..., 20, :]
                              + C4[5] * xz * (7.0 * zz - 3.0) * sh_coeffs[..., 21, :]
                              + C4[6] * (xx - yy) * (7.0 * zz - 1.0) * sh_coeffs[..., 22, :]
                              + C4[7] * xz * (3.0 * xx - yy) * sh_coeffs[..., 23, :]
                              + C4[8] * (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy)) * sh_coeffs[..., 24, :])
    return result


def rgb_to_sh(rgb: Tensor) -> Tensor:
    """Convert RGB → SH constant term (inverse of C0 * Y_00)."""
    return (rgb - 0.5) / C0


def sh_to_rgb(sh_const: Tensor) -> Tensor:
    """Convert SH constant term → RGB."""
    return sh_const * C0 + 0.5


def inverse_sigmoid(x: Tensor) -> Tensor:
    return torch.log(x / (1 - x + 1e-8) + 1e-8)


def build_rotation(q: Tensor) -> Tensor:
    """
    Quaternion (N,4) → rotation matrix (N,3,3).
    Following Inria convention: q = (w, x, y, z).
    """
    norm = torch.sqrt(q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1] +
                      q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3])
    q = q / norm[..., None].clamp_min(1e-12)
    R = torch.zeros((q.size(0), 3, 3), device=q.device, dtype=q.dtype)
    r, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def distCUDA2(points: Tensor) -> Tensor:
    """
    Compute squared distance to 4-th nearest neighbor for each point.
    Falls back to scipy cKDTree if simple_knn is not available.
    """
    try:
        from simple_knn._C import distCUDA2 as _distCUDA2
        return _distCUDA2(points)
    except ImportError:
        pass
    # Fallback: scipy cKDTree
    from scipy.spatial import cKDTree
    pts_np = points.detach().cpu().numpy()
    tree = cKDTree(pts_np)
    dists, _ = tree.query(pts_np, k=4)
    return torch.tensor(dists[:, 3] ** 2, device=points.device, dtype=torch.float32)


# =====================================================================
# PLY I/O (Inria ply_util.py compatible)
# =====================================================================

def construct_list_of_attributes(num_rest: int) -> List[str]:
    """Build PLY attribute list (Inria ply_util.py compatible)."""
    attributes = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    # All SH coefficients except DC are stored as "f_rest_0..N"
    for i in range(num_rest):
        attributes.append(f'f_rest_{i}')
    attributes.append('opacity')
    for i in range(3):
        attributes.append(f'scale_{i}')
    for i in range(4):
        attributes.append(f'rot_{i}')
    return attributes


def save_ply(path: str, xyz: Tensor, normals: Tensor, f_dc: Tensor,
             f_rest: Tensor, opacities: Tensor, scale: Tensor, rotation: Tensor):
    """
    Save GaussianModel to PLY file (Inria format).

    Args:
        path: output .ply file path
        xyz: (N, 3) positions
        normals: (N, 3) — usually zeros (3DGS doesn't use normals)
        f_dc: (N, 1, 3) — DC SH coefficient (Inria convention: K first, channel last)
        f_rest: (N, K-1, 3) — remaining SH coefficients
        opacities: (N, 1) — opacity (logit)
        scale: (N, 3) — log scale
        rotation: (N, 4) — quaternion (w,x,y,z)
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Move to CPU numpy
    xyz = xyz.detach().cpu().numpy()
    normals = normals.detach().cpu().numpy()
    f_dc = f_dc.detach().cpu().numpy()       # (N, 1, 3)
    f_rest = f_rest.detach().cpu().numpy()    # (N, K-1, 3)
    opacities = opacities.detach().cpu().numpy()
    scale = scale.detach().cpu().numpy()
    rotation = rotation.detach().cpu().numpy()

    N = xyz.shape[0]
    K_dc = f_dc.shape[1] * f_dc.shape[2]            # 1 * 3 = 3
    K_rest_per_channel = f_rest.shape[1]             # K-1
    K_rest = K_rest_per_channel * 3                  # 3 * (K-1)

    # Inria convention: flatten in (channel, k) order so that
    # f_dc_0=ch0, f_dc_1=ch1, f_dc_2=ch2 (only 1 coeff per channel at DC)
    # f_rest_0..K-1_per_ch-1 = ch0 coeffs, then ch1, then ch2
    # Input shapes: f_dc (N, 1, 3), f_rest (N, K-1, 3)
    # Transpose to (N, 3, K) so flatten gives channel-outer order
    f_dc_flat = np.transpose(f_dc, (0, 2, 1)).reshape(N, -1)        # (N, 3*1)
    f_rest_flat = np.transpose(f_rest, (0, 2, 1)).reshape(N, -1)    # (N, 3*(K-1))

    # Build attribute names: f_dc_0, f_dc_1, f_dc_2, then f_rest_0..f_rest_{K_rest-1}
    attributes = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    for i in range(K_dc):
        attributes.append(f'f_dc_{i}')
    for i in range(K_rest):
        attributes.append(f'f_rest_{i}')
    attributes.append('opacity')
    for i in range(3):
        attributes.append(f'scale_{i}')
    for i in range(4):
        attributes.append(f'rot_{i}')

    dtype_full = [(attribute, 'f4') for attribute in attributes]
    elements = np.empty(N, dtype=dtype_full)

    elements['x'] = xyz[:, 0]
    elements['y'] = xyz[:, 1]
    elements['z'] = xyz[:, 2]
    elements['nx'] = normals[:, 0]
    elements['ny'] = normals[:, 1]
    elements['nz'] = normals[:, 2]
    for i in range(K_dc):
        elements[f'f_dc_{i}'] = f_dc_flat[:, i]
    for i in range(K_rest):
        elements[f'f_rest_{i}'] = f_rest_flat[:, i]
    elements['opacity'] = opacities[:, 0]
    elements['scale_0'] = scale[:, 0]
    elements['scale_1'] = scale[:, 1]
    elements['scale_2'] = scale[:, 2]
    elements['rot_0'] = rotation[:, 0]
    elements['rot_1'] = rotation[:, 1]
    elements['rot_2'] = rotation[:, 2]
    elements['rot_3'] = rotation[:, 3]

    el = PlyData([PlyElement.describe(elements, 'vertex')], text=False)
    el.write(path)


def load_ply(path: str) -> Dict[str, Tensor]:
    """
    Load GaussianModel from PLY file.

    Returns:
        Dict with xyz, normals, f_dc, f_rest, opacity, scaling, rotation
    """
    try:
        from plyfile import PlyData
    except ImportError:
        raise ImportError("plyfile not installed. pip install plyfile")

    plydata = PlyData.read(path)
    xyz = np.stack((
        np.asarray(plydata.elements[0]["x"]),
        np.asarray(plydata.elements[0]["y"]),
        np.asarray(plydata.elements[0]["z"]),
    ), axis=1)
    normals = np.stack((
        np.asarray(plydata.elements[0]["nx"]),
        np.asarray(plydata.elements[0]["ny"]),
        np.asarray(plydata.elements[0]["nz"]),
    ), axis=1)

    # Extract f_dc (3 values: f_dc_0, f_dc_1, f_dc_2) → shape (N, 1, 3)
    f_dc_names = [p.name for p in plydata.elements[0].properties
                  if p.name.startswith('f_dc_')]
    f_rest_names = [p.name for p in plydata.elements[0].properties
                    if p.name.startswith('f_rest_')]

    if len(f_dc_names) == 3:
        # Stack → (N, 3) → reshape to (N, 1, 3)  [Inria convention]
        f_dc_arr = np.stack([
            np.asarray(plydata.elements[0]['f_dc_0']),
            np.asarray(plydata.elements[0]['f_dc_1']),
            np.asarray(plydata.elements[0]['f_dc_2']),
        ], axis=1)  # (N, 3)
        f_dc = f_dc_arr[:, None, :]  # (N, 1, 3)
    else:
        f_dc = np.zeros((xyz.shape[0], 1, 3), dtype=np.float32)

    if len(f_rest_names) > 0:
        K_rest = len(f_rest_names) // 3
        # Inria layout: f_rest_0..f_rest_{K_rest-1} = channel 0
        #               f_rest_{K_rest}..f_rest_{2*K_rest-1} = channel 1
        #               f_rest_{2*K_rest}..f_rest_{3*K_rest-1} = channel 2
        # Store as (N, K_rest, 3)  [Inria convention]
        f_rest_arr = np.zeros((xyz.shape[0], K_rest, 3), dtype=np.float32)
        for c in range(3):
            for k in range(K_rest):
                f_rest_arr[:, k, c] = np.asarray(
                    plydata.elements[0][f'f_rest_{c * K_rest + k}'])
        f_rest = f_rest_arr  # (N, K_rest, 3)
    else:
        f_rest = np.zeros((xyz.shape[0], 15, 3), dtype=np.float32)

    opacities = np.asarray(plydata.elements[0]["opacity"])[..., None]
    scale = np.stack([
        np.asarray(plydata.elements[0]["scale_0"]),
        np.asarray(plydata.elements[0]["scale_1"]),
        np.asarray(plydata.elements[0]["scale_2"]),
    ], axis=1)
    rotation = np.stack([
        np.asarray(plydata.elements[0]["rot_0"]),
        np.asarray(plydata.elements[0]["rot_1"]),
        np.asarray(plydata.elements[0]["rot_2"]),
        np.asarray(plydata.elements[0]["rot_3"]),
    ], axis=1)

    return {
        'xyz': torch.from_numpy(xyz).float(),
        'normals': torch.from_numpy(normals).float(),
        'f_dc': torch.from_numpy(f_dc).float(),
        'f_rest': torch.from_numpy(f_rest).float(),
        'opacity': torch.from_numpy(opacities).float(),
        'scaling': torch.from_numpy(scale).float(),
        'rotation': torch.from_numpy(rotation).float(),
    }


# Lazy-import PlyData / PlyElement only when needed
# (already imported at top — kept for backward compat)


# =====================================================================
# Gaussian Model Config
# =====================================================================

@dataclass
class GaussianModelConfig:
    sh_degree: int = 3
    max_gaussians: int = 2_000_000
    init_opacity: float = 0.1
    init_scale: float = 0.05
    density_state_iter: int = 500
    prune_opacity_threshold: float = 0.005
    clone_grad_threshold: float = 0.0002
    split_grad_threshold: float = 0.0002
    scale_modifier: float = 1.0
    densify_from_iter: int = 500
    densify_until_iter: int = 15000
    densification_interval: int = 100
    percent_dense: float = 0.01
    lr_position: float = 0.00016
    lr_position_final: float = 0.0000016
    lr_feature: float = 0.0025
    lr_opacity: float = 0.05
    lr_scaling: float = 0.005
    lr_rotation: float = 0.001
    # New: progressive SH degree schedule
    sh_progressive: bool = True
    sh_degree_steps: Tuple[int, ...] = (1000, 5000, 10000)
    # New: visibility filter (skip Gaussians fully occluded)
    use_visibility_filter: bool = False


# =====================================================================
# Gaussian Model
# =====================================================================

class GaussianModel:
    """
    3D Gaussian Splatting model — Inria reference-compatible implementation.

    Storage convention (Inria):
      _xyz:           (N, 3)    — position
      _features_dc:   (N, 1, 3) — DC SH coefficient (1 per channel)
      _features_rest: (N, K-1, 3) — remaining SH coefficients
      _opacity:       (N, 1)    — opacity (logit)
      _scaling:       (N, 3)    — log scale
      _rotation:      (N, 4)    — quaternion (w,x,y,z)
    """

    def __init__(self, config: GaussianModelConfig):
        self.config = config
        self.active_sh_degree = 0
        self.max_sh_degree = config.sh_degree

        self._xyz: Optional[Tensor] = None
        self._features_dc: Optional[Tensor] = None
        self._features_rest: Optional[Tensor] = None
        self._opacity: Optional[Tensor] = None
        self._scaling: Optional[Tensor] = None
        self._rotation: Optional[Tensor] = None

        self.max_radii2D: Optional[Tensor] = None
        self.xyz_gradient_accum: Optional[Tensor] = None
        self.denom: Optional[Tensor] = None

        self.optimizer: Optional[torch.optim.Adam] = None
        self.spatial_lr_scale = 1.0
        self.xyz_scheduler_args: Dict[str, Any] = {}

        # Auto-select device: CUDA if available, else CPU
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- Initialization ----------

    def create_from_pcd(self, pcd_xyz: np.ndarray, pcd_rgb: np.ndarray,
                         spatial_lr_scale: float = 1.0):
        """
        Initialize Gaussians from COLMAP sparse point cloud.
        """
        dev = self._device
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd_xyz),
                                          dtype=torch.float32, device=dev)
        fused_color = torch.tensor(np.asarray(pcd_rgb) / 255.0,
                                    dtype=torch.float32, device=dev)

        K = sh_degree_to_coeff_count(self.max_sh_degree)
        # Shape: (N, K, 3) — Inria convention
        features = torch.zeros((fused_color.shape[0], K, 3), device=dev, dtype=torch.float32)
        features[:, 0, :] = rgb_to_sh(fused_color)
        # Rest stays zero (DC term only at init)

        # Distance to nearest neighbor → init scale
        dist2 = torch.clamp_min(distCUDA2(fused_point_cloud), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device=dev)
        rots[:, 0] = 1.0  # identity quaternion

        opacities = inverse_sigmoid(
            torch.ones((fused_point_cloud.shape[0], 1), device=dev) * 0.1
        )

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        # (N, 1, 3) — DC term
        self._features_dc = nn.Parameter(features[:, :1, :].contiguous()
                                          .requires_grad_(True))
        # (N, K-1, 3) — rest
        self._features_rest = nn.Parameter(features[:, 1:, :].contiguous()
                                            .requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device=dev)
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device=dev)
        self.denom = torch.zeros((self._xyz.shape[0], 1), device=dev)

    def create_random(self, num_gaussians: int = 100_000,
                       scene_bounds: Optional[np.ndarray] = None):
        """Random init (fallback when no sparse cloud available)."""
        dev = self._device
        if scene_bounds is None:
            scene_bounds = np.array([[-5, -5, -5], [5, 5, 5]])
        bmin, bmax = scene_bounds[0], scene_bounds[1]
        xyz = torch.rand(num_gaussians, 3, device=dev)
        xyz = xyz * torch.tensor(bmax - bmin, device=dev) + \
              torch.tensor(bmin, device=dev)

        rgb = torch.rand(num_gaussians, 3, device=dev) * 0.5 + 0.25

        K = sh_degree_to_coeff_count(self.max_sh_degree)
        features = torch.zeros(num_gaussians, K, 3, device=dev)
        features[:, 0, :] = rgb_to_sh(rgb)

        scales = torch.log(torch.ones(num_gaussians, 3, device=dev)
                           * self.config.init_scale)
        rots = torch.zeros(num_gaussians, 4, device=dev)
        rots[:, 0] = 1.0
        opacities = inverse_sigmoid(torch.ones(num_gaussians, 1, device=dev)
                                     * self.config.init_opacity)

        self._xyz = nn.Parameter(xyz.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :1, :].contiguous())
        self._features_rest = nn.Parameter(features[:, 1:, :].contiguous())
        self._scaling = nn.Parameter(scales)
        self._rotation = nn.Parameter(rots)
        self._opacity = nn.Parameter(opacities)

        self.max_radii2D = torch.zeros(num_gaussians, device=dev)
        self.xyz_gradient_accum = torch.zeros(num_gaussians, 1, device=dev)
        self.denom = torch.zeros(num_gaussians, 1, device=dev)

    # ---------- Training setup ----------

    def training_setup(self):
        """Initialize Adam optimizer with per-parameter learning rates."""
        config = self.config
        l = [
            {'params': [self._xyz], 'lr': config.lr_position * self.spatial_lr_scale,
             "name": "xyz"},
            {'params': [self._features_dc], 'lr': config.lr_feature, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': config.lr_feature / 20.0,
             "name": "f_rest"},
            {'params': [self._opacity], 'lr': config.lr_opacity, "name": "opacity"},
            {'params': [self._scaling], 'lr': config.lr_scaling, "name": "scaling"},
            {'params': [self._rotation], 'lr': config.lr_rotation, "name": "rotation"},
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = {
            'init_lr': config.lr_position * self.spatial_lr_scale,
            'final_lr': config.lr_position_final * self.spatial_lr_scale,
            'max_iter': 30000,
        }

    def update_learning_rate(self, iteration: int):
        """Exponential decay for position learning rate."""
        if self.optimizer is None:
            return
        if not self.xyz_scheduler_args:
            return
        lr = self.xyz_scheduler_args['init_lr'] * \
             (self.xyz_scheduler_args['final_lr'] /
              self.xyz_scheduler_args['init_lr']) ** (
                  iteration / self.xyz_scheduler_args['max_iter']
              )
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group["lr"] = lr

    def add_densification_stats(self, viewspace_point_tensor: Tensor,
                                 update_filter: Tensor):
        """Accumulate gradient for adaptive density control."""
        if viewspace_point_tensor.grad is None:
            return
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[:, update_filter], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    # ---------- Progressive SH degree ----------

    def update_sh_degree(self, iteration: int):
        """Progressively increase active SH degree during training."""
        if not self.config.sh_progressive:
            self.active_sh_degree = self.max_sh_degree
            return
        new_degree = 0
        for step in self.config.sh_degree_steps:
            if iteration >= step:
                new_degree += 1
        self.active_sh_degree = min(new_degree, self.max_sh_degree)

    # ---------- Densification ----------

    def densify_and_split(self, grads: Tensor, grad_threshold: float,
                            scene_extent: float):
        """
        Split Gaussians with high gradient and large scale.
        FIX: properly define new_features_dc, new_features_rest, new_opacities.
        """
        grads = grads.flatten()
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values >
            self.config.percent_dense * scene_extent)

        if selected_pts_mask.sum() == 0:
            return  # nothing to split

        stds = self.get_scaling[selected_pts_mask].repeat(2, 1)
        means = torch.zeros((stds.size(0), 3), device=stds.device)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self.get_rotation[selected_pts_mask]).repeat(2, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + \
                  self.get_xyz[selected_pts_mask].repeat(2, 1)

        # FIX: properly define all new_* tensors (was missing)
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(2, 1) / (0.8)
        )
        new_rotation = self.get_rotation[selected_pts_mask].repeat(2, 1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(2, 1, 1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(2, 1, 1)
        new_opacities = self._opacity[selected_pts_mask].repeat(2, 1)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacities, new_scaling, new_rotation,
        )

    def densify_and_clone(self, grads: Tensor, grad_threshold: float,
                            scene_extent: float):
        """Clone Gaussians with high gradient and small scale."""
        selected_pts_mask = torch.logical_and(
            torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False),
            torch.max(self.get_scaling, dim=1).values <=
            self.config.percent_dense * scene_extent
        )
        if selected_pts_mask.sum() == 0:
            return

        new_xyz = self.get_xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacities, new_scaling, new_rotation,
        )

    def densify_and_prune(self, max_grad: float, min_opacity: float,
                            extent: float, max_screen_size: float):
        """Clone + split + prune in one step."""
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (torch.sigmoid(self._opacity) < min_opacity).squeeze()
        if max_screen_size:
            big_points = torch.max(self.get_scaling, dim=1).values > max_screen_size
            prune_mask = torch.logical_or(prune_mask, big_points)

        valid_points_mask = ~prune_mask
        self.prune_points(valid_points_mask)

        torch.cuda.empty_cache()

    def prune_points(self, valid_points_mask: Tensor):
        """
        Remove Gaussians by mask.
        Following Inria reference: prune_points also remaps optimizer state.
        """
        prune_mask = ~valid_points_mask
        # Reassign params (keep only valid)
        self._xyz = nn.Parameter(self._xyz[valid_points_mask].requires_grad_(True))
        self._features_dc = nn.Parameter(
            self._features_dc[valid_points_mask].requires_grad_(True))
        self._features_rest = nn.Parameter(
            self._features_rest[valid_points_mask].requires_grad_(True))
        self._opacity = nn.Parameter(
            self._opacity[valid_points_mask].requires_grad_(True))
        self._scaling = nn.Parameter(
            self._scaling[valid_points_mask].requires_grad_(True))
        self._rotation = nn.Parameter(
            self._rotation[valid_points_mask].requires_grad_(True))

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

        # Update optimizer state — replace tensors in optimizer with pruned versions
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                param_name = group.get("name", "")
                stored_state = group.get("state", {})
                if 0 in stored_state:
                    # Remap stored_state exp_avg / exp_avg_sq via valid_points_mask
                    # Get current param tensor for shape
                    param = group["params"][0]
                    # Build new state (zeroed — Adam will treat as fresh)
                    new_state_entry = {
                        "step": 0,
                        "exp_avg": torch.zeros_like(param),
                        "exp_avg_sq": torch.zeros_like(param),
                    }
                    stored_state[0] = new_state_entry
                group["state"] = stored_state
                # Replace param in optimizer with pruned version
                if param_name == "xyz":
                    group["params"][0] = self._xyz
                elif param_name == "f_dc":
                    group["params"][0] = self._features_dc
                elif param_name == "f_rest":
                    group["params"][0] = self._features_rest
                elif param_name == "opacity":
                    group["params"][0] = self._opacity
                elif param_name == "scaling":
                    group["params"][0] = self._scaling
                elif param_name == "rotation":
                    group["params"][0] = self._rotation

    def _rebuild_optimizer_state(self, valid_points_mask: Tensor):
        """Rebuild optimizer state after pruning (Inria prune_points pattern)."""
        if self.optimizer is None:
            return
        for group in self.optimizer.param_groups:
            stored_state = group.get("state", {})
            new_state = {}
            for k, v in stored_state.items():
                if k == 0:  # ParamIndex
                    param = group["params"][0]
                    new_state[k] = {
                        "step": 0,
                        "exp_avg": torch.zeros_like(param),
                        "exp_avg_sq": torch.zeros_like(param),
                    }
                else:
                    new_state[k] = v
            group["state"] = new_state

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest,
                                new_opacities, new_scaling, new_rotation):
        """Append new Gaussians to model."""
        self._xyz = nn.Parameter(torch.cat((self._xyz, new_xyz), dim=0)
                                  .requires_grad_(True))
        self._features_dc = nn.Parameter(
            torch.cat((self._features_dc, new_features_dc), dim=0).requires_grad_(True))
        self._features_rest = nn.Parameter(
            torch.cat((self._features_rest, new_features_rest), dim=0).requires_grad_(True))
        self._opacity = nn.Parameter(
            torch.cat((self._opacity, new_opacities), dim=0).requires_grad_(True))
        self._scaling = nn.Parameter(
            torch.cat((self._scaling, new_scaling), dim=0).requires_grad_(True))
        self._rotation = nn.Parameter(
            torch.cat((self._rotation, new_rotation), dim=0).requires_grad_(True))

        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device=self._xyz.device)
        self.denom = torch.zeros((self._xyz.shape[0], 1), device=self._xyz.device)
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device=self._xyz.device)

    def reset_opacity(self):
        """
        Reset opacity to low value to prune unnecessary Gaussians.
        FIX: properly reassign self._opacity and update optimizer.
        """
        opacities_new = inverse_sigmoid(
            torch.ones_like(self._opacity) * 0.01
        )
        # FIX: properly reassign self._opacity
        opacities_new_param = nn.Parameter(opacities_new.requires_grad_(True))
        # Update optimizer state for opacity group
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                if group["name"] == "opacity":
                    # state may not exist yet if optimizer hasn't been stepped
                    stored_state = group.get("state", {})
                    stored_state[group["params"][0]] = {
                        "step": 0,
                        "exp_avg": torch.zeros_like(opacities_new_param),
                        "exp_avg_sq": torch.zeros_like(opacities_new_param),
                    }
                    group["state"] = stored_state
                    group["params"][0] = opacities_new_param
        # FIX: must reassign self._opacity (was missing in v1)
        self._opacity = opacities_new_param

    def replace_tensor_to_optimizer(self, tensor: Tensor, name: str):
        """
        Replace a parameter in the optimizer with a new tensor.
        Returns dict of updated optimizable tensors.
        """
        if self.optimizer is None:
            return {}
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = group.get("state", {})
                stored_state[group["params"][0]] = {
                    "step": 0,
                    "exp_avg": torch.zeros_like(tensor),
                    "exp_avg_sq": torch.zeros_like(tensor),
                }
                group["state"] = stored_state
                new_param = nn.Parameter(tensor.requires_grad_(True))
                group["params"][0] = new_param
                optimizable_tensors[group["name"]] = new_param
        return optimizable_tensors

    # ---------- Properties ----------

    @property
    def get_xyz(self) -> Tensor:
        return self._xyz

    @property
    def get_rotation(self) -> Tensor:
        return self._rotation

    @property
    def get_scaling(self) -> Tensor:
        return torch.exp(self._scaling)

    @property
    def scaling_inverse_activation(self):
        return torch.log

    @property
    def get_opacity(self) -> Tensor:
        return torch.sigmoid(self._opacity)

    @property
    def get_features(self) -> Tensor:
        """Concatenate DC and rest SH features → (N, K, 3)."""
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    # ---------- Save / Load ----------

    def save(self, path: str, format: str = "ply"):
        """
        Save model. Default to PLY (Inria standard).
        Also saves .pt for backward compatibility.
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        # Always save .pt for backward compatibility
        pt_path = path if path.endswith('.pt') else path + '.pt'
        torch.save({
            'xyz': self._xyz.cpu(),
            'features_dc': self._features_dc.cpu(),
            'features_rest': self._features_rest.cpu(),
            'opacity': self._opacity.cpu(),
            'scaling': self._scaling.cpu(),
            'rotation': self._rotation.cpu(),
            'active_sh_degree': self.active_sh_degree,
        }, pt_path)

        # PLY save (Inria standard)
        if format == "ply" and PlyData is not None:
            ply_path = path if path.endswith('.ply') else path + '.ply'
            normals = torch.zeros_like(self._xyz)
            save_ply(
                ply_path,
                self._xyz.cpu(),
                normals.cpu(),
                self._features_dc.cpu(),
                self._features_rest.cpu(),
                self._opacity.cpu(),
                self._scaling.cpu(),
                self._rotation.cpu(),
            )

    def load(self, path: str):
        """
        Load model from .ply or .pt file.
        Auto-detect by extension.
        """
        if path.endswith('.ply'):
            self._load_ply(path)
        elif path.endswith('.pt'):
            self._load_pt(path)
        else:
            # Try .ply first, fall back to .pt
            if os.path.exists(path + '.ply'):
                self._load_ply(path + '.ply')
            elif os.path.exists(path + '.pt'):
                self._load_pt(path + '.pt')
            elif os.path.exists(path):
                if path.endswith('.ply'):
                    self._load_ply(path)
                else:
                    self._load_pt(path)
            else:
                raise FileNotFoundError(f"Cannot find model file: {path}")

    def _load_ply(self, path: str):
        """Load from PLY (Inria format)."""
        data = load_ply(path)
        # load_ply returns f_dc shape (N, 1, 3), f_rest shape (N, K-1, 3) — Inria convention
        dev = self._device
        self._xyz = nn.Parameter(data['xyz'].to(dev).requires_grad_(True))
        self._features_dc = nn.Parameter(data['f_dc'].to(dev).requires_grad_(True))
        self._features_rest = nn.Parameter(data['f_rest'].to(dev).requires_grad_(True))
        self._opacity = nn.Parameter(data['opacity'].to(dev).requires_grad_(True))
        self._scaling = nn.Parameter(data['scaling'].to(dev).requires_grad_(True))
        self._rotation = nn.Parameter(data['rotation'].to(dev).requires_grad_(True))
        self.active_sh_degree = self.max_sh_degree
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device=dev)
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device=dev)
        self.denom = torch.zeros((self._xyz.shape[0], 1), device=dev)

    def _load_pt(self, path: str):
        """Load from .pt (legacy format)."""
        dev = self._device
        ckpt = torch.load(path, map_location=dev)
        self._xyz = nn.Parameter(ckpt['xyz'].to(dev).requires_grad_(True))
        self._features_dc = nn.Parameter(ckpt['features_dc'].to(dev).requires_grad_(True))
        self._features_rest = nn.Parameter(ckpt['features_rest'].to(dev).requires_grad_(True))
        self._opacity = nn.Parameter(ckpt['opacity'].to(dev).requires_grad_(True))
        self._scaling = nn.Parameter(ckpt['scaling'].to(dev).requires_grad_(True))
        self._rotation = nn.Parameter(ckpt['rotation'].to(dev).requires_grad_(True))
        self.active_sh_degree = ckpt.get('active_sh_degree', self.max_sh_degree)
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device=dev)
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device=dev)
        self.denom = torch.zeros((self._xyz.shape[0], 1), device=dev)


if __name__ == "__main__":
    print("GaussianModel v2 loaded.")
    print(f"SH degree 3 → {sh_degree_to_coeff_count(3)} coeffs per channel")
    # Quick sanity test for eval_sh
    if torch.cuda.is_available():
        sh = torch.randn(10, 16, 3).cuda()
        dirs = torch.randn(5, 10, 3).cuda()
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        # eval_sh expects (..., K, 3) and (..., 3)
        out = eval_sh(3, sh.unsqueeze(0).expand(5, -1, -1, -1), dirs)
        print(f"eval_sh test: input shape {sh.shape} + {dirs.shape} → output {out.shape}")
    else:
        print("CUDA not available, skipping eval_sh test")
