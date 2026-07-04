"""
gaussian_model.py — Mô hình 3D Gaussian Splatting cho BTS Digital Twin.

Tham khảo: Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field
Rendering", SIGGRAPH 2023.

Mỗi Gaussian được biểu diễn bởi:
  - position (xyz)        : (3,)
  - rotation (quaternion) : (4,) — w,x,y,z (chỉnh sửa qua quaternion multiply)
  - scale (log scale)     : (3,) — log để đảm bảo positive
  - opacity (logit)       : (1,) — sigmoid để đảm bảo [0,1]
  - color (SH coeffs)     : (16,) cho SH degree 3 → 3 channels

Đào tạo bằng cách rasterize tất cả Gaussians lên mỗi target view,
so sánh với ground truth, backprop gradient qua differentiable rasterizer.
"""

from __future__ import annotations
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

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
    print("[WARN] diff_gaussian_rasterization chưa cài. "
          "Chỉ có thể train trên CPU với mock rasterizer.")


# =====================================================================
# SH utilities (Spherical Harmonics cho view-dependent color)
# =====================================================================

def sh_degree_to_coeff_count(degree: int) -> int:
    """SH degree 0→1, 1→4, 2→9, 3→16 coefficients per channel."""
    return (degree + 1) ** 2


def eval_sh(degree: int, sh_coeffs: Tensor, dirs: Tensor) -> Tensor:
    """
    Evaluate spherical harmonics.
    
    Args:
        degree: 0-3
        sh_coeffs: (N, C, K) — K coefficients per channel
        dirs: (M, N, 3) — view directions (normalized)
    
    Returns:
        (M, N, C) evaluated SH
    """
    # Implementation đơn giản cho degree 0 (constant color) + degree 1
    # Production code dùng implementation đầy đủ từ ref.
    C = sh_coeffs.shape[1]
    K = sh_coeffs.shape[2]
    M = dirs.shape[0]
    N = sh_coeffs.shape[0]
    
    result = torch.zeros(M, N, C, device=sh_coeffs.device)
    
    # Constant term (Y_0_0 = 0.282095)
    result = result + 0.282095 * sh_coeffs[:, :, 0].unsqueeze(0)  # (1,N,C)→(M,N,C)
    
    if degree >= 1 and K >= 4:
        # Linear terms
        # Y_1_-1 = 0.488603 * y, Y_1_0 = 0.488603 * z, Y_1_1 = 0.488603 * x
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]  # (M,N)
        result = result + 0.488603 * (
            sh_coeffs[:, :, 1].unsqueeze(0) * y.unsqueeze(-1) +
            sh_coeffs[:, :, 2].unsqueeze(0) * z.unsqueeze(-1) +
            sh_coeffs[:, :, 3].unsqueeze(0) * x.unsqueeze(-1)
        )
    
    if degree >= 2 and K >= 9:
        # Quadratic terms (simplified)
        x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        result = result + 0.488603 * sh_coeffs[:, :, 4].unsqueeze(0) * (x*y).unsqueeze(-1)
        # ... (xem ref đầy đủ)
    
    return result


def rgb_to_sh(rgb: Tensor) -> Tensor:
    """Convert RGB → SH constant term (inverse of 0.282095 * C0)."""
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def sh_to_rgb(sh_const: Tensor) -> Tensor:
    """Convert SH constant term → RGB."""
    C0 = 0.28209479177387814
    return sh_const * C0 + 0.5


# =====================================================================
# Inverse sigmoid (for opacity parameterization)
# =====================================================================

def inverse_sigmoid(x: Tensor) -> Tensor:
    return torch.log(x / (1 - x + 1e-8) + 1e-8)


# =====================================================================
# 3D Gaussian Model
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


class GaussianModel:
    """
    3D Gaussian Splatting model.
    
    Lưu trữ tất cả Gaussians dưới dạng nn.Parameter tensors:
      _xyz:       (N, 3)     — position
      _features:  (N, 3, K)  — SH coefficients (K = (degree+1)^2)
      _opacity:   (N, 1)     — opacity (logit)
      _scaling:   (N, 3)     — log scale
      _rotation:  (N, 4)     — quaternion (w,x,y,z)
    
    Plus:
      max_radii2D:    (N,)   — max screen-space radius (cho densification)
      xyz_gradient_accum: (N,) — accumulated gradient (cho adaptive density)
      denom:           (N,) — gradient denominator
    """
    
    def __init__(self, config: GaussianModelConfig):
        self.config = config
        self.active_sh_degree = 0
        self.max_sh_degree = config.sh_degree
        
        # Tensors (sẽ init trong create_from_pcd)
        self._xyz: Optional[Tensor] = None
        self._features_dc: Optional[Tensor] = None
        self._features_rest: Optional[Tensor] = None
        self._opacity: Optional[Tensor] = None
        self._scaling: Optional[Tensor] = None
        self._rotation: Optional[Tensor] = None
        
        # Adaptive density state
        self.max_radii2D: Optional[Tensor] = None
        self.xyz_gradient_accum: Optional[Tensor] = None
        self.denom: Optional[Tensor] = None
        
        # Optimizer
        self.optimizer: Optional[torch.optim.Adam] = None
        
        # Scheduler setup
        self.spatial_lr_scale = 1.0
    
    # ---------- Initialization ----------
    
    def create_from_pcd(self, pcd_xyz: np.ndarray, pcd_rgb: np.ndarray,
                        spatial_lr_scale: float = 1.0):
        """
        Khởi tạo Gaussians từ sparse point cloud của COLMAP.
        
        Args:
            pcd_xyz: (N, 3) positions
            pcd_rgb: (N, 3) colors uint8 [0,255]
            spatial_lr_scale: scale cho position learning rate
        """
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd_xyz), dtype=torch.float32).cuda()
        fused_color = torch.tensor(np.asarray(pcd_rgb) / 255.0, dtype=torch.float32).cuda()
        
        features = torch.zeros((fused_color.shape[0], 3, 
                                sh_degree_to_coeff_count(self.max_sh_degree)))
        features[:, :, 0] = rgb_to_sh(fused_color)
        features[:, 1:, :] = 0.0
        
        # Distances giữa các điểm (cho init scale)
        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd_xyz)).float().cuda()),
            0.0000001,
        )
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1.0  # identity quaternion
        
        opacities = inverse_sigmoid(
            torch.ones((fused_point_cloud.shape[0], 1), device="cuda") * 0.1
        )
        
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous()
                                          .requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous()
                                            .requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
    
    def create_random(self, num_gaussians: int = 100_000,
                      scene_bounds: Optional[np.ndarray] = None):
        """Khởi tạo ngẫu nhiên (fallback nếu không có sparse cloud)."""
        if scene_bounds is None:
            scene_bounds = np.array([[-5, -5, -5], [5, 5, 5]])
        
        bmin, bmax = scene_bounds[0], scene_bounds[1]
        xyz = torch.rand(num_gaussians, 3, device="cuda")
        xyz = xyz * torch.tensor(bmax - bmin, device="cuda") + \
              torch.tensor(bmin, device="cuda")
        
        rgb = torch.rand(num_gaussians, 3, device="cuda") * 0.5 + 0.25
        
        features = torch.zeros(num_gaussians, 3,
                                sh_degree_to_coeff_count(self.max_sh_degree), device="cuda")
        features[:, :, 0] = rgb_to_sh(rgb)
        
        scales = torch.log(torch.ones(num_gaussians, 3, device="cuda") * 
                           self.config.init_scale)
        rots = torch.zeros(num_gaussians, 4, device="cuda")
        rots[:, 0] = 1.0
        opacities = inverse_sigmoid(torch.ones(num_gaussians, 1, device="cuda") * 
                                     self.config.init_opacity)
        
        self._xyz = nn.Parameter(xyz)
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous())
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous())
        self._scaling = nn.Parameter(scales)
        self._rotation = nn.Parameter(rots)
        self._opacity = nn.Parameter(opacities)
        
        self.max_radii2D = torch.zeros(num_gaussians, device="cuda")
        self.xyz_gradient_accum = torch.zeros(num_gaussians, 1, device="cuda")
        self.denom = torch.zeros(num_gaussians, 1, device="cuda")
    
    # ---------- Training setup ----------
    
    def training_setup(self):
        """Khởi tạo Adam optimizer với learning rates khác nhau cho mỗi param."""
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
        """Exponential decay cho position learning rate."""
        if self.optimizer is None:
            return
        lr = self.xyz_scheduler_args['init_lr'] * \
             (self.xyz_scheduler_args['final_lr'] / 
              self.xyz_scheduler_args['init_lr']) ** (iteration / 
              self.xyz_scheduler_args['max_iter'])
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group["lr"] = lr
    
    def add_densification_stats(self, viewspace_point_tensor: Tensor,
                                 update_filter: Tensor):
        """Accumulate gradient cho adaptive density control."""
        self.xyz_gradient_accum[update_filter] += \
            torch.norm(viewspace_point_tensor.grad[:, update_filter], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
    
    # ---------- Densification ----------
    
    def densify_and_split(self, grads: Tensor, grad_threshold: float,
                          scene_extent: float):
        """
        Split Gaussians có gradient lớn (chi tiết cần nhiều Gaussians hơn).
        """
        grads = grads.flatten()
        selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > 
            self.config.percent_dense * scene_extent)
        
        stds = self.get_scaling[selected_pts_mask].repeat(2, 2)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self.get_rotation[selected_pts_mask]).repeat(2, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + \
                  self.get_xyz[selected_pts_mask].repeat(2, 1)
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(2, 1) / (0.8))
        new_rotation = self.get_rotation[selected_pts_mask].repeat(2, 1)
        
        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacities, new_scaling, new_rotation,
        )
    
    def densify_and_clone(self, grads: Tensor, grad_threshold: float,
                          scene_extent: float):
        """Clone Gaussians có gradient lớn nhưng scale nhỏ."""
        selected_pts_mask = torch.logical_and(
            torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False),
            torch.max(self.get_scaling, dim=1).values <= 
            self.config.percent_dense * scene_extent
        )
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
        """Clone + split + prune trong 1 step."""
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
        """Remove Gaussians theo mask."""
        prune_mask = ~valid_points_mask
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
    
    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest,
                               new_opacities, new_scaling, new_rotation):
        """Append new Gaussians vào model + reset optimizer state."""
        d_xyz = torch.zeros_like(new_xyz)
        d_features_dc = torch.zeros_like(new_features_dc)
        d_features_rest = torch.zeros_like(new_features_rest)
        d_opacities = torch.zeros_like(new_opacities)
        d_scaling = torch.zeros_like(new_scaling)
        d_rotation = torch.zeros_like(new_rotation)
        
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
        
        self.xyz_gradient_accum = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self._xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self._xyz.shape[0]), device="cuda")
    
    def reset_opacity(self):
        """Reset opacity về giá trị thấp để prune Gaussians không cần thiết."""
        opacities_new = inverse_sigmoid(
            torch.ones_like(self._opacity) * 0.01
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
    
    def replace_tensor_to_optimizer(self, tensor, name):
        """Helper: thay thế tensor + reset optimizer state cho nó."""
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = group["state"]
                stored_state[group["params"][0]] = {
                    "step": 0,
                    "exp_avg": torch.zeros_like(tensor),
                    "exp_avg_sq": torch.zeros_like(tensor),
                }
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
    
    # ---------- Properties (activate scale/opacity/rotation) ----------
    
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
    def get_opacity(self) -> Tensor:
        return torch.sigmoid(self._opacity)
    
    @property
    def get_features(self) -> Tensor:
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    # ---------- Save / Load ----------
    
    def save(self, path: str):
        """Lưu model dưới dạng .ply (chuẩn 3DGS)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # PLY export — xem implementation đầy đủ trong 3DGS reference
        torch.save({
            'xyz': self._xyz.cpu(),
            'features_dc': self._features_dc.cpu(),
            'features_rest': self._features_rest.cpu(),
            'opacity': self._opacity.cpu(),
            'scaling': self._scaling.cpu(),
            'rotation': self._rotation.cpu(),
            'active_sh_degree': self.active_sh_degree,
        }, path + '.pt')
    
    def load(self, path: str):
        """Load model từ .pt file."""
        ckpt = torch.load(path, map_location='cuda')
        self._xyz = nn.Parameter(ckpt['xyz'].cuda())
        self._features_dc = nn.Parameter(ckpt['features_dc'].cuda())
        self._features_rest = nn.Parameter(ckpt['features_rest'].cuda())
        self._opacity = nn.Parameter(ckpt['opacity'].cuda())
        self._scaling = nn.Parameter(ckpt['scaling'].cuda())
        self._rotation = nn.Parameter(ckpt['rotation'].cuda())
        self.active_sh_degree = ckpt['active_sh_degree']
        self.training_setup()


def build_rotation(q: Tensor) -> Tensor:
    """Quaternion (N,4) → rotation matrix (N,3,3)."""
    norm = torch.sqrt(q[..., 0] * q[..., 0] + q[..., 1] * q[..., 1] +
                       q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3])
    q = q / norm[..., None]
    R = torch.zeros((q.size(0), 3, 3), device=q.device)
    r = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def distCUDA2(points: Tensor) -> Tensor:
    """KNN distance (use simple KNN — production dùng simple_knn package)."""
    from scipy.spatial import cKDTree
    pts_np = points.detach().cpu().numpy()
    tree = cKDTree(pts_np)
    dists, _ = tree.query(pts_np, k=4)
    return torch.tensor(dists[:, 3], device=points.device, dtype=torch.float32)


if __name__ == "__main__":
    print("GaussianModel module loaded successfully")
    print(f"SH degree 3 → {sh_degree_to_coeff_count(3)} coeffs per channel")
