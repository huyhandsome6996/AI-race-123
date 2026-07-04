"""
train.py — Huấn luyện 3D Gaussian Splatting model cho BTS Digital Twin.

Pipeline training:
1. Load scene data (cameras + sparse points từ COLMAP)
2. Init GaussianModel từ sparse point cloud
3. Loop 30K iterations:
   a. Sample 1 random camera view
   b. Rasterize Gaussians → RGB image
   c. Loss = (1-λ) * L1 + λ * DSSIM (+ optional LPIPS)
   d. Backprop + Adam step
   e. Adaptive density control (clone/split/prune) mỗi 100 iters
4. Save checkpoint

Sản phẩm: trained GaussianModel có thể render bất kỳ view nào.
"""

from __future__ import annotations
import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

# Local imports
sys.path.append(str(Path(__file__).parent))
from data_loader import load_scene, camera_to_torch, load_image_rgb, SceneData
from gaussian_model import (
    GaussianModel, GaussianModelConfig, eval_sh, build_rotation,
)
import yaml

try:
    from diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
    _HAS_RASTERIZER = True
except ImportError:
    _HAS_RASTERIZER = False
    print("[WARN] diff_gaussian_rasterization not available - using mock rasterizer")


# =====================================================================
# Loss functions
# =====================================================================

def l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    return torch.abs(pred - target).mean()


def ssim_loss(pred: Tensor, target: Tensor, window_size: int = 11,
              size_average: bool = True) -> Tensor:
    """
    SSIM loss (simplified version). Production dùng implementation đầy đủ
    từ 3DGS reference (gaussian_splatting/utils/loss_utils.py).
    """
    C = pred.shape[0]
    mu_x = F.avg_pool2d(pred, window_size, 1, window_size // 2)
    mu_y = F.avg_pool2d(target, window_size, 1, window_size // 2)
    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y
    
    sigma_x_sq = F.avg_pool2d(pred * pred, window_size, 1, window_size // 2) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target * target, window_size, 1, window_size // 2) - mu_y_sq
    sigma_xy = F.avg_pool2d(pred * target, window_size, 1, window_size // 2) - mu_xy
    
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    
    if size_average:
        return 1.0 - ssim_map.mean()
    else:
        return 1.0 - ssim_map.mean(1).mean(1).mean(1)


# =====================================================================
# Rasterization wrapper
# =====================================================================

def render(viewpoint_camera: dict, pc: GaussianModel, pipe_opts: dict,
           bg_color: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Render 1 view từ GaussianModel.
    
    Returns:
        image: (3, H, W) — RGB
        depth: (H, W)
        viewspace_points: tensor cho gradient tracking
    """
    # Compute screen-space radius
    means2D = pc.get_xyz @ viewpoint_camera['R'].T + viewpoint_camera['T']
    
    # View direction (cho SH evaluation)
    # dirs = (means2D / norm(means2D))
    
    # SH features → RGB
    shs_view = pc.get_features.transpose(1, 2).view(-1, 3, 
                                                     (pc.max_sh_degree + 1) ** 2)
    # Simplified: use DC term only (degree 0)
    color = pc._features_dc.squeeze(-1)  # (N, 3)
    if pc.active_sh_degree > 0:
        # Add higher-order SH terms based on view direction
        pass
    
    # Build rasterization settings
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype,
                                           requires_grad=True) + 0
    try:
        screenspace_points.retain_grad()
    except Exception:
        pass
    
    if _HAS_RASTERIZER:
        raster_settings = GaussianRasterizationSettings(
            image_height=viewpoint_camera['height'],
            image_width=viewpoint_camera['width'],
            tanfovx_y=viewpoint_camera['height'] / (2 * viewpoint_camera['fy']),
            tanfovx_x=viewpoint_camera['width'] / (2 * viewpoint_camera['fx']),
            bg=bg_color,
            scale_modifier=pipe_opts.get('scale_modifier', 1.0),
            viewmatrix=viewpoint_camera['world_to_camera'],
            projmatrix=(viewpoint_camera['world_to_camera'] @ 
                        get_projection_matrix(viewpoint_camera)).cpu().numpy(),
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera['camera_to_world'][:3, 3],
            prefiltered=False,
            debug=False,
        )
        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        
        rendered_image, radii = rasterizer(
            means3D=pc.get_xyz,
            means2D=screenspace_points,
            shs=shs_view,
            colors_precomp=None,
            opacities=pc.get_opacity,
            scales=pc.get_scaling,
            rotations=pc.get_rotation,
            cov3D_precomp=None,
        )
        rendered_depth = None  # depth cần special rasterizer flag
    else:
        # Mock rasterizer — returns random image (for code testing)
        rendered_image = torch.rand(3, viewpoint_camera['height'],
                                     viewpoint_camera['width'], device="cuda")
        radii = torch.ones(pc.get_xyz.shape[0], device="cuda")
        rendered_depth = torch.zeros(viewpoint_camera['height'],
                                      viewpoint_camera['width'], device="cuda")
    
    return rendered_image, rendered_depth, screenspace_points


def get_projection_matrix(camera: dict, zfar: float = 100.0,
                          znear: float = 0.01) -> Tensor:
    """Compute perspective projection matrix từ camera intrinsics."""
    fx, fy = camera['fx'], camera['fy']
    cx, cy = camera['cx'], camera['cy']
    W, H = camera['width'], camera['height']
    
    P = torch.zeros((4, 4), device=fx.device)
    P[0, 0] = 2 * fx / W
    P[1, 1] = 2 * fy / H
    P[0, 2] = 2 * cx / W - 1
    P[1, 2] = 2 * cy / H - 1
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1
    return P


# =====================================================================
# Training loop
# =====================================================================

def train(config: dict, scene_dir: str, output_dir: str):
    """
    Train GaussianModel trên scene_dir.
    
    Args:
        config: dict từ YAML
        scene_dir: scene directory
        output_dir: nơi lưu checkpoints + logs
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load data
    print(f"[1/5] Loading scene: {scene_dir}")
    scene = load_scene(
        scene_dir,
        image_scale=config['data']['image_scale'],
        white_background=config['data']['white_background'],
    )
    print(f"  → {scene.num_images} cameras loaded")
    
    scene.split_train_eval(eval_ratio=config['data']['eval_split'])
    print(f"  → Train: {len(scene.train_ids)}, Eval: {len(scene.eval_ids)}")
    
    # 2. Init model
    print(f"[2/5] Initializing GaussianModel")
    g_config = GaussianModelConfig(
        sh_degree=config['gaussian']['sh_degree'],
        max_gaussians=config['gaussian']['max_gaussians'],
        init_opacity=config['gaussian']['init_opacity'],
        init_scale=config['gaussian']['init_scale'],
        density_state_iter=config['gaussian']['density_state_iter'],
        prune_opacity_threshold=config['gaussian']['prune_opacity_threshold'],
        clone_grad_threshold=config['gaussian']['clone_grad_threshold'],
        split_grad_threshold=config['gaussian']['split_grad_threshold'],
        densify_from_iter=config['gaussian']['densify_from_iter'],
        densify_until_iter=config['gaussian']['densify_until_iter'],
        densification_interval=config['gaussian']['densification_interval'],
        percent_dense=config['training']['percent_dense'],
        lr_position=config['gaussian']['lr_position'],
        lr_position_final=config['gaussian']['lr_position_final'],
        lr_feature=config['gaussian']['lr_feature'],
        lr_opacity=config['gaussian']['lr_opacity'],
        lr_scaling=config['gaussian']['lr_scaling'],
        lr_rotation=config['gaussian']['lr_rotation'],
    )
    
    model = GaussianModel(g_config)
    
    if scene.sparse_points is not None:
        # Spatial LR scale = average camera distance to scene center
        cam_centers = np.array([cam.T for cam in scene.cameras])
        spatial_scale = float(np.linalg.norm(cam_centers - cam_centers.mean(axis=0),
                                              axis=1).mean())
        spatial_scale = max(spatial_scale, 0.1)
        model.create_from_pcd(scene.sparse_points, scene.sparse_colors, spatial_scale)
        print(f"  → Init from SfM cloud ({len(scene.sparse_points)} points, "
              f"spatial_lr_scale={spatial_scale:.3f})")
    else:
        model.create_random(num_gaussians=100_000, scene_bounds=scene.scene_bounds)
        spatial_scale = 1.0
        print(f"  → Init random (100K Gaussians)")
    
    model.training_setup()
    
    # 3. Compute scene extent (cho densification threshold)
    cam_distances = []
    cam_centers = np.array([cam.T for cam in scene.cameras])
    for i in range(len(scene.cameras)):
        distances = np.linalg.norm(cam_centers[i] - cam_centers, axis=1)
        cam_distances.append(np.sort(distances)[1:5].mean())
    scene_extent = float(np.median(cam_distances)) if cam_distances else 1.0
    print(f"  → Scene extent: {scene_extent:.3f}")
    
    # 4. BG color
    bg_color = torch.ones(3, device="cuda") if config['data']['white_background'] \
               else torch.zeros(3, device="cuda")
    
    # 5. Training loop
    print(f"[3/5] Training {config['training']['iterations']} iterations...")
    iterations = config['training']['iterations']
    pipe_opts = {'scale_modifier': config['gaussian']['scale_modifier']}
    
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(1, iterations + 1), desc="Training")
    
    # Camera list trên device
    train_cameras_torch = [
        camera_to_torch(scene.cameras[i], torch.device("cuda"))
        for i in scene.train_ids
    ]
    
    training_stats = {'iter': [], 'loss': [], 'num_gaussians': []}
    
    for iteration in range(1, iterations + 1):
        model.update_learning_rate(iteration)
        
        # Every 1000 iters, increase SH degree (warmup)
        if iteration % 1000 == 0:
            model.active_sh_degree = min(model.active_sh_degree + 1,
                                         model.max_sh_degree)
        
        # Pick random training view
        cam_idx = np.random.randint(0, len(train_cameras_torch))
        viewpoint = train_cameras_torch[cam_idx]
        
        # Load GT image
        gt_image = torch.tensor(load_image_rgb(
            scene.cameras[scene.train_ids[cam_idx]].image_path,
            config['data']['white_background']
        ), device="cuda").permute(2, 0, 1)  # (3, H, W)
        
        # Render
        rendered_image, _, screenspace_points = render(
            viewpoint, model, pipe_opts, bg_color
        )
        
        # Loss
        Ll1 = l1_loss(rendered_image, gt_image)
        loss = (1 - config['training']['lambda_dssim']) * Ll1 + \
               config['training']['lambda_dssim'] * ssim_loss(rendered_image, gt_image)
        
        loss.backward()
        
        # Track gradient
        with torch.no_grad():
            if iteration > 0:
                if screenspace_points.grad is not None:
                    model.add_densification_stats(screenspace_points, 
                                                   torch.ones_like(model.get_xyz[:, 0], dtype=torch.bool))
        
        # Optimizer step
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        
        # Adaptive density control
        if iteration < config['gaussian']['densify_until_iter']:
            if iteration > config['gaussian']['densify_from_iter'] and \
               iteration % config['gaussian']['densification_interval'] == 0:
                max_screen_size = 20  # heuristic
                model.densify_and_prune(
                    max_grad=config['gaussian']['clone_grad_threshold'],
                    min_opacity=config['gaussian']['prune_opacity_threshold'],
                    extent=scene_extent,
                    max_screen_size=max_screen_size,
                )
            
            if iteration == config['gaussian']['density_state_iter']:
                model.reset_opacity()
        
        # Logging
        if iteration % 100 == 0:
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            num_gaussians = model.get_xyz.shape[0]
            progress_bar.set_postfix({
                "Loss": f"{ema_loss_for_log:.5f}",
                "N": f"{num_gaussians}",
            })
            training_stats['iter'].append(iteration)
            training_stats['loss'].append(ema_loss_for_log)
            training_stats['num_gaussians'].append(num_gaussians)
        
        # Checkpoint
        if iteration in config['training']['save_iterations']:
            ckpt_path = os.path.join(output_dir, f"checkpoint_{iteration}.pt")
            model.save(ckpt_path)
            print(f"\n  Saved checkpoint: {ckpt_path}")
        
        progress_bar.update(1)
    
    progress_bar.close()
    
    # Save final
    final_path = os.path.join(output_dir, "model_final.pt")
    model.save(final_path)
    print(f"[4/5] Saved final model: {final_path}")
    
    # Save training stats
    stats_path = os.path.join(output_dir, "training_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(training_stats, f, indent=2)
    
    # 6. Eval
    print(f"[5/5] Running evaluation...")
    from metrics import evaluate_model
    eval_results = evaluate_model(
        model=model,
        scene=scene,
        eval_ids=scene.eval_ids,
        bg_color=bg_color,
    )
    print(f"\n  PSNR: {eval_results['psnr_mean']:.2f} dB")
    print(f"  SSIM: {eval_results['ssim_mean']:.4f}")
    print(f"  LPIPS: {eval_results['lpips_mean']:.4f}")
    
    eval_path = os.path.join(output_dir, "eval_results.json")
    with open(eval_path, 'w') as f:
        json.dump(eval_results, f, indent=2)
    
    print(f"\n✓ Training complete. Output: {output_dir}")
    return model, eval_results


# =====================================================================
# CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Train 3DGS model cho BTS Digital Twin")
    parser.add_argument("--config", default="configs/default.yaml",
                        help="Path to config YAML")
    parser.add_argument("--scene_dir", required=True,
                        help="Scene directory containing /images + COLMAP")
    parser.add_argument("--output_dir", default="results/exp1",
                        help="Output directory for checkpoints + logs")
    args = parser.parse_args()
    
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    # Seed
    torch.manual_seed(config['experiment']['seed'])
    np.random.seed(config['experiment']['seed'])
    
    train(config, args.scene_dir, args.output_dir)


if __name__ == "__main__":
    main()
