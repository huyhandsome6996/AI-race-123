"""
render.py — Novel View Synthesis tại các góc nhìn mục tiêu.

Cho 1 trained GaussianModel + danh sách target camera poses,
sinh ảnh RGB tại các pose đó.

3 chiến lược tạo target views:
1. interpolated: nội suy giữa các cặp camera train kế cận
2. grid: lưới đều trong không gian (XZ plane + height)
3. spiral: đường xoắn ốc quanh tâm cảnh (mô phỏng drone bay quanh BTS)
"""

from __future__ import annotations
import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent))
from data_loader import load_scene, Camera, camera_to_torch, SceneData
from gaussian_model import GaussianModel, GaussianModelConfig
from train import render, get_projection_matrix


# =====================================================================
# Quaternion interpolation (SLERP)
# =====================================================================

def quaternion_slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation giữa 2 quaternions."""
    dot = np.dot(q1, q2)
    if dot < 0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        return q1 + t * (q2 - q1)
    
    theta_0 = np.arccos(dot)
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    sin_theta_0 = np.sin(theta_0)
    
    s1 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s2 = sin_theta / sin_theta_0
    return s1 * q1 + s2 * q2


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (3,3) → quaternion (w,x,y,z)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


def quaternion_to_rotation(q: np.ndarray) -> np.ndarray:
    """Quaternion (w,x,y,z) → rotation matrix (3,3)."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),       2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x*x + y*y)],
    ])


# =====================================================================
# Target view generation strategies
# =====================================================================

def generate_interpolated_views(
    scene: SceneData, num_views: int = 30
) -> List[Camera]:
    """
    Tạo target views bằng cách nội suy giữa các cặp camera train kế cận.
    Phù hợp khi đề bài yêu cầu sinh ảnh tại "góc nhìn chưa từng chụp"
    nhưng gần các góc đã có (ví dụ: thêm khung hình giữa 2 frame drone).
    """
    if num_views >= len(scene.cameras) - 1:
        # Lấy tất cả cặp consecutive
        pairs = [(i, i+1) for i in range(len(scene.cameras) - 1)]
    else:
        # Sample đều
        total_pairs = len(scene.cameras) - 1
        step = max(1, total_pairs // num_views)
        pairs = [(i, i+1) for i in range(0, total_pairs, step)][:num_views]
    
    target_views = []
    for idx, (i, j) in enumerate(pairs):
        cam1 = scene.cameras[i]
        cam2 = scene.cameras[j]
        
        # Interpolate translation
        t_param = 0.5  # midpoint
        T_interp = (1 - t_param) * cam1.T + t_param * cam2.T
        
        # SLERP rotation
        q1 = rotation_to_quaternion(cam1.R)
        q2 = rotation_to_quaternion(cam2.R)
        q_interp = quaternion_slerp(q1, q2, t_param)
        R_interp = quaternion_to_rotation(q_interp)
        
        # Use cam1 intrinsics (cùng drone)
        target_views.append(Camera(
            uid=10_000 + idx,
            image_name=f"target_{idx:04d}.png",
            image_path="",
            width=cam1.width, height=cam1.height,
            fx=cam1.fx, fy=cam1.fy, cx=cam1.cx, cy=cam1.cy,
            distortion=cam1.distortion.copy(),
            R=R_interp.astype(np.float32),
            T=T_interp.astype(np.float32),
        ))
    
    return target_views


def generate_spiral_views(
    scene: SceneData, num_views: int = 30,
    num_loops: int = 2, height_range: Tuple[float, float] = (0.8, 1.2),
    radius_scale: float = 1.0,
) -> List[Camera]:
    """
    Tạo target views theo đường xoắn ốc quanh tâm cảnh.
    Mô phỏng drone bay quanh BTS tower với độ cao thay đổi.
    """
    cam_centers = np.array([cam.T for cam in scene.cameras])
    center = cam_centers.mean(axis=0)
    radius = np.linalg.norm(cam_centers - center, axis=1).mean() * radius_scale
    
    # Reference camera (lấy intrinsics)
    ref_cam = scene.cameras[0]
    
    target_views = []
    for i in range(num_views):
        t = i / num_views
        angle = t * num_loops * 2 * np.pi
        height = center[1] + (height_range[0] + 
                              (height_range[1] - height_range[0]) * 
                              np.sin(t * 2 * np.pi)) * radius * 0.3
        
        # Position trên spiral
        x = center[0] + radius * np.cos(angle)
        y = height
        z = center[2] + radius * np.sin(angle)
        
        # Look-at center
        pos = np.array([x, y, z])
        forward = (center - pos)
        forward = forward / np.linalg.norm(forward)
        up = np.array([0, 1, 0])
        right = np.cross(forward, up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        
        R = np.stack([right, up, -forward], axis=0).astype(np.float32)
        T = -R @ pos
        
        target_views.append(Camera(
            uid=20_000 + i,
            image_name=f"spiral_{i:04d}.png",
            image_path="",
            width=ref_cam.width, height=ref_cam.height,
            fx=ref_cam.fx, fy=ref_cam.fy, cx=ref_cam.cx, cy=ref_cam.cy,
            distortion=ref_cam.distortion.copy(),
            R=R, T=T.astype(np.float32),
        ))
    
    return target_views


def generate_grid_views(
    scene: SceneData, num_views: int = 30,
) -> List[Camera]:
    """
    Tạo target views trên lưới đều trong không gian XZ (top-down view)
    + các góc nhìn chéo. Phù hợp cho inspection BTS từ nhiều phía.
    """
    cam_centers = np.array([cam.T for cam in scene.cameras])
    bmin = cam_centers.min(axis=0)
    bmax = cam_centers.max(axis=0)
    
    # Lưới sqrt(N) x sqrt(N)
    grid_n = int(np.ceil(np.sqrt(num_views)))
    xs = np.linspace(bmin[0] - 0.5, bmax[0] + 0.5, grid_n)
    zs = np.linspace(bmin[2] - 0.5, bmax[2] + 0.5, grid_n)
    
    ref_cam = scene.cameras[0]
    center = cam_centers.mean(axis=0)
    
    target_views = []
    idx = 0
    for x in xs:
        for z in zs:
            if idx >= num_views:
                break
            # Height = average + offset
            y = float(np.mean([bmin[1], bmax[1]])) + 0.5
            pos = np.array([x, y, z], dtype=np.float32)
            
            forward = (center - pos)
            forward = forward / np.linalg.norm(forward)
            up = np.array([0, 1, 0], dtype=np.float32)
            right = np.cross(forward, up)
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)
            R = np.stack([right, up, -forward], axis=0).astype(np.float32)
            T = (-R @ pos).astype(np.float32)
            
            target_views.append(Camera(
                uid=30_000 + idx,
                image_name=f"grid_{idx:04d}.png",
                image_path="",
                width=ref_cam.width, height=ref_cam.height,
                fx=ref_cam.fx, fy=ref_cam.fy, cx=ref_cam.cx, cy=ref_cam.cy,
                distortion=ref_cam.distortion.copy(),
                R=R, T=T,
            ))
            idx += 1
    
    return target_views


# =====================================================================
# Render target views
# =====================================================================

def render_target_views(
    model: GaussianModel,
    target_views: List[Camera],
    output_dir: str,
    bg_color: Optional[Tensor] = None,
    save_depth: bool = True,
    save_metadata: bool = True,
) -> List[Dict]:
    """
    Render ảnh RGB tại các target views.
    
    Args:
        model: trained GaussianModel
        target_views: list of Camera objects
        output_dir: nơi lưu ảnh + metadata
        bg_color: (3,) background color tensor
        save_depth: render kèm depth map
        save_metadata: lưu poses.json với camera params
    
    Returns:
        List of dict chứa metadata mỗi view
    """
    os.makedirs(output_dir, exist_ok=True)
    if bg_color is None:
        bg_color = torch.zeros(3, device=model._device)

    pipe_opts = {'scale_modifier': 1.0, 'debug': False}
    metadata = []

    for i, view in enumerate(tqdm(target_views, desc="Rendering target views")):
        view_torch = camera_to_torch(view, model._device)

        with torch.no_grad():
            # FIX: render now returns 4 values (image, radii, screenspace_points, depth)
            rendered, radii, _, depth = render(
                view_torch, model, pipe_opts, bg_color,
                scaling_modifier=1.0,
            )
        
        # Save RGB
        img_np = (rendered.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        img_path = os.path.join(output_dir, view.image_name)
        Image.fromarray(img_np).save(img_path)
        
        # Save depth (optional)
        depth_path = None
        if save_depth and depth is not None:
            depth_np = depth.cpu().numpy()
            depth_norm = (depth_np - depth_np.min()) / max(depth_np.max() - depth_np.min(), 1e-6)
            depth_img = (depth_norm * 255).astype(np.uint8)
            depth_path = os.path.join(output_dir, 
                                       view.image_name.replace(".png", "_depth.png"))
            Image.fromarray(depth_img).save(depth_path)
        
        metadata.append({
            'view_id': view.uid,
            'image_name': view.image_name,
            'image_path': img_path,
            'depth_path': depth_path,
            'width': view.width,
            'height': view.height,
            'fx': view.fx, 'fy': view.fy,
            'cx': view.cx, 'cy': view.cy,
            'R': view.R.tolist(),
            'T': view.T.tolist(),
            'camera_to_world': view.camera_to_world.tolist(),
        })
    
    if save_metadata:
        meta_path = os.path.join(output_dir, "target_poses.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata: {meta_path}")
    
    return metadata


# =====================================================================
# CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Render novel views từ trained 3DGS")
    parser.add_argument("--model_path", required=True, help="Path to trained model .pt")
    parser.add_argument("--scene_dir", required=True, help="Scene directory (for intrinsics)")
    parser.add_argument("--output_dir", required=True, help="Output dir for rendered images")
    parser.add_argument("--num_views", type=int, default=30)
    parser.add_argument("--strategy", choices=["interpolated", "spiral", "grid"],
                        default="interpolated")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    
    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    # Load scene
    scene = load_scene(args.scene_dir,
                       image_scale=config['data']['image_scale'],
                       white_background=config['data']['white_background'])
    
    # Load model
    g_config = GaussianModelConfig(sh_degree=config['gaussian']['sh_degree'])
    model = GaussianModel(g_config)
    model.load(args.model_path)
    print(f"Loaded model with {model.get_xyz.shape[0]} Gaussians")
    
    # Generate target views
    if args.strategy == "interpolated":
        targets = generate_interpolated_views(scene, args.num_views)
    elif args.strategy == "spiral":
        targets = generate_spiral_views(scene, args.num_views)
    else:
        targets = generate_grid_views(scene, args.num_views)
    
    print(f"Generated {len(targets)} target views ({args.strategy})")
    
    # Render
    bg_color = torch.ones(3, device="cuda") if config['data']['white_background'] \
               else torch.zeros(3, device="cuda")
    
    render_target_views(model, targets, args.output_dir, bg_color,
                        save_depth=config['rendering']['output_depth'])
    
    print(f"\n✓ Rendered {len(targets)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
