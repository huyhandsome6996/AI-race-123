"""
data_loader.py — Tải dữ liệu drone imagery và camera poses cho BTS scene.

Hỗ trợ 2 chế độ:
1. Đề bài CUNG CẤP sẵn camera params (intrinsics + extrinsics) → load trực tiếp
2. Chỉ có ảnh RGB → cần chạy COLMAP SfM để ước lượng pose

Format dữ liệu giả định (theo đề bài: 100-300 ảnh + camera params):
    scene_dir/
        images/
            0001.jpg
            0002.jpg
            ...
        cameras.txt        # COLMAP cameras.txt (intrinsics)
        images.txt         # COLMAP images.txt (extrinsics)
        points3D.txt       # COLMAP points3D.txt (sparse cloud, optional)
"""

from __future__ import annotations
import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import torch
from PIL import Image
import cv2


@dataclass
class Camera:
    """Đại diện cho 1 camera view trong scene."""
    uid: int
    image_name: str
    image_path: str
    
    # Intrinsics
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(5))
    
    # Extrinsics (world-to-camera)
    R: np.ndarray = field(default_factory=lambda: np.eye(3))   # (3,3)
    T: np.ndarray = field(default_factory=lambda: np.zeros(3)) # (3,)
    
    # Optional: Sparse point cloud visibility
    point_indices: Optional[np.ndarray] = None
    
    @property
    def world_to_camera(self) -> np.ndarray:
        """Ma trận 4x4 world-to-camera."""
        Rt = np.eye(4)
        Rt[:3, :3] = self.R
        Rt[:3, 3] = self.T
        return Rt
    
    @property
    def camera_to_world(self) -> np.ndarray:
        """Ma trận 4x4 camera-to-world (pose)."""
        c2w = np.linalg.inv(self.world_to_camera)
        return c2w
    
    @property
    def focal(self) -> Tuple[float, float]:
        return (self.fx, self.fy)


@dataclass
class SceneData:
    """Toàn bộ dữ liệu 1 scene BTS."""
    cameras: List[Camera]
    num_images: int
    sparse_points: Optional[np.ndarray] = None       # (N, 3)
    sparse_colors: Optional[np.ndarray] = None       # (N, 3) uint8
    scene_bounds: Optional[np.ndarray] = None        # (2, 3) min/max
    train_ids: Optional[np.ndarray] = None
    eval_ids: Optional[np.ndarray] = None
    
    def split_train_eval(self, eval_ratio: float = 0.1, seed: int = 42):
        """Chia train/eval đảm bảo spatial coverage."""
        rng = np.random.default_rng(seed)
        n = len(self.cameras)
        n_eval = max(1, int(n * eval_ratio))
        
        # Stratified sampling theo vị trí camera (XZ plane)
        positions = np.array([cam.T for cam in self.cameras])
        # Chia thành bins theo góc nhìn từ tâm cảnh
        center = positions.mean(axis=0)
        angles = np.arctan2(positions[:, 2] - center[2],
                            positions[:, 0] - center[0])
        sort_idx = np.argsort(angles)
        
        eval_mask = np.zeros(n, dtype=bool)
        step = max(1, n // n_eval)
        for i in range(0, n, step):
            if eval_mask.sum() >= n_eval:
                break
            eval_mask[sort_idx[i]] = True
        
        self.train_ids = np.where(~eval_mask)[0]
        self.eval_ids = np.where(eval_mask)[0]
        return self.train_ids, self.eval_ids


# =====================================================================
# Parsers cho COLMAP format
# =====================================================================

def parse_colmap_cameras(path: str) -> Dict[int, dict]:
    """
    Parse COLMAP cameras.txt:
        # CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
        1 OPENCV 1920 1080 1000 1000 960 540 -0.1 0.01 0 0
    """
    cameras = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            width, height = int(parts[2]), int(parts[3])
            params = list(map(float, parts[4:]))
            
            if model == 'OPENCV':
                fx, fy, cx, cy = params[:4]
                distortion = np.array(params[4:] + [0.0])  # k1,k2,p1,p2 + 0
            elif model == 'PINHOLE':
                fx, fy, cx, cy = params[:4]
                distortion = np.zeros(5)
            elif model == 'SIMPLE_PINHOLE':
                f, cx, cy = params[:3]
                fx = fy = f
                distortion = np.zeros(5)
            else:
                # Fallback cho các model khác
                fx = fy = params[0] if params else 1000.0
                cx, cy = width / 2, height / 2
                distortion = np.zeros(5)
            
            cameras[cam_id] = {
                'width': width, 'height': height,
                'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
                'distortion': distortion, 'model': model,
            }
    return cameras


def parse_colmap_images(path: str) -> Dict[int, dict]:
    """
    Parse COLMAP images.txt:
        # IMAGE_ID, QW QX QY QZ, TX TY TZ, CAMERA_ID, NAME
        1 0.7 0 0 0.7 1.0 0 0 1 0001.jpg
        POINTS2D[] as x y point3d_id (next line)
    """
    images = {}
    with open(path, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        img_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        cam_id = int(parts[8])
        name = parts[9] if len(parts) > 9 else f"{img_id:04d}.jpg"
        
        # Skip points2D line
        if i < len(lines):
            i += 1
        
        # Quaternion to rotation matrix
        R = quaternion_to_rotation(qw, qx, qy, qz)
        T = np.array([tx, ty, tz])
        
        images[img_id] = {
            'qw': qw, 'qx': qx, 'qy': qy, 'qz': qz,
            'R': R, 'T': T, 'camera_id': cam_id, 'name': name,
        }
    return images


def parse_colmap_points3d(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse COLMAP points3D.txt:
        # POINT3D_ID, X Y Z, R G B, ERROR, TRACK[]
        1 1.0 2.0 3.0 128 200 100 0.5 1 100 200 150 2 ...
    Returns: positions (N,3), colors (N,3) uint8
    """
    if not os.path.exists(path):
        return None, None
    points, colors = [], []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            x, y, z = map(float, parts[1:4])
            r, g, b = map(int, parts[4:7])
            points.append([x, y, z])
            colors.append([r, g, b])
    if not points:
        return None, None
    return np.array(points, dtype=np.float32), np.array(colors, dtype=np.uint8)


def quaternion_to_rotation(qw, qx, qy, qz) -> np.ndarray:
    """Quaternion (w,x,y,z) → rotation matrix (3,3)."""
    R = np.array([
        [1 - 2*(qy*qy + qz*qz),   2*(qx*qy - qz*qw),       2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),       1 - 2*(qx*qx + qz*qz),   2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),       2*(qy*qz + qx*qw),       1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)
    return R


# =====================================================================
# Main loader
# =====================================================================

def load_scene(scene_dir: str, image_scale: int = 1, 
               white_background: bool = False,
               max_images: Optional[int] = None,
               undistort: bool = False) -> SceneData:
    """
    Load toàn bộ scene BTS từ thư mục.
    
    Args:
        scene_dir: đường dẫn scene (chứa images/, cameras.txt, images.txt)
        image_scale: 1=original, 2=half, 4=quarter (giảm memory)
        white_background: True nếu muốn nền trắng (RGB=255)
        max_images: nếu set và số ảnh > max, sample đều max ảnh (default None)
        undistort: nếu True và distortion != 0, undistort ảnh khi load
    
    Returns:
        SceneData object chứa list[Camera] + sparse points
    """
    scene_dir = Path(scene_dir)
    images_dir = scene_dir / "images"
    
    # Detect format: COLMAP txt (root or colmap/ subdir) hoặc JSON custom
    cameras_txt = scene_dir / "cameras.txt"
    images_txt = scene_dir / "images.txt"
    points3d_txt = scene_dir / "points3D.txt"
    
    # Fallback: check colmap/ subdir
    if not (cameras_txt.exists() and images_txt.exists()):
        cameras_txt = scene_dir / "colmap" / "cameras.txt"
        images_txt = scene_dir / "colmap" / "images.txt"
        points3d_txt = scene_dir / "colmap" / "points3D.txt"
    
    if cameras_txt.exists() and images_txt.exists():
        cameras_dict = parse_colmap_cameras(str(cameras_txt))
        images_dict = parse_colmap_images(str(images_txt))
        sparse_points, sparse_colors = parse_colmap_points3d(str(points3d_txt))
    else:
        raise FileNotFoundError(
            f"Không tìm thấy cameras.txt/images.txt trong {scene_dir} "
            f"(đã check cả colmap/ subdir). "
            f"Chạy COLMAP SfM trước (xem colmap_preprocess.py)."
        )
    
    # Build Camera objects
    cameras = []
    for img_id, img_info in sorted(images_dict.items()):
        cam_info = cameras_dict.get(img_info['camera_id'])
        if cam_info is None:
            continue
        
        img_path = images_dir / img_info['name']
        if not img_path.exists():
            # Thử tìm theo ID
            img_path = images_dir / f"{img_id:04d}.jpg"
            if not img_path.exists():
                # Try .png
                img_path = images_dir / f"{img_id:04d}.png"
                if not img_path.exists():
                    continue
        
        # Scale intrinsics theo image_scale
        scale = 1.0 / image_scale
        cam = Camera(
            uid=img_id,
            image_name=img_info['name'],
            image_path=str(img_path),
            width=int(cam_info['width'] * scale),
            height=int(cam_info['height'] * scale),
            fx=cam_info['fx'] * scale,
            fy=cam_info['fy'] * scale,
            cx=cam_info['cx'] * scale,
            cy=cam_info['cy'] * scale,
            distortion=cam_info['distortion'],
            R=img_info['R'].astype(np.float32),
            T=img_info['T'].astype(np.float32),
        )
        cameras.append(cam)
    
    if not cameras:
        raise RuntimeError("Không load được camera nào. Kiểm tra format dữ liệu.")
    
    # max_images: nếu số ảnh > max_images, sample đều để giảm về max
    if max_images is not None and len(cameras) > max_images:
        print(f"  → max_images={max_images}: sampling {max_images}/{len(cameras)} (even spacing)")
        idx = np.linspace(0, len(cameras) - 1, max_images).astype(int)
        cameras = [cameras[i] for i in idx]
    
    # Compute scene bounds từ sparse cloud hoặc camera positions
    if sparse_points is not None:
        scene_bounds = np.stack([sparse_points.min(axis=0),
                                  sparse_points.max(axis=0)])
    else:
        cam_positions = np.array([cam.T for cam in cameras])
        scene_bounds = np.stack([cam_positions.min(axis=0) - 1.0,
                                  cam_positions.max(axis=0) + 1.0])
    
    return SceneData(
        cameras=cameras,
        num_images=len(cameras),
        sparse_points=sparse_points,
        sparse_colors=sparse_colors,
        scene_bounds=scene_bounds,
    )


def load_image_rgb(path: str, white_background: bool = False,
                    undistort: bool = False,
                    cam: Optional[Camera] = None) -> np.ndarray:
    """Load ảnh RGB, optional undistort + convert to float32 [0,1]."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        # Fallback PIL
        img = np.array(Image.open(path).convert('RGB'))
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Undistort if requested and Camera provided
    if undistort and cam is not None and np.any(cam.distortion != 0):
        K = np.array([
            [cam.fx, 0, cam.cx],
            [0, cam.fy, cam.cy],
            [0, 0, 1],
        ], dtype=np.float64)
        dist = cam.distortion[:5].astype(np.float64)
        img = cv2.undistort(img, K, dist)
    
    if white_background:
        # Convert alpha → white nếu có
        pass
    
    return img.astype(np.float32) / 255.0


def camera_to_torch(cam: Camera, device: torch.device) -> dict:
    """Convert Camera object sang dict tensors cho PyTorch training."""
    return {
        'uid': cam.uid,
        'image_name': cam.image_name,
        'width': cam.width,
        'height': cam.height,
        'fx': torch.tensor(cam.fx, dtype=torch.float32, device=device),
        'fy': torch.tensor(cam.fy, dtype=torch.float32, device=device),
        'cx': torch.tensor(cam.cx, dtype=torch.float32, device=device),
        'cy': torch.tensor(cam.cy, dtype=torch.float32, device=device),
        'R': torch.tensor(cam.R, dtype=torch.float32, device=device),
        'T': torch.tensor(cam.T, dtype=torch.float32, device=device),
        'world_to_camera': torch.tensor(cam.world_to_camera, dtype=torch.float32, device=device),
        'camera_to_world': torch.tensor(cam.camera_to_world, dtype=torch.float32, device=device),
    }


if __name__ == "__main__":
    # Smoke test
    import sys
    if len(sys.argv) < 2:
        print("Usage: python data_loader.py <scene_dir>")
        sys.exit(1)
    scene = load_scene(sys.argv[1])
    print(f"Loaded scene: {scene.num_images} cameras")
    print(f"Sparse points: {scene.sparse_points.shape if scene.sparse_points is not None else 'None'}")
    print(f"Scene bounds: {scene.scene_bounds}")
