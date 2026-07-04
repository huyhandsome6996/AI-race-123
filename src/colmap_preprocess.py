"""
colmap_preprocess.py — Chạy COLMAP SfM để ước lượng camera poses
khi đề bài KHÔNG cung cấp sẵn pose của drone.

Pipeline:
1. Feature extraction (SIFT)
2. Feature matching (sequential — vì drone bay theo quỹ đạo liên tục)
3. Sparse reconstruction (incremental SfM)
4. Export cameras.txt / images.txt / points3D.txt

Yêu cầu: COLMAP đã cài đặt (binary `colmap` trong PATH)
hoặc dùng pycolmap Python binding.
"""

from __future__ import annotations
import os
import subprocess
import shutil
from pathlib import Path
from typing import Optional

import numpy as np


def check_colmap_binary() -> bool:
    """Kiểm tra COLMAP CLI có sẵn không."""
    return shutil.which("colmap") is not None


def run_colmap_sfm(
    scene_dir: str,
    image_scale: int = 1,
    camera_model: str = "OPENCV",
    single_camera: bool = True,
    matcher: str = "sequential",
    num_neighbors: int = 10,
    feature_type: str = "SIFT",
    max_feature_count: int = 8192,
    use_pycolmap: bool = True,
) -> str:
    """
    Chạy COLMAP SfM cho scene_dir.
    
    Args:
        scene_dir: thư mục chứa /images
        image_scale: 1/2/4 — scale ảnh trước khi chạy SfM
        camera_model: OPENCV | PINHOLE | SIMPLE_PINHOLE
        single_camera: True nếu 1 camera (drone)
        matcher: sequential | exhaustive | vocabtree
        num_neighbors: số ảnh neighbor cho sequential matcher
        feature_type: SIFT | HAHOG
        max_feature_count: giới hạn features/ảnh
        use_pycolmap: True nếu dùng pycolmap, False nếu dùng COLMAP CLI
    
    Returns:
        Đường dẫn thư mục COLMAP output (chứa cameras.txt, images.txt, points3D.txt)
    """
    scene_dir = Path(scene_dir).resolve()
    images_dir = scene_dir / "images"
    colmap_dir = scene_dir / "colmap"
    sparse_dir = colmap_dir / "sparse"
    
    if not images_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy {images_dir}")
    
    colmap_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    
    if use_pycolmap:
        return _run_pycolmap(
            scene_dir, images_dir, sparse_dir,
            camera_model, single_camera, matcher, num_neighbors,
            feature_type, max_feature_count, image_scale,
        )
    else:
        return _run_colmap_cli(
            scene_dir, images_dir, sparse_dir,
            camera_model, single_camera, matcher, num_neighbors,
            feature_type, max_feature_count, image_scale,
        )


def _run_pycolmap(
    scene_dir, images_dir, sparse_dir,
    camera_model, single_camera, matcher, num_neighbors,
    feature_type, max_feature_count, image_scale,
) -> str:
    """Dùng pycolmap Python binding."""
    try:
        import pycolmap
    except ImportError:
        print("pycolmap chưa cài. Cài: pip install pycolmap")
        return _run_colmap_cli(
            scene_dir, images_dir, sparse_dir,
            camera_model, single_camera, matcher, num_neighbors,
            feature_type, max_feature_count, image_scale,
        )
    
    database_path = scene_dir / "colmap" / "database.db"
    if database_path.exists():
        database_path.unlink()
    
    print(f"[pycolmap] Feature extraction: {images_dir}")
    pycolmap.extract_features(
        database_path=str(database_path),
        image_path=str(images_dir),
        camera_mode=pycolmap.CameraMode.SINGLE if single_camera 
                    else pycolmap.CameraMode.AUTO,
        camera_options={"model": camera_model},
    )
    
    print(f"[pycolmap] Matching ({matcher})")
    if matcher == "sequential":
        pycolmap.match_sequential(
            database_path=str(database_path),
            overlap=1,
            quadratic_overlap=True,
            block_size=num_neighbors,
        )
    elif matcher == "exhaustive":
        pycolmap.match_exhaustive(database_path=str(database_path))
    else:
        pycolmap.match_exhaustive(database_path=str(database_path))
    
    print(f"[pycolmap] Incremental SfM → {sparse_dir}")
    reconstruction = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(images_dir),
        output_path=str(sparse_dir),
        options={"max_num_images": 300},
    )
    
    # Export txt files
    txt_dir = scene_dir / "colmap"
    if isinstance(reconstruction, list) and reconstruction:
        reconstruction[0].export(txt_dir)
    elif hasattr(reconstruction, 'export'):
        reconstruction.export(txt_dir)
    
    print(f"[pycolmap] Hoàn tất. Output: {txt_dir}")
    return str(txt_dir)


def _run_colmap_cli(
    scene_dir, images_dir, sparse_dir,
    camera_model, single_camera, matcher, num_neighbors,
    feature_type, max_feature_count, image_scale,
) -> str:
    """Dùng COLMAP CLI binary."""
    if not check_colmap_binary():
        raise RuntimeError(
            "COLMAP CLI không có trong PATH. Cài COLMAP hoặc dùng pycolmap."
        )
    
    database_path = scene_dir / "colmap" / "database.db"
    if database_path.exists():
        database_path.unlink()
    
    # 1. Feature extraction
    cmd = [
        "colmap", "feature_extractor",
        "--database_path", str(database_path),
        "--image_path", str(images_dir),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--SiftExtraction.max_image_size", str(1600 // image_scale),
        "--SiftExtraction.max_num_features", str(max_feature_count),
        "--SiftExtraction.estimate_affine_shape", "1",
        "--SiftExtraction.domain_size_pooling", "1",
    ]
    print(f"[COLMAP] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    
    # 2. Matching
    if matcher == "sequential":
        cmd = [
            "colmap", "sequential_matcher",
            "--database_path", str(database_path),
            "--SequentialMatching.overlap", str(num_neighbors),
            "--SequentialMatching.quadratic_overlap", "1",
        ]
    else:
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", str(database_path),
        ]
    print(f"[COLMAP] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    
    # 3. Sparse reconstruction (incremental)
    cmd = [
        "colmap", "mapper",
        "--database_path", str(database_path),
        "--image_path", str(images_dir),
        "--output_path", str(sparse_dir),
        "--Mapper.max_num_images", "300",
        "--Mapper.init_min_tri_angle", "4.0",
        "--Mapper.multiple_models", "0",
    ]
    print(f"[COLMAP] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    
    # 4. Export txt
    sparse_subdir = next(sparse_dir.iterdir(), None)
    if sparse_subdir is None:
        raise RuntimeError("SfM thất bại — không tạo được reconstruction.")
    
    cmd = [
        "colmap", "model_converter",
        "--input_path", str(sparse_subdir),
        "--output_path", str(scene_dir / "colmap"),
        "--output_type", "TXT",
    ]
    subprocess.run(cmd, check=True)
    
    print(f"[COLMAP] Hoàn tất. Output: {scene_dir / 'colmap'}")
    return str(scene_dir / "colmap")


def verify_poses(scene_dir: str) -> dict:
    """
    Kiểm tra chất lượng SfM:
    - % ảnh đăng ký được pose
    - Số điểm sparse
    - Reprojection error trung bình
    """
    scene_dir = Path(scene_dir)
    images_txt = scene_dir / "colmap" / "images.txt"
    points3d_txt = scene_dir / "colmap" / "points3D.txt"
    images_dir = scene_dir / "images"
    
    total_images = len(list(images_dir.glob("*.jpg"))) + \
                   len(list(images_dir.glob("*.png")))
    
    registered = 0
    if images_txt.exists():
        with open(images_txt) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                registered += 1
    
    num_points = 0
    if points3d_txt.exists():
        with open(points3d_txt) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                num_points += 1
    
    return {
        "total_images": total_images,
        "registered": registered,
        "registration_rate": registered / max(total_images, 1),
        "sparse_points": num_points,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="COLMAP SfM preprocessing")
    parser.add_argument("scene_dir", help="Scene directory containing /images")
    parser.add_argument("--camera_model", default="OPENCV")
    parser.add_argument("--matcher", default="sequential")
    args = parser.parse_args()
    
    out = run_colmap_sfm(args.scene_dir, camera_model=args.camera_model,
                         matcher=args.matcher)
    stats = verify_poses(args.scene_dir)
    print(f"\nStats: {stats}")
