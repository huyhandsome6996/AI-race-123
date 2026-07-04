"""
test_pipeline.py — Smoke tests for BTS Digital Twin pipeline.

Covers:
  - data_loader: load_scene, parse COLMAP, Camera class
  - gaussian_model: init, forward, densify, save/load PLY
  - render: 3 target view strategies (interpolated/spiral/grid)
  - metrics: PSNR, SSIM computation
  - train: render() function signature

Run: pytest tests/test_pipeline.py -v
"""

import sys
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import pytest

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_loader import (
    Camera, SceneData, parse_colmap_cameras, parse_colmap_images,
    parse_colmap_points3d, quaternion_to_rotation, camera_to_torch,
    load_image_rgb,
)
from gaussian_model import (
    GaussianModel, GaussianModelConfig, eval_sh, sh_degree_to_coeff_count,
    inverse_sigmoid, build_rotation, save_ply, load_ply,
    rgb_to_sh, sh_to_rgb, C0, C1, C2, C3,
)
from metrics import compute_psnr, compute_ssim


# =====================================================================
# Fixture: temporary directory with mock COLMAP data
# =====================================================================

@pytest.fixture
def mock_scene_dir(tmp_path):
    """Create a minimal scene directory with COLMAP-format files."""
    scene = tmp_path / "scene_001"
    scene.mkdir()
    images_dir = scene / "images"
    images_dir.mkdir()
    
    # Create 5 mock RGB images (200x200)
    from PIL import Image
    for i in range(5):
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        Image.fromarray(img).save(images_dir / f"{i:04d}.jpg")
    
    # COLMAP cameras.txt (1 camera, OPENCV model)
    cameras_txt = scene / "cameras.txt"
    cameras_txt.write_text(
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        "1 OPENCV 200 200 150 150 100 100 0 0 0 0\n"
    )
    
    # COLMAP images.txt (5 images with quaternions + translations)
    images_txt = scene / "images.txt"
    lines = ["# IMAGE_ID, QW QX QY QZ, TX TY TZ, CAMERA_ID, NAME\n"]
    for i in range(5):
        # Identity quaternion (w=1, x=y=z=0)
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        # Place cameras in arc around origin
        angle = i * (2 * np.pi / 5)
        tx = 3.0 * np.cos(angle)
        ty = 0.0
        tz = 3.0 * np.sin(angle)
        lines.append(
            f"{i+1} {qw} {qx} {qy} {qz} {tx:.6f} {ty:.6f} {tz:.6f} 1 {i:04d}.jpg\n"
        )
        lines.append("# POINTS2D[]\n")
    images_txt.write_text("".join(lines))
    
    # COLMAP points3D.txt (10 sparse points)
    points3d_txt = scene / "points3D.txt"
    plines = ["# POINT3D_ID, X Y Z, R G B, ERROR, TRACK[]\n"]
    for i in range(10):
        x = np.random.uniform(-1, 1)
        y = np.random.uniform(-1, 1)
        z = np.random.uniform(-1, 1)
        r, g, b = np.random.randint(0, 255, 3)
        plines.append(f"{i+1} {x:.4f} {y:.4f} {z:.4f} {r} {g} {b} 0.5\n")
    points3d_txt.write_text("".join(plines))
    
    return str(scene)


# =====================================================================
# data_loader tests
# =====================================================================

class TestDataLoader:
    def test_parse_colmap_cameras(self, mock_scene_dir):
        cams = parse_colmap_cameras(os.path.join(mock_scene_dir, "cameras.txt"))
        assert 1 in cams
        assert cams[1]['model'] == 'OPENCV'
        assert cams[1]['width'] == 200
        assert cams[1]['height'] == 200
        assert cams[1]['fx'] == 150
        assert cams[1]['fy'] == 150
    
    def test_parse_colmap_images(self, mock_scene_dir):
        imgs = parse_colmap_images(os.path.join(mock_scene_dir, "images.txt"))
        assert len(imgs) == 5
        assert 1 in imgs
        assert imgs[1]['name'] == '0000.jpg'
        assert imgs[1]['qw'] == 1.0  # identity quaternion
    
    def test_parse_colmap_points3d(self, mock_scene_dir):
        pts, colors = parse_colmap_points3d(os.path.join(mock_scene_dir, "points3D.txt"))
        assert pts is not None
        assert pts.shape == (10, 3)
        assert colors.shape == (10, 3)
    
    def test_quaternion_to_rotation_identity(self):
        R = quaternion_to_rotation(1.0, 0.0, 0.0, 0.0)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-6)
    
    def test_quaternion_to_rotation_90z(self):
        # 90 deg rotation around Z
        import math
        c, s = math.cos(math.pi/4), math.sin(math.pi/4)
        R = quaternion_to_rotation(c, 0, 0, s)
        expected = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1],
        ], dtype=np.float64)
        np.testing.assert_allclose(R, expected, atol=1e-6)
    
    def test_camera_world_to_camera(self):
        cam = Camera(
            uid=1, image_name='t', image_path='',
            width=100, height=100, fx=50, fy=50, cx=50, cy=50,
            R=np.eye(3, dtype=np.float32),
            T=np.array([1, 2, 3], dtype=np.float32),
        )
        Rt = cam.world_to_camera
        assert Rt.shape == (4, 4)
        np.testing.assert_allclose(Rt[:3, 3], [1, 2, 3])
        np.testing.assert_allclose(Rt[:3, :3], np.eye(3))
    
    def test_camera_to_torch(self):
        cam = Camera(
            uid=1, image_name='t', image_path='',
            width=100, height=100, fx=50, fy=50, cx=50, cy=50,
            R=np.eye(3, dtype=np.float32),
            T=np.array([0, 0, 5], dtype=np.float32),
        )
        d = camera_to_torch(cam, torch.device('cpu'))
        assert d['width'] == 100
        assert d['height'] == 100
        assert isinstance(d['R'], torch.Tensor)
        assert d['R'].shape == (3, 3)
    
    def test_load_image_rgb(self, tmp_path):
        from PIL import Image
        path = tmp_path / "test.jpg"
        img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        Image.fromarray(img).save(path)
        loaded = load_image_rgb(str(path))
        assert loaded.shape == (50, 50, 3)
        assert loaded.dtype == np.float32
        assert 0 <= loaded.min() and loaded.max() <= 1.0
    
    def test_load_scene_end_to_end(self, mock_scene_dir):
        from data_loader import load_scene
        scene = load_scene(mock_scene_dir)
        assert scene.num_images == 5
        assert scene.sparse_points is not None
        assert scene.sparse_points.shape == (10, 3)
        assert scene.scene_bounds.shape == (2, 3)
        
        # Test train/eval split
        train_ids, eval_ids = scene.split_train_eval(eval_ratio=0.2, seed=42)
        assert len(train_ids) + len(eval_ids) == 5
        assert len(eval_ids) >= 1


# =====================================================================
# gaussian_model tests
# =====================================================================

class TestGaussianModel:
    def test_sh_degree_to_coeff_count(self):
        assert sh_degree_to_coeff_count(0) == 1
        assert sh_degree_to_coeff_count(1) == 4
        assert sh_degree_to_coeff_count(2) == 9
        assert sh_degree_to_coeff_count(3) == 16
        assert sh_degree_to_coeff_count(4) == 25
    
    def test_eval_sh_degree_0(self):
        """Degree 0 should be constant (C0 * SH_00)."""
        sh = torch.randn(10, 1, 3)
        dirs = torch.randn(10, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        out = eval_sh(0, sh, dirs)
        assert out.shape == (10, 3)
        # Should equal C0 * sh[..., 0, :]
        expected = C0 * sh[:, 0, :]
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
    
    def test_eval_sh_degree_1(self):
        sh = torch.randn(10, 4, 3)
        dirs = torch.randn(10, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        out = eval_sh(1, sh, dirs)
        assert out.shape == (10, 3)
        # Should be C0 * sh[...,0,:] + linear terms
        assert not torch.allclose(out, C0 * sh[:, 0, :])
    
    def test_eval_sh_degree_2(self):
        sh = torch.randn(10, 9, 3)
        dirs = torch.randn(10, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        out = eval_sh(2, sh, dirs)
        assert out.shape == (10, 3)
    
    def test_eval_sh_degree_3(self):
        sh = torch.randn(10, 16, 3)
        dirs = torch.randn(10, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        out = eval_sh(3, sh, dirs)
        assert out.shape == (10, 3)
    
    def test_eval_sh_degree_4(self):
        sh = torch.randn(10, 25, 3)
        dirs = torch.randn(10, 3)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        out = eval_sh(4, sh, dirs)
        assert out.shape == (10, 3)
    
    def test_rgb_sh_roundtrip(self):
        """rgb_to_sh then sh_to_rgb should be identity (with offset)."""
        rgb = torch.rand(10, 3)
        sh = rgb_to_sh(rgb)
        rgb_back = sh_to_rgb(sh)
        torch.testing.assert_close(rgb, rgb_back, atol=1e-6, rtol=1e-6)
    
    def test_inverse_sigmoid(self):
        x = torch.tensor([0.1, 0.5, 0.9])
        logit = inverse_sigmoid(x)
        back = torch.sigmoid(logit)
        torch.testing.assert_close(x, back, atol=1e-6, rtol=1e-6)
    
    def test_build_rotation_identity(self):
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(5, 1)
        R = build_rotation(q)
        assert R.shape == (5, 3, 3)
        for i in range(5):
            torch.testing.assert_close(R[i], torch.eye(3), atol=1e-6, rtol=1e-6)
    
    def test_ply_roundtrip(self, tmp_path):
        """PLY save → load should preserve all fields."""
        N = 20
        xyz = torch.randn(N, 3)
        normals = torch.zeros(N, 3)
        f_dc = torch.randn(N, 1, 3)
        f_rest = torch.randn(N, 15, 3)
        opacities = torch.randn(N, 1)
        scale = torch.randn(N, 3)
        rotation = torch.randn(N, 4)
        rotation[:, 0] = 1.0  # identity quaternion
        
        path = str(tmp_path / "test.ply")
        save_ply(path, xyz, normals, f_dc, f_rest, opacities, scale, rotation)
        assert os.path.exists(path)
        
        data = load_ply(path)
        torch.testing.assert_close(data['xyz'], xyz, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(data['f_dc'], f_dc, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(data['f_rest'], f_rest, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(data['opacity'], opacities, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(data['scaling'], scale, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(data['rotation'], rotation, atol=1e-5, rtol=1e-5)
    
    def test_gaussian_model_init_random_cpu(self):
        """Init random model on CPU."""
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        # Force CPU device
        gm._device = torch.device('cpu')
        # Override create_random to use CPU
        N = 100
        gm._xyz = nn.Parameter(torch.randn(N, 3))
        K = sh_degree_to_coeff_count(3)
        features = torch.zeros(N, K, 3)
        features[:, 0, :] = rgb_to_sh(torch.rand(N, 3))
        gm._features_dc = nn.Parameter(features[:, :1, :].contiguous())
        gm._features_rest = nn.Parameter(features[:, 1:, :].contiguous())
        gm._scaling = nn.Parameter(torch.zeros(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(inverse_sigmoid(torch.ones(N, 1) * 0.1))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.zeros(N, 1)
        
        # Properties
        assert gm.get_xyz.shape == (N, 3)
        assert gm.get_scaling.shape == (N, 3)
        assert gm.get_opacity.shape == (N, 1)
        assert gm.get_features.shape == (N, K, 3)
        # Opacity should be sigmoid → 0.1
        assert torch.allclose(gm.get_opacity, torch.full_like(gm.get_opacity, 0.1), atol=1e-5)
    
    def test_gaussian_model_save_load(self, tmp_path):
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 50
        gm._xyz = nn.Parameter(torch.randn(N, 3))
        gm._features_dc = nn.Parameter(torch.randn(N, 1, 3))
        gm._features_rest = nn.Parameter(torch.randn(N, 15, 3))
        gm._scaling = nn.Parameter(torch.randn(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(torch.randn(N, 1))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.zeros(N, 1)
        
        # Save
        path = str(tmp_path / "model_test")
        gm.save(path)
        assert os.path.exists(path + '.pt')
        assert os.path.exists(path + '.ply')
        
        # Load .pt
        gm2 = GaussianModel(GaussianModelConfig(sh_degree=3))
        gm2._device = torch.device('cpu')
        gm2.load(path)
        assert gm2._xyz.shape == (N, 3)
        torch.testing.assert_close(gm2._xyz, gm._xyz, atol=1e-5, rtol=1e-5)
        
        # Load .ply
        gm3 = GaussianModel(GaussianModelConfig(sh_degree=3))
        gm3._device = torch.device('cpu')
        gm3.load(path + '.ply')
        assert gm3._xyz.shape == (N, 3)
        torch.testing.assert_close(gm3._xyz, gm._xyz, atol=1e-5, rtol=1e-5)
    
    def test_progressive_sh(self):
        cfg = GaussianModelConfig(sh_degree=3, sh_progressive=True,
                                    sh_degree_steps=(1000, 5000, 10000))
        gm = GaussianModel(cfg)
        gm.update_sh_degree(0); assert gm.active_sh_degree == 0
        gm.update_sh_degree(500); assert gm.active_sh_degree == 0
        gm.update_sh_degree(1000); assert gm.active_sh_degree == 1
        gm.update_sh_degree(4999); assert gm.active_sh_degree == 1
        gm.update_sh_degree(5000); assert gm.active_sh_degree == 2
        gm.update_sh_degree(9999); assert gm.active_sh_degree == 2
        gm.update_sh_degree(10000); assert gm.active_sh_degree == 3
        gm.update_sh_degree(50000); assert gm.active_sh_degree == 3
    
    def test_densify_and_clone(self):
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 50
        gm._xyz = nn.Parameter(torch.randn(N, 3) * 0.1)  # small scale
        gm._features_dc = nn.Parameter(torch.randn(N, 1, 3))
        gm._features_rest = nn.Parameter(torch.randn(N, 15, 3))
        gm._scaling = nn.Parameter(torch.randn(N, 3) * 0.01)  # small → clone
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(torch.randn(N, 1))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.ones(N, 1)  # non-zero denom
        
        # Make some gradients large
        grads = torch.zeros(N, 1)
        grads[5] = 1.0  # very large
        grads[10] = 1.0
        
        before = gm._xyz.shape[0]
        gm.densify_and_clone(grads, grad_threshold=0.0002, scene_extent=1.0)
        after = gm._xyz.shape[0]
        assert after >= before  # at least same (cloned if any)
    
    def test_densify_and_split(self):
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 50
        gm._xyz = nn.Parameter(torch.randn(N, 3))
        gm._features_dc = nn.Parameter(torch.randn(N, 1, 3))
        gm._features_rest = nn.Parameter(torch.randn(N, 15, 3))
        # Large scale → split path
        gm._scaling = nn.Parameter(torch.log(torch.ones(N, 3) * 0.5))  # large
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(torch.randn(N, 1))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.ones(N, 1)
        
        grads = torch.zeros(N, 1)
        grads[3] = 1.0
        grads[7] = 1.0
        
        before = gm._xyz.shape[0]
        gm.densify_and_split(grads, grad_threshold=0.0002, scene_extent=0.1)
        after = gm._xyz.shape[0]
        assert after >= before
    
    def test_reset_opacity(self):
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 30
        gm._opacity = nn.Parameter(torch.randn(N, 1))
        gm._features_dc = nn.Parameter(torch.randn(N, 1, 3))
        gm._features_rest = nn.Parameter(torch.randn(N, 15, 3))
        gm._xyz = nn.Parameter(torch.randn(N, 3))
        gm._scaling = nn.Parameter(torch.randn(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm.optimizer = torch.optim.Adam([
            {'params': [gm._opacity], 'lr': 0.05, 'name': 'opacity'},
            {'params': [gm._xyz], 'lr': 0.0001, 'name': 'xyz'},
        ], lr=0.0, eps=1e-15)
        
        old_opacity = gm._opacity
        gm.reset_opacity()
        # _opacity should be reassigned
        assert gm._opacity is not old_opacity
        # Sigmoid should give ~0.01
        sig = torch.sigmoid(gm._opacity)
        assert torch.allclose(sig, torch.full_like(sig, 0.01), atol=1e-3)
    
    def test_prune_points(self):
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 30
        gm._xyz = nn.Parameter(torch.randn(N, 3))
        gm._features_dc = nn.Parameter(torch.randn(N, 1, 3))
        gm._features_rest = nn.Parameter(torch.randn(N, 15, 3))
        gm._scaling = nn.Parameter(torch.randn(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(torch.randn(N, 1))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.zeros(N, 1)
        gm.optimizer = torch.optim.Adam([
            {'params': [gm._opacity], 'lr': 0.05, 'name': 'opacity'},
            {'params': [gm._xyz], 'lr': 0.0001, 'name': 'xyz'},
        ], lr=0.0, eps=1e-15)
        
        # Prune 5/30
        valid = torch.tensor([True] * 25 + [False] * 5)
        gm.prune_points(valid)
        assert gm._xyz.shape[0] == 25


# =====================================================================
# render tests (3 target view strategies)
# =====================================================================

class TestRenderStrategies:
    @pytest.fixture
    def mock_scene(self, mock_scene_dir):
        from data_loader import load_scene
        return load_scene(mock_scene_dir)
    
    def test_generate_interpolated_views(self, mock_scene):
        from render import generate_interpolated_views
        targets = generate_interpolated_views(mock_scene, num_views=10)
        assert len(targets) >= 1
        assert all(t.uid >= 10000 for t in targets)
        assert all('target_' in t.image_name for t in targets)
    
    def test_generate_spiral_views(self, mock_scene):
        from render import generate_spiral_views
        targets = generate_spiral_views(mock_scene, num_views=15, num_loops=2)
        assert len(targets) == 15
        assert all(t.uid >= 20000 for t in targets)
        assert all('spiral_' in t.image_name for t in targets)
        # All should look-at center
        center = np.array([c.T for c in mock_scene.cameras]).mean(axis=0)
        for t in targets:
            forward = center - t.T
            # Camera Z axis (in world) = -R[2] @ T transformed... just check non-zero
            assert np.linalg.norm(forward) > 0
    
    def test_generate_grid_views(self, mock_scene):
        from render import generate_grid_views
        targets = generate_grid_views(mock_scene, num_views=12)
        assert len(targets) >= 1
        assert all(t.uid >= 30000 for t in targets)
        assert all('grid_' in t.image_name for t in targets)
    
    def test_render_function_signature(self, mock_scene):
        """render() should return 4-tuple (image, radii, screenspace_points, depth)."""
        from train import render
        from gaussian_model import GaussianModel, GaussianModelConfig, rgb_to_sh, inverse_sigmoid
        
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        N = 50
        gm._xyz = nn.Parameter(torch.randn(N, 3) * 0.5)
        features = torch.zeros(N, 16, 3)
        features[:, 0, :] = rgb_to_sh(torch.rand(N, 3))
        gm._features_dc = nn.Parameter(features[:, :1, :].contiguous())
        gm._features_rest = nn.Parameter(features[:, 1:, :].contiguous())
        gm._scaling = nn.Parameter(torch.zeros(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(inverse_sigmoid(torch.ones(N, 1) * 0.5))
        
        cam = mock_scene.cameras[0]
        cam_torch = camera_to_torch(cam, torch.device('cpu'))
        bg = torch.zeros(3)
        
        img, radii, ssp, depth = render(cam_torch, gm, {}, bg, scaling_modifier=1.0)
        assert img.shape[0] == 3  # RGB channels
        assert radii.shape[0] == N
        assert ssp.shape == (N, 3)


# =====================================================================
# metrics tests
# =====================================================================

class TestMetrics:
    def test_psnr_identical(self):
        a = np.random.rand(100, 100, 3).astype(np.float32)
        p = compute_psnr(a, a, data_range=1.0)
        assert p == float('inf') or p > 100  # identical → very high PSNR
    
    def test_psnr_different(self):
        a = np.zeros((100, 100, 3), dtype=np.float32)
        b = np.ones((100, 100, 3), dtype=np.float32)
        p = compute_psnr(a, b, data_range=1.0)
        # MSE = 1 → PSNR = 0 dB
        assert abs(p) < 0.1
    
    def test_psnr_realistic(self):
        # PSNR ~ 20 dB for moderate noise
        rng = np.random.default_rng(42)
        a = rng.random((100, 100, 3)).astype(np.float32)
        noise = rng.normal(0, 0.1, a.shape).astype(np.float32)
        b = np.clip(a + noise, 0, 1)
        p = compute_psnr(a, b, data_range=1.0)
        assert 15 < p < 25
    
    def test_ssim_identical(self):
        a = np.random.rand(100, 100, 3).astype(np.float32)
        s = compute_ssim(a, a, data_range=1.0)
        assert s > 0.99  # identical → SSIM ~ 1
    
    def test_ssim_different(self):
        a = np.zeros((100, 100, 3), dtype=np.float32)
        b = np.ones((100, 100, 3), dtype=np.float32)
        s = compute_ssim(a, b, data_range=1.0)
        assert s < 0.5  # very different


# =====================================================================
# End-to-end smoke test
# =====================================================================

class TestEndToEnd:
    def test_full_pipeline_smoke(self, mock_scene_dir, tmp_path):
        """Smoke test: load scene → init model → save → load → render mock."""
        from data_loader import load_scene
        from gaussian_model import GaussianModel, GaussianModelConfig, rgb_to_sh, inverse_sigmoid
        from train import render
        from render import generate_interpolated_views
        from metrics import compute_psnr
        
        # 1. Load scene
        scene = load_scene(mock_scene_dir)
        assert scene.num_images == 5
        
        # 2. Init model from sparse cloud
        cfg = GaussianModelConfig(sh_degree=3)
        gm = GaussianModel(cfg)
        gm._device = torch.device('cpu')
        # Manual init (skip create_from_pcd which uses .cuda())
        N = len(scene.sparse_points)
        gm._xyz = nn.Parameter(torch.tensor(scene.sparse_points, dtype=torch.float32))
        features = torch.zeros(N, 16, 3)
        features[:, 0, :] = rgb_to_sh(torch.tensor(scene.sparse_colors / 255.0, dtype=torch.float32))
        gm._features_dc = nn.Parameter(features[:, :1, :].contiguous())
        gm._features_rest = nn.Parameter(features[:, 1:, :].contiguous())
        gm._scaling = nn.Parameter(torch.zeros(N, 3))
        gm._rotation = nn.Parameter(torch.zeros(N, 4))
        gm._rotation.data[:, 0] = 1.0
        gm._opacity = nn.Parameter(inverse_sigmoid(torch.ones(N, 1) * 0.5))
        gm.max_radii2D = torch.zeros(N)
        gm.xyz_gradient_accum = torch.zeros(N, 1)
        gm.denom = torch.zeros(N, 1)
        
        # 3. Save model
        path = str(tmp_path / "model_smoke")
        gm.save(path)
        assert os.path.exists(path + '.ply')
        assert os.path.exists(path + '.pt')
        
        # 4. Load model
        gm2 = GaussianModel(GaussianModelConfig(sh_degree=3))
        gm2._device = torch.device('cpu')
        gm2.load(path + '.ply')
        assert gm2._xyz.shape[0] == N
        
        # 5. Generate target views
        targets = generate_interpolated_views(scene, num_views=3)
        assert len(targets) >= 1
        
        # 6. Render one view (mock rasterizer on CPU)
        cam_torch = camera_to_torch(targets[0], torch.device('cpu'))
        bg = torch.zeros(3)
        img, radii, ssp, depth = render(cam_torch, gm2, {}, bg, scaling_modifier=1.0)
        assert img.shape[0] == 3
        assert radii.shape[0] == N
        
        # 7. Compute PSNR against itself (sanity)
        pred = img.detach().permute(1, 2, 0).cpu().numpy()
        psnr_self = compute_psnr(pred, pred, data_range=1.0)
        assert psnr_self == float('inf') or psnr_self > 100
        
        print("\n✓ End-to-end smoke test passed")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
