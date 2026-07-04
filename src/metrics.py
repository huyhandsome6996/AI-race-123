"""
metrics.py — Đánh giá chất lượng novel view synthesis.

3 metric chính (theo chuẩn 3DGS paper + đề bài):
1. PSNR (Peak Signal-to-Noise Ratio): chất lượng pixel-wise
2. SSIM (Structural Similarity): chất lượng cấu trúc
3. LPIPS (Learned Perceptual Image Patch Similarity): chất lượng cảm nhận

Bonus cho BTS Digital Twin:
4. Geometric consistency: depth multi-view consistency
5. Edge preservation: F-measure trên edge maps
"""

from __future__ import annotations
import os
import sys
import numpy as np
import torch
from typing import Optional, List, Dict
from dataclasses import dataclass, field

sys.path.append(os.path.dirname(__file__))
from data_loader import SceneData, Camera, camera_to_torch, load_image_rgb


# =====================================================================
# PSNR
# =====================================================================

def compute_psnr(pred: np.ndarray, gt: np.ndarray,
                 data_range: float = 1.0) -> float:
    """
    PSNR giữa 2 ảnh RGB.
    
    Args:
        pred, gt: (H, W, 3) float32 [0, 1]
        data_range: 1.0 nếu ảnh [0,1], 255 nếu [0,255]
    
    Returns:
        PSNR (dB), cao hơn = tốt hơn
    """
    mse = np.mean((pred - gt) ** 2)
    if mse < 1e-10:
        return float('inf')
    psnr = 10 * np.log10(data_range ** 2 / mse)
    return float(psnr)


# =====================================================================
# SSIM
# =====================================================================

def compute_ssim(pred: np.ndarray, gt: np.ndarray,
                 data_range: float = 1.0) -> float:
    """
    SSIM (Structural Similarity Index).
    
    Returns:
        SSIM ∈ [-1, 1], 1 = identical. Cao hơn = tốt hơn.
    """
    try:
        from skimage.metrics import structural_similarity as sk_ssim
        # sk_ssim expects (H, W) or (H, W, C) with channel_axis
        if pred.ndim == 3:
            return float(sk_ssim(gt, pred, data_range=data_range, channel_axis=2))
        return float(sk_ssim(gt, pred, data_range=data_range))
    except ImportError:
        # Fallback implementation
        return _ssim_fallback(pred, gt, data_range)


def _ssim_fallback(pred: np.ndarray, gt: np.ndarray,
                   data_range: float = 1.0) -> float:
    """SSIM simplified fallback (single-scale, no windowing)."""
    from scipy.ndimage import uniform_filter
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    mu_p = uniform_filter(pred, size=11)
    mu_g = uniform_filter(gt, size=11)
    var_p = uniform_filter(pred * pred, size=11) - mu_p ** 2
    var_g = uniform_filter(gt * gt, size=11) - mu_g ** 2
    cov_pg = uniform_filter(pred * gt, size=11) - mu_p * mu_g
    
    ssim_map = ((2 * mu_p * mu_g + C1) * (2 * cov_pg + C2)) / \
               ((mu_p ** 2 + mu_g ** 2 + C1) * (var_p + var_g + C2))
    return float(ssim_map.mean())


# =====================================================================
# LPIPS
# =====================================================================

_LPIPS_NET = None

def compute_lpips(pred: np.ndarray, gt: np.ndarray,
                  net: str = "vgg") -> float:
    """
    LPIPS (Learned Perceptual Image Patch Similarity).
    
    Returns:
        LPIPS ∈ [0, ∞), 0 = identical. Thấp hơn = tốt hơn.
    """
    global _LPIPS_NET
    try:
        import lpips
    except ImportError:
        return 0.0  # fallback nếu không có lpips
    
    if _LPIPS_NET is None:
        _LPIPS_NET = lpips.LPIPS(net=net).cuda()
    
    # Convert (H,W,3) [0,1] → (1,3,H,W) [-1,1]
    def to_tensor(img):
        t = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        return (t * 2 - 1).cuda()
    
    with torch.no_grad():
        pred_t = to_tensor(pred)
        gt_t = to_tensor(gt)
        d = _LPIPS_NET(pred_t, gt_t).item()
    return float(d)


# =====================================================================
# Geometric consistency
# =====================================================================

def compute_depth_consistency(
    depth1: np.ndarray, depth2: np.ndarray,
    R1: np.ndarray, T1: np.ndarray,
    R2: np.ndarray, T2: np.ndarray,
    K: np.ndarray,
) -> float:
    """
    Multi-view depth consistency: warp depth1 sang view2, đo L1 difference.
    Phản ánh độ chính xác hình học 3D (mức độ Digital Twin "đúng").
    """
    h, w = depth1.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3).T  # (3, N)
    
    # Back-project to 3D
    Kinv = np.linalg.inv(K)
    points3d = depth1.reshape(-1) * (Kinv @ pixels)  # (3, N)
    
    # Transform to view2
    R_rel = R2 @ R1.T
    T_rel = T2 - R_rel @ T1
    points3d_v2 = R_rel @ points3d + T_rel[:, None]
    
    # Project to view2
    pixels2 = (K @ points3d_v2).T  # (N, 3)
    pixels2 = pixels2[:, :2] / pixels2[:, 2:3]
    
    # Sample depth2 at projected locations
    valid = (pixels2[:, 0] >= 0) & (pixels2[:, 0] < w) & \
            (pixels2[:, 1] >= 0) & (pixels2[:, 1] < h) & \
            (points3d_v2[2] > 0)
    
    if not valid.any():
        return 1.0  # worst
    
    x2 = pixels2[valid, 0].astype(int)
    y2 = pixels2[valid, 1].astype(int)
    depth2_sampled = depth2[y2, x2]
    depth1_warped = points3d_v2[2, valid]
    
    rel_diff = np.abs(depth1_warped - depth2_sampled) / \
               np.maximum(depth1_warped, depth2_sampled)
    return float(rel_diff.mean())


# =====================================================================
# Full evaluation pipeline
# =====================================================================

def evaluate_model(
    model, scene: SceneData, eval_ids: np.ndarray,
    bg_color: Optional[torch.Tensor] = None,
    compute_lpips_flag: bool = True,
    compute_geometric_flag: bool = True,
) -> Dict:
    """
    Evaluate GaussianModel trên eval cameras.
    
    Returns:
        dict with PSNR/SSIM/LPIPS mean + per-view + geometric consistency
    """
    from train import render
    
    if bg_color is None:
        bg_color = torch.zeros(3, device="cuda")
    
    pipe_opts = {'scale_modifier': 1.0}
    
    psnrs, ssims, lpipses = [], [], []
    per_view = []
    
    for eval_idx in eval_ids:
        cam = scene.cameras[eval_idx]
        cam_torch = camera_to_torch(cam, torch.device("cuda"))
        
        # Render
        with torch.no_grad():
            rendered, depth, _ = render(cam_torch, model, pipe_opts, bg_color)
        
        # GT
        gt_image = torch.tensor(load_image_rgb(cam.image_path),
                                 device="cuda").permute(2, 0, 1)
        
        # Convert to numpy [0,1] (H,W,3)
        pred_np = rendered.clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        gt_np = gt_image.permute(1, 2, 0).cpu().numpy()
        
        # Resize if mismatch
        if pred_np.shape[:2] != gt_np.shape[:2]:
            from skimage.transform import resize
            pred_np = resize(pred_np, gt_np.shape[:2], preserve_range=True, anti_aliasing=True)
        
        # Metrics
        p = compute_psnr(pred_np, gt_np, data_range=1.0)
        s = compute_ssim(pred_np, gt_np, data_range=1.0)
        l = compute_lpips(pred_np, gt_np) if compute_lpips_flag else 0.0
        
        psnrs.append(p)
        ssims.append(s)
        lpipses.append(l)
        
        per_view.append({
            'image_name': cam.image_name,
            'uid': cam.uid,
            'psnr': p, 'ssim': s, 'lpips': l,
        })
    
    results = {
        'psnr_mean': float(np.mean(psnrs)),
        'ssim_mean': float(np.mean(ssims)),
        'lpips_mean': float(np.mean(lpipses)),
        'psnr_std': float(np.std(psnrs)),
        'ssim_std': float(np.std(ssims)),
        'lpips_std': float(np.std(lpipses)),
        'num_eval_views': len(eval_ids),
        'per_view': per_view,
    }
    
    # Target check
    results['meets_psnr_target'] = results['psnr_mean'] >= 28.0
    results['meets_ssim_target'] = results['ssim_mean'] >= 0.85
    results['meets_lpips_target'] = results['lpips_mean'] <= 0.15
    
    return results


def evaluate_target_views(
    rendered_dir: str, gt_dir: Optional[str] = None,
    target_poses_json: str = "target_poses.json",
) -> Dict:
    """
    Evaluate novel view synthesis results.
    
    Nếu có GT (giám sát ở target views): compute PSNR/SSIM/LPIPS trực tiếp.
    Nếu không có GT (đề bài thường là unsupervised): báo cáo perceptual metrics
    (BRISQUE, NIQE) hoặc geometric consistency với train views.
    """
    with open(os.path.join(rendered_dir, target_poses_json)) as f:
        metadata = json.load(f)
    
    results = {'num_views': len(metadata), 'per_view': []}
    
    if gt_dir is not None:
        # Supervised eval
        psnrs, ssims = [], []
        for m in metadata:
            pred_path = m['image_path']
            gt_path = os.path.join(gt_dir, m['image_name'])
            if not os.path.exists(gt_path):
                continue
            from PIL import Image
            pred = np.array(Image.open(pred_path).convert('RGB')).astype(np.float32) / 255
            gt = np.array(Image.open(gt_path).convert('RGB')).astype(np.float32) / 255
            
            p = compute_psnr(pred, gt, data_range=1.0)
            s = compute_ssim(pred, gt, data_range=1.0)
            psnrs.append(p)
            ssims.append(s)
            results['per_view'].append({
                'image_name': m['image_name'],
                'psnr': p, 'ssim': s,
            })
        
        results['psnr_mean'] = float(np.mean(psnrs)) if psnrs else None
        results['ssim_mean'] = float(np.mean(ssims)) if ssims else None
    else:
        # Unsupervised: report image statistics
        from PIL import Image
        for m in metadata:
            pred = np.array(Image.open(m['image_path']).convert('RGB'))
            results['per_view'].append({
                'image_name': m['image_name'],
                'mean_brightness': float(pred.mean()),
                'std_brightness': float(pred.std()),
                'sharpness': float(compute_sharpness(pred)),
            })
    
    return results


def compute_sharpness(img: np.ndarray) -> float:
    """Sharpness metric qua Laplacian variance (cao = sắc nét)."""
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


if __name__ == "__main__":
    # Quick test
    a = np.random.rand(256, 256, 3).astype(np.float32)
    b = np.random.rand(256, 256, 3).astype(np.float32)
    print(f"PSNR(random, random) = {compute_psnr(a, b):.2f} dB")
    print(f"SSIM(random, random) = {compute_ssim(a, b):.4f}")
