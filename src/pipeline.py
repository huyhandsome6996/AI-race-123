"""
pipeline.py — End-to-end orchestrator: SfM → Train → Render → Evaluate.

Chạy toàn bộ pipeline cho 1 scene BTS:
    python pipeline.py --scene_dir data/scene_001 --output_dir results/scene_001

Steps:
1. (Optional) COLMAP SfM nếu thiếu camera poses
2. Train 3DGS model
3. Sinh ảnh tại target views (20-50 theo đề bài)
4. Đánh giá metrics trên eval set
5. Export Digital Twin (.ply + metadata)
"""

from __future__ import annotations
import os
import sys
import json
import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

sys.path.append(str(Path(__file__).parent))
from data_loader import load_scene
from colmap_preprocess import run_colmap_sfm, verify_poses
from train import train
from render import (
    generate_interpolated_views,
    generate_spiral_views,
    generate_grid_views,
    render_target_views,
)
from metrics import evaluate_model, evaluate_target_views
from gaussian_model import GaussianModel, GaussianModelConfig


def run_pipeline(
    scene_dir: str,
    output_dir: str,
    config_path: str = "configs/default.yaml",
    skip_sfm: bool = False,
    skip_train: bool = False,
    skip_render: bool = False,
    skip_eval: bool = False,
    target_strategy: str = "interpolated",
    num_target_views: int = 30,
):
    """
    End-to-end pipeline.
    
    Args:
        scene_dir: scene directory containing /images
        output_dir: output directory for all artifacts
        config_path: YAML config
        skip_*: skip stages (useful for resume / debug)
        target_strategy: interpolated | spiral | grid
        num_target_views: 20-50 theo đề bài
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()
    log = {'steps': []}
    
    # ========== Step 1: SfM ==========
    if not skip_sfm:
        # Check both root-level and colmap/ subdir for cameras.txt
        colmap_txt_root = os.path.join(scene_dir, "cameras.txt")
        colmap_txt_subdir = os.path.join(scene_dir, "colmap", "cameras.txt")
        if os.path.exists(colmap_txt_root) or os.path.exists(colmap_txt_subdir):
            print("\n========== Step 1: SfM (skipped, COLMAP data exists) ==========")
        else:
            print("\n========== Step 1: COLMAP SfM ==========")
            t0 = time.time()
            run_colmap_sfm(
                scene_dir=scene_dir,
                camera_model=config['colmap']['camera_model'],
                single_camera=config['colmap']['single_camera'],
                matcher=config['colmap']['matcher'],
                num_neighbors=config['colmap']['num_neighbors'],
                feature_type=config['colmap']['feature_type'],
                max_feature_count=config['colmap']['max_feature_count'],
            )
            stats = verify_poses(scene_dir)
            log['steps'].append({
                'step': 'sfm', 'time_sec': time.time() - t0, 'stats': stats
            })
            print(f"  SfM stats: {stats}")
    else:
        print("\n========== Step 1: SfM (skipped by flag) ==========")
    
    # ========== Step 2: Train ==========
    train_dir = os.path.join(output_dir, "train")
    if not skip_train:
        print("\n========== Step 2: Train 3DGS ==========")
        t0 = time.time()
        model, eval_results = train(config, scene_dir, train_dir)
        log['steps'].append({
            'step': 'train', 'time_sec': time.time() - t0,
            'eval': eval_results,
        })
    else:
        print("\n========== Step 2: Train (skipped) ==========")
        # Load existing model
        g_config = GaussianModelConfig(sh_degree=config['gaussian']['sh_degree'])
        model = GaussianModel(g_config)
        model.load(os.path.join(train_dir, "model_final.pt"))
    
    # ========== Step 3: Render target views ==========
    render_dir = os.path.join(output_dir, "target_views")
    if not skip_render:
        print("\n========== Step 3: Novel View Synthesis ==========")
        t0 = time.time()
        
        scene = load_scene(scene_dir, image_scale=config['data']['image_scale'],
                            white_background=config['data']['white_background'])
        
        if target_strategy == "interpolated":
            targets = generate_interpolated_views(scene, num_target_views)
        elif target_strategy == "spiral":
            targets = generate_spiral_views(scene, num_target_views)
        else:
            targets = generate_grid_views(scene, num_target_views)
        
        bg_color = torch.ones(3, device=model._device) if config['data']['white_background'] \
                   else torch.zeros(3, device=model._device)
        
        render_target_views(
            model, targets, render_dir, bg_color,
            save_depth=config['rendering']['output_depth'],
        )
        
        log['steps'].append({
            'step': 'render', 'time_sec': time.time() - t0,
            'num_views': len(targets),
            'strategy': target_strategy,
        })
    else:
        print("\n========== Step 3: Render (skipped) ==========")
    
    # ========== Step 4: Evaluate ==========
    if not skip_eval:
        print("\n========== Step 4: Evaluation ==========")
        t0 = time.time()
        
        # Eval target views (unsupervised nếu không có GT)
        target_eval = evaluate_target_views(render_dir)
        
        log['steps'].append({
            'step': 'eval', 'time_sec': time.time() - t0,
            'target_eval': target_eval,
        })
        
        print(f"  Evaluated {target_eval['num_views']} target views")
    else:
        print("\n========== Step 4: Eval (skipped) ==========")
    
    # ========== Summary ==========
    log['total_time_sec'] = time.time() - start_time
    log['scene_dir'] = scene_dir
    log['output_dir'] = output_dir
    
    log_path = os.path.join(output_dir, "pipeline_log.json")
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2, default=str)
    
    print(f"\n{'='*60}")
    print(f"Pipeline complete!")
    print(f"  Total time: {log['total_time_sec']:.1f}s")
    print(f"  Output: {output_dir}")
    print(f"  Log: {log_path}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="End-to-end 3DGS BTS Digital Twin pipeline")
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip_sfm", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--target_strategy", 
                        choices=["interpolated", "spiral", "grid"],
                        default="interpolated")
    parser.add_argument("--num_target_views", type=int, default=30)
    args = parser.parse_args()
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    run_pipeline(
        scene_dir=args.scene_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        skip_sfm=args.skip_sfm,
        skip_train=args.skip_train,
        skip_render=args.skip_render,
        skip_eval=args.skip_eval,
        target_strategy=args.target_strategy,
        num_target_views=args.num_target_views,
    )


if __name__ == "__main__":
    main()
