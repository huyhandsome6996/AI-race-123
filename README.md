# AI Race 123 — BTS Digital Twin Solution

Giải pháp tham gia cuộc thi **AI Race 123**: tái dựng cấu trúc 3D ngầm định của trạm BTS từ tập ảnh drone và sinh ảnh RGB tại các góc nhìn chưa từng được chụp.

## Phương pháp

Pipeline dựa trên **3D Gaussian Splatting (3DGS)** — công nghệ state-of-the-art cho Novel View Synthesis, kết hợp chất lượng cao của NeRF với tốc độ render thời gian thực.

### Kiến trúc pipeline

```
Ảnh Drone (100-300 ảnh)
        ↓
COLMAP SfM (tùy chọn, nếu thiếu camera pose)
        ↓
Sparse Point Cloud → Khởi tạo Gaussians
        ↓
3DGS Training (30K iters, L1+DSSIM loss, Adaptive Density Control)
        ↓
Render Target Views (20-50 góc nhìn)
        ↓
Đánh giá: PSNR / SSIM / LPIPS + Depth Consistency
```

## Cấu trúc thư mục

```
AI-race-123/
├── README.md
├── requirements.txt               # Python dependencies
├── configs/
│   └── default.yaml               # Cấu hình pipeline (tham số hóa đầy đủ)
├── src/
│   ├── data_loader.py             # Tải ảnh + parse COLMAP format
│   ├── colmap_preprocess.py       # Chạy COLMAP SfM
│   ├── gaussian_model.py          # 3DGS model + Spherical Harmonics
│   ├── train.py                   # Vòng lặp training + loss
│   ├── render.py                  # Novel view synthesis (3 chiến lược)
│   ├── metrics.py                 # PSNR / SSIM / LPIPS evaluation
│   └── pipeline.py                # End-to-end orchestrator
├── docs/
│   ├── Bao_Cao_BTS_Digital_Twin.docx   # Báo cáo tổng hợp đầy đủ
│   └── figures/                        # Sơ đồ kiến trúc
└── results/                       # Output pipeline (tạo khi chạy)
```

## Cài đặt

```bash
pip install -r requirements.txt
```

Yêu cầu:
- Python 3.10+
- PyTorch 2.1+ với CUDA
- GPU NVIDIA ≥ 8GB VRAM (khuyến nghị 16GB+)
- COLMAP (binary) hoặc `pycolmap` Python package

## Sử dụng

### Chạy end-to-end

```bash
python src/pipeline.py \
    --scene_dir data/scene_001 \
    --output_dir results/scene_001 \
    --target_strategy spiral \
    --num_target_views 30
```

### Chạy từng bước

```bash
# 1. SfM (nếu thiếu camera pose)
python src/colmap_preprocess.py data/scene_001

# 2. Train 3DGS
python src/train.py --scene_dir data/scene_001 --output_dir results/train

# 3. Render target views
python src/render.py \
    --model_path results/train/model_final.pt \
    --scene_dir data/scene_001 \
    --output_dir results/target_views \
    --strategy spiral --num_views 30

# 4. Evaluate
python -c "from src.metrics import evaluate_target_views; print(evaluate_target_views('results/target_views'))"
```

## Cấu trúc dữ liệu đầu vào

Scene directory phải có cấu trúc COLMAP chuẩn:

```
scene_001/
├── images/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ... (100-300 ảnh)
└── colmap/                        # Optional
    ├── cameras.txt                # Intrinsics (fx, fy, cx, cy)
    ├── images.txt                 # Extrinsics (quaternion + translation)
    └── points3D.txt               # Sparse cloud (optional)
```

Nếu thiếu `colmap/`, pipeline sẽ tự động chạy COLMAP SfM.

## 3 chiến lược tạo target views

| Chiến lược | Mô tả | Use case |
|-----------|-------|----------|
| `interpolated` | Nội suy giữa các cặp camera train | Thêm khung hình mượt cho video |
| `spiral` | Đường xoắn ốc quanh tâm cảnh | Drone bay quanh trạm BTS |
| `grid` | Lưới đều trên mặt phẳng XZ | Inspection từng phía BTS |

## Mục tiêu chất lượng

| Metric | Mục tiêu |
|--------|----------|
| PSNR | ≥ 28 dB |
| SSIM | ≥ 0.85 |
| LPIPS | ≤ 0.15 |

## Báo cáo chi tiết

Xem file [`docs/Bao_Cao_BTS_Digital_Twin.docx`](docs/Bao_Cao_BTS_Digital_Twin.docx) — báo cáo đầy đủ gồm phân tích đề bài, lý thuyết 3DGS, thiết kế pipeline, triển khai kỹ thuật, đánh giá và hướng phát triển.

## Tài liệu tham khảo

1. Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. (2023). *3D Gaussian Splatting for Real-Time Radiance Field Rendering*. SIGGRAPH 2023.
2. Mildenhall, B., et al. (2020). *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*. ECCV 2020.
3. Schönberger, J. L., Frahm, J. M. (2016). *Structure-from-Motion Revisited*. CVPR 2016.
