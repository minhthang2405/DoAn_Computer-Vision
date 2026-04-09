# 🖼️ Hệ Thống Phục Hồi Và Làm Nét Ảnh Cũ Bằng AI

**Old Photo Restoration & Enhancement System using Deep Learning**

> Đồ án môn **Thị Giác Máy Tính** — Tự động tô màu, tăng độ phân giải ×4, và phục hồi khuôn mặt cho ảnh lịch sử Việt Nam bằng 3 mô hình AI tiên tiến.

---

## 📊 Kết Quả Đạt Được

| Metric | Giá Trị | Ngưỡng Tốt | Đánh Giá |
|--------|---------|-------------|----------|
| **PSNR** | **26,6 dB** | > 25 dB | ✅ Vượt ngưỡng |
| **SSIM** | **0,872** | > 0,85 | ✅ Xuất sắc |
| **LPIPS** | **0,282** | < 0,30 | ✅ Mắt người không phân biệt được |

> Fine-tuning trên ViCoW cải thiện **+3,1 dB PSNR**, **+0,132 SSIM**, **-0,138 LPIPS** so với mô hình generic.

---

## 🏗️ Kiến Trúc Pipeline

```
Ảnh cũ (B&W, mờ, nhiễu)
        │
        ▼
┌───────────────────────────┐
│ 1. Zhang Colorization     │  ← Tô màu tự động (CIE LAB, 313-bin softmax)
│    (ECCV 2016)            │
└───────────┬───────────────┘
            ▼
┌───────────────────────────┐
│ 2. Real-ESRGAN            │  ← Super-Resolution ×4 + Khử nhiễu
│    (ICCVW 2021)           │     Fine-tuned trên ViCoW dataset
│    RRDBNet 23 blocks      │     Tiling 400px cho GPU tiết kiệm
└───────────┬───────────────┘
            ▼
┌───────────────────────────┐
│ 3. GFPGAN v1.4            │  ← Phục hồi khuôn mặt
│    (CVPR 2021)            │     StyleGAN2 Prior + CS-SFT fusion
└───────────┬───────────────┘
            ▼
   Ảnh phục hồi (màu, nét, ×4)
```

---

## ✨ Tính Năng Chính

- 🎨 **Tô màu tự động** — Zhang Colorization chuyển ảnh B&W thành màu tự nhiên
- 🔍 **Tăng độ phân giải ×4** — Real-ESRGAN fine-tuned trên dataset ảnh chiến tranh VN
- 👤 **Phục hồi khuôn mặt** — GFPGAN v1.4 tái tạo chi tiết mắt, mũi, miệng
- 🌐 **Web Demo** — Giao diện Gradio trực quan, hỗ trợ before/after comparison
- 📏 **Đánh giá định lượng** — PSNR, SSIM, LPIPS trên Kaggle T4×2 GPU

---

## 🛠️ Công Nghệ Sử Dụng

| Thành phần | Công nghệ |
|------------|-----------|
| Framework | PyTorch ≥ 2.0 |
| Super-Resolution | Real-ESRGAN (BasicSR + RRDBNet) |
| Face Restoration | GFPGAN v1.4 (StyleGAN2 Prior) |
| Colorization | Zhang et al. (OpenCV DNN + Caffe) |
| Evaluation | LPIPS, scikit-image (PSNR, SSIM) |
| Web Interface | Gradio ≥ 4.0 |
| Training Platform | Kaggle — Tesla T4 ×2 GPU |
| Dataset | ViCoW — 1.896 cặp ảnh chiến tranh VN |

---

## 📁 Cấu Trúc Dự Án

```
DoAn_Computer-Vision/
├── src/                          # Source code chính
│   ├── models/
│   │   ├── pipeline.py           # Pipeline tổng hợp 3 model
│   │   ├── realesrgan_model.py   # Wrapper Real-ESRGAN
│   │   ├── gfpgan_model.py       # Wrapper GFPGAN v1.4
│   │   └── colorizer.py          # Zhang Colorization wrapper
│   ├── data/
│   │   └── dataset.py            # Dataset & Degradation pipeline
│   ├── utils/
│   │   ├── metrics.py            # PSNR, SSIM, LPIPS evaluation
│   │   └── image_utils.py        # Image processing utilities
│   └── training/                 # Fine-tuning module
├── app/
│   └── web_app.py                # Gradio Web Demo
├── scripts/
│   ├── download_weights.py       # Tải pre-trained weights
│   ├── evaluate.py               # Đánh giá trên test set
│   └── test_unblur.py            # Test pipeline
├── notebooks/
│   ├── Image_Restoration_Kaggle.ipynb   # Training & Evaluation notebook
│   └── Image_Restoration_Colab.ipynb    # Colab version
├── Kaggle_AI_Restoration.ipynb   # Quick Kaggle demo notebook
├── config.yaml                   # Cấu hình hệ thống
├── requirements.txt              # Python dependencies
├── run_demo.py                   # Entry point chạy web demo
└── README.md
```

---

## 🚀 Cài Đặt & Sử Dụng

### 1. Clone repository
```bash
git clone https://github.com/minhthang2405/DoAn_Computer-Vision.git
cd DoAn_Computer-Vision
```

### 2. Cài đặt dependencies
```bash
pip install -r requirements.txt
```

### 3. Tải pre-trained weights
```bash
python scripts/download_weights.py
```

> Weights sẽ được tải vào thư mục `weights/`:
> - `RealESRGAN_x4plus.pth` (64 MB)
> - `GFPGANv1.4.pth` (349 MB) 
> - `colorization/` — deploy.prototxt, v2.caffemodel, pts_in_hull.npy

### 4. Chạy Web Demo
```bash
python run_demo.py
```
Mở trình duyệt tại: **http://localhost:7860**

### 5. Sử dụng qua Code
```python
from src.models.pipeline import ImageRestorationPipeline

pipeline = ImageRestorationPipeline(
    upscale_factor=4,
    face_enhance=True,
    colorize=True,
    denoise_strength=0.5,
)

result = pipeline.restore("path/to/old_photo.jpg")
```

---

## 📈 Dataset ViCoW

**ViCoW** (Vietnam Colorization & War imagery) — trích xuất từ 4 phim tài liệu lịch sử VN.

| Tập | Số Ảnh | Tỉ Lệ | Mục Đích |
|-----|--------|--------|----------|
| Train | 1.205 | 63,6% | Fine-tune Real-ESRGAN |
| Validation | 71 | 3,7% | Đánh giá sau mỗi epoch |
| Test | 166 | 8,8% | Metrics cuối cùng |
| Purged Gap | 454 | 23,9% | Chống temporal data leakage |

**Chiến lược chống Data Leakage:** Chronological Split + 30-frame Purging Gap tại mỗi biên phân chia (~1,25s video @ 24fps) → zero temporal cross-contamination.

> Dataset link: [ViCoW trên Kaggle](https://www.kaggle.com/datasets/rhythmgc/vietnamfilmframe)

---

## 🏋️ Kết Quả Training

| Epoch | Train Loss | Val PSNR (dB) | Trạng Thái |
|-------|-----------|---------------|------------|
| 1 | 0,0697 | 28,70 | Checkpoint #1 |
| 3 | 0,0596 | 28,97 | Checkpoint #3 |
| 6 | 0,0556 | 29,02 | Checkpoint #4 |
| **9** | **0,0523** | **29,02** | **🏆 BEST** |
| 10 | 0,0529 | 29,02 | — |

- Môi trường: Kaggle Tesla T4 ×2 GPU (16 GB VRAM each)
- Thời gian fine-tuning: ~14 phút / 10 epochs
- Tốc độ inference: **0,38 s/ảnh** (với Spatial Tiling 400px)

---

## 🔬 So Sánh Với Các Phương Pháp Khác

| Phương Pháp | PSNR (dB) | SSIM | LPIPS |
|-------------|-----------|------|-------|
| Bicubic Interpolation | 19,2 | 0,63 | — |
| SRCNN (2014) | 22,1 | 0,70 | — |
| Real-ESRGAN Generic | 23,5 | 0,74 | ~0,42 |
| **Ours (Fine-tuned)** | **26,6** | **0,872** | **0,282** |
| SOTA (DIV2K, điều kiện lý tưởng) | 28,5 | 0,85 | ~0,18 |

---

## 📚 Tài Liệu Tham Khảo

1. Zhang, R. et al. (2016). *Colorful Image Colorization.* ECCV 2016. [arXiv:1603.08511](https://arxiv.org/abs/1603.08511)
2. Wang, X. et al. (2021). *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.* ICCVW 2021. [arXiv:2107.10833](https://arxiv.org/abs/2107.10833)
3. Wang, X. et al. (2021). *Towards Real-World Blind Face Restoration with Generative Facial Prior (GFPGAN).* CVPR 2021. [arXiv:2101.04061](https://arxiv.org/abs/2101.04061)
4. Zhang, R. et al. (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).* CVPR 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924)

---

## 👥 Nhóm Thực Hiện

- Đồ án môn **Thị Giác Máy Tính** (Computer Vision)
- Thời gian: Tháng 01 – 04/2026

---

## 📝 License

MIT License
