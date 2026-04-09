# Old Photo Restoration & Enhancement System

**Automatic colorization, 4x super-resolution, and blind face restoration for historical Vietnamese war photographs using a 3-model deep learning pipeline.**

---

## Results

| Metric | Value | Threshold | Assessment |
|--------|-------|-----------|------------|
| **PSNR** | **26.6 dB** | > 25 dB | Passed |
| **SSIM** | **0.872** | > 0.85 | Excellent |
| **LPIPS** | **0.282** | < 0.30 | Perceptually indistinguishable from ground truth |

Fine-tuning on ViCoW improved **+3.1 dB PSNR**, **+0.132 SSIM**, and **-0.138 LPIPS** over the generic pre-trained model.

---

## Pipeline Architecture

```
Old photo (B&W, blurry, noisy)
        |
        v
+---------------------------+
| 1. Zhang Colorization     |  Automatic colorization (CIE LAB, 313-bin softmax)
|    (ECCV 2016)            |
+-----------+---------------+
            v
+---------------------------+
| 2. Real-ESRGAN            |  4x Super-Resolution + Denoising
|    (ICCVW 2021)           |  Fine-tuned on ViCoW dataset
|    RRDBNet, 23 blocks     |  Spatial Tiling 400px
+-----------+---------------+
            v
+---------------------------+
| 3. GFPGAN v1.4            |  Blind Face Restoration
|    (CVPR 2021)            |  StyleGAN2 Prior + CS-SFT fusion
+-----------+---------------+
            v
   Restored image (color, sharp, 4x)
```

---

## Key Features

- **Automatic Colorization** — Zhang Colorization converts B&W photos to natural color using CIE LAB space with 313-bin classification and Annealed-Mean decoding (T=0.38).
- **4x Super-Resolution** — Real-ESRGAN with 23 RRDB blocks (no BatchNorm), fine-tuned on Vietnamese war photographs using High-Order Degradation modeling.
- **Blind Face Restoration** — GFPGAN v1.4 restores facial details (eyes, nose, mouth) using pre-trained StyleGAN2 generative prior with CS-SFT feature fusion.
- **Web Demo** — Gradio-based interface with before/after comparison and adjustable parameters.
- **Quantitative Evaluation** — PSNR, SSIM, LPIPS metrics validated on Kaggle with dual T4 GPUs.

---

## Technologies

| Component | Technology |
|-----------|-----------|
| Framework | PyTorch >= 2.0 |
| Super-Resolution | Real-ESRGAN (BasicSR + RRDBNet) |
| Face Restoration | GFPGAN v1.4 (StyleGAN2 Prior) |
| Colorization | Zhang et al. (OpenCV DNN + Caffe) |
| Evaluation | LPIPS, scikit-image (PSNR, SSIM) |
| Web Interface | Gradio >= 4.0 |
| Training Platform | Kaggle — Tesla T4 x2 GPU |
| Dataset | ViCoW — 1,896 Vietnamese war photo pairs |

---

## Project Structure

```
DoAn_Computer-Vision/
├── src/
│   ├── models/
│   │   ├── pipeline.py           # Main 3-model pipeline
│   │   ├── realesrgan_model.py   # Real-ESRGAN wrapper
│   │   ├── gfpgan_model.py       # GFPGAN v1.4 wrapper
│   │   └── colorizer.py          # Zhang Colorization wrapper
│   ├── data/
│   │   └── dataset.py            # Dataset & Degradation pipeline
│   └── utils/
│       ├── metrics.py            # PSNR, SSIM, LPIPS evaluation
│       └── image_utils.py        # Image processing utilities
├── app/
│   └── web_app.py                # Gradio Web Demo
├── scripts/
│   └── download_weights.py       # Download pre-trained weights
├── notebooks/
│   ├── Image_Restoration_Kaggle.ipynb   # Training & Evaluation
│   └── Image_Restoration_Colab.ipynb    # Colab version
├── Kaggle_AI_Restoration.ipynb   # Quick Kaggle demo
├── config.yaml
├── requirements.txt
├── run_demo.py                   # Entry point for web demo
└── README.md
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/minhthang2405/DoAn_Computer-Vision.git
cd DoAn_Computer-Vision
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download pre-trained weights
```bash
python scripts/download_weights.py
```

This downloads the following into `weights/`:
- `RealESRGAN_x4plus.pth` (64 MB)
- `GFPGANv1.4.pth` (349 MB)
- `colorization/` — deploy.prototxt, v2.caffemodel, pts_in_hull.npy

### 4. Run the Web Demo
```bash
python run_demo.py
```
Open your browser at **http://localhost:7860**

### 5. Use via Python API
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

## Dataset: ViCoW

**ViCoW** (Vietnam Colorization & War imagery) — extracted from 4 Vietnamese historical war documentaries.

| Split | Images | Ratio | Purpose |
|-------|--------|-------|---------|
| Train | 1,205 | 63.6% | Fine-tune Real-ESRGAN |
| Validation | 71 | 3.7% | Per-epoch evaluation |
| Test | 166 | 8.8% | Final metrics |
| Purged Gap | 454 | 23.9% | Prevent temporal data leakage |

**Anti-leakage strategy:** Chronological Split with 30-frame Purging Gap at each boundary (~1.25s at 24fps), ensuring zero temporal cross-contamination between splits.

Dataset: [ViCoW on Kaggle](https://www.kaggle.com/datasets/rhythmgc/vietnamfilmframe)

---

## Training Results

| Epoch | Train Loss | Val PSNR (dB) | Status |
|-------|-----------|---------------|--------|
| 1 | 0.0697 | 28.70 | Checkpoint #1 |
| 3 | 0.0596 | 28.97 | Checkpoint #3 |
| 6 | 0.0556 | 29.02 | Checkpoint #4 |
| **9** | **0.0523** | **29.02** | **Best** |
| 10 | 0.0529 | 29.02 | — |

- Platform: Kaggle Tesla T4 x2 GPU (16 GB VRAM each)
- Fine-tuning time: ~14 minutes for 10 epochs
- Inference speed: **0.38 s/image** with Spatial Tiling 400px
- Precision: FP16/FP32 dynamic switching

---

## Comparison with Other Methods

| Method | PSNR (dB) | SSIM | LPIPS |
|--------|-----------|------|-------|
| Bicubic Interpolation | 19.2 | 0.63 | — |
| SRCNN (2014) | 22.1 | 0.70 | — |
| Real-ESRGAN Generic (no fine-tune) | 23.5 | 0.74 | ~0.42 |
| **Ours (Fine-tuned on ViCoW)** | **26.6** | **0.872** | **0.282** |
| SOTA (DIV2K, ideal conditions) | 28.5 | 0.85 | ~0.18 |

---

## References

1. Zhang, R. et al. (2016). *Colorful Image Colorization.* ECCV 2016. [arXiv:1603.08511](https://arxiv.org/abs/1603.08511)
2. Wang, X. et al. (2021). *Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.* ICCVW 2021. [arXiv:2107.10833](https://arxiv.org/abs/2107.10833)
3. Wang, X. et al. (2021). *Towards Real-World Blind Face Restoration with Generative Facial Prior.* CVPR 2021. [arXiv:2101.04061](https://arxiv.org/abs/2101.04061)
4. Zhang, R. et al. (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924)

---

## License

MIT License
