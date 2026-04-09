"""
Gradio Web Demo — Hệ Thống Phục Hồi Ảnh Cũ
Giao diện web đẹp cho demo tăng nét ảnh mờ bằng AI

Chạy: python run_demo.py
"""

import os
import sys
import time
import traceback
from pathlib import Path

# Thêm root vào path
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

import socket
import gradio as gr
import numpy as np
from PIL import Image
import cv2

def get_local_ip():
    """Lấy địa chỉ IP thực của máy ảo (LAN IP)"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

# ─── Import AI Models ────────────────────────────────────────────────────────
MODELS_AVAILABLE = False
IMPORT_ERROR = ""

try:
    from src.models.pipeline import ImageRestorationPipeline
    MODELS_AVAILABLE = True
except ImportError as e:
    IMPORT_ERROR = str(e)
    print(f"Không thể import AI models: {e}")

# ─── Global State ─────────────────────────────────────────────────────────────
pipeline = None
_init_status = {"loaded": False, "error": None, "device": "unknown"}


def get_device_info():
    """Lấy thông tin GPU/CPU"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            return f"GPU: {gpu_name} ({vram:.1f} GB VRAM)"
        else:
            return "CPU Mode (không có GPU — xử lý sẽ chậm hơn)"
    except ImportError:
        return "PyTorch chưa cài đặt"


def initialize_pipeline(upscale=4, face_enhance=True, colorize=True, denoise=0.5):
    """Khởi tạo AI pipeline (singleton)"""
    global pipeline, _init_status

    if not MODELS_AVAILABLE:
        _init_status = {"loaded": False, "error": f"Import error: {IMPORT_ERROR}"}
        return _init_status

    weights_dir = str(ROOT_DIR / "weights")

    try:
        start = time.time()
        pipeline = ImageRestorationPipeline(
            upscale_factor=upscale,
            face_enhance=face_enhance,
            colorize=colorize,
            denoise_strength=denoise,
            weights_dir=weights_dir,
            tile_size=400,
        )
        elapsed = time.time() - start
        _init_status = {
            "loaded": True,
            "elapsed": f"{elapsed:.1f}s",
            "status": pipeline.status,
        }
        return _init_status
    except Exception as e:
        _init_status = {"loaded": False, "error": str(e)}
        traceback.print_exc()
        return _init_status


# ─── Core Processing ─────────────────────────────────────────────────────────

def restore_image(
    input_image,
    upscale_factor,
    face_enhance,
    colorize,
    denoise_strength,
    progress=gr.Progress(),
):
    """
    Xử lý restore ảnh với AI pipeline

    Returns: (before_image, after_image, info_markdown)
    """
    global pipeline

    if input_image is None:
        gr.Warning("Vui lòng upload ảnh trước khi xử lý!")
        return None, None, "Chưa có ảnh đầu vào."

    upscale_factor = int(upscale_factor)
    t_start = time.time()

    # ── Step 1: Khởi tạo model ──
    progress(0.05, desc="Đang khởi tạo AI models...")

    need_reinit = (
        pipeline is None
        or pipeline.upscale_factor != upscale_factor
        or pipeline.face_enhance != face_enhance
        or getattr(pipeline, 'colorize', False) != colorize
    )
    if need_reinit:
        status = initialize_pipeline(upscale_factor, face_enhance, colorize, denoise_strength)
        if not status.get("loaded"):
            err = status.get("error", "Unknown error")
            return None, None, f"**Lỗi khởi tạo model:** {err}"

    # ── Step 2: Chuẩn bị ảnh ──
    progress(0.15, desc="Đang chuẩn bị ảnh...")

    img = np.array(input_image) if not isinstance(input_image, np.ndarray) else input_image

    # Handle different channel formats
    if len(img.shape) == 2:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif img.shape[2] == 3:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img

    h_in, w_in = img_bgr.shape[:2]

    # ── Step 3: AI Processing ──
    progress(0.25, desc="AI đang xử lý...")

    try:
        result_bgr = pipeline.restore(img_bgr, detect_faces=face_enhance)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # Retry with lower tile
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            return None, None, "**Hết bộ nhớ GPU.** Thử giảm kích thước ảnh hoặc dùng upscale 2×."
        raise

    progress(0.90, desc="Hoàn tất xử lý...")

    # ── Step 4: Convert output ──
    result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    h_out, w_out = result_rgb.shape[:2]

    t_elapsed = time.time() - t_start

    # ── Build info ──
    megapixel_in = (h_in * w_in) / 1e6
    megapixel_out = (h_out * w_out) / 1e6

    info = f"""### Xử lý thành công!

| Thông số | Giá trị |
|----------|---------|
| Thời gian | **{t_elapsed:.1f} giây** |
| Ảnh gốc | {w_in} × {h_in} ({megapixel_in:.2f} MP) |
| Ảnh output | {w_out} × {h_out} ({megapixel_out:.2f} MP) |
| Upscale | **{upscale_factor}×** |
| Phục hồi mặt | {'Có' if face_enhance else 'Không'} |
| Tô màu (Colorize) | {'Có' if colorize else 'Không'} |
| Denoise | {denoise_strength} |
| Device | {get_device_info()} |
"""

    progress(1.0, desc="Hoàn tất!")

    # Return: before (RGB), after (RGB), info
    return img, result_rgb, info


def demo_restore(input_image, upscale_factor, face_enhance, colorize, denoise_strength, progress=gr.Progress()):
    """Fallback demo mode khi không có AI models"""
    if input_image is None:
        gr.Warning("Vui lòng upload ảnh!")
        return None, None, "Chưa có ảnh đầu vào."

    progress(0.3, desc="Demo mode — xử lý cơ bản...")

    img = np.array(input_image) if not isinstance(input_image, np.ndarray) else input_image
    h, w = img.shape[:2]
    factor = int(upscale_factor)

    # Simple bicubic upscale + detail enhance
    new_h, new_w = h * factor, w * factor
    result = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Mild sharpening
    try:
        result = cv2.detailEnhance(result, sigma_s=10, sigma_r=0.15)
    except Exception:
        pass

    info = f"""### Demo Mode (Không có AI models)

| Thông số | Giá trị |
|----------|---------|
| Ảnh gốc | {w} × {h} |
| Ảnh output | {new_w} × {new_h} |
| Tăng nét | {factor}× (Bicubic) |
| Tô màu | {'' if colorize else ''} (Demo không áp dụng được) |

> **Lưu ý:** Đây chỉ là resize cơ bản. Để sử dụng AI thực sự:
> 1. Cài đặt: `pip install -r requirements.txt`
> 2. Tải weights vào `weights/`
> 3. Chạy lại: `python run_demo.py`
"""

    return img, result, info


# ─── Premium CSS ──────────────────────────────────────────────────────────────

CSS = """
/* ── Basic Clean CSS ── */
body, .gradio-container {
    background-color: #ffffff;
    color: #333333;
    font-family: Arial, Helvetica, sans-serif;
}
/* Sửa lỗi hiển thị Progress bar đè lên chữ */
.progress-text, .progress-level {
    background-color: #ffffff !important;
}
/* Ẩn hoàn toàn thanh progress trên các ô text để tránh đè chữ */
#result-info .progress-text, #result-info .wrap, #result-info .progress-container {
    display: none !important;
}
#hero-header {
    text-align: center;
    padding: 15px;
    margin-bottom: 15px;
    background: #ffffff;
    border-bottom: 2px solid #e0e0e0;
}
#hero-header h1 {
    font-size: 1.8rem;
    font-weight: bold;
    color: #333333;
    margin: 0 0 10px 0;
}
#hero-header .subtitle {
    font-size: 1rem;
    color: #666666;
    margin: 0;
}
.badge-row {
    margin-top: 10px;
    display: flex;
    justify-content: center;
    gap: 10px;
}
.badge {
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 0.85rem;
    background: #f0f0f0;
    color: #333;
    border: 1px solid #ccc;
}
#restore-btn {
    background: #2196F3 !important;
    color: white !important;
    font-size: 1.1rem !important;
    font-weight: bold !important;
    border-radius: 4px !important;
    border: none !important;
}
#restore-btn:hover {
    background: #1976D2 !important;
}
#app-footer {
    text-align: center;
    padding: 20px 0;
    color: #777;
    font-size: 0.85rem;
    border-top: 1px solid #e0e0e0;
    margin-top: 20px;
}
"""


# ─── Build UI ─────────────────────────────────────────────────────────────────

def create_ui():
    """Build giao diện Gradio premium"""

    process_fn = restore_image if MODELS_AVAILABLE else demo_restore
    device_info = get_device_info()

    with gr.Blocks(
        css=CSS,
        title="Phục Hồi Ảnh Cũ — AI Demo",
        theme=gr.themes.Base(),
        js="""
        function() {
            document.body.classList.remove('dark');
            document.documentElement.classList.remove('dark');
            
            // Watch for changes and prevent dark mode
            const observer = new MutationObserver((mutations) => {
                mutations.forEach((mutation) => {
                    if (mutation.attributeName === 'class') {
                        if (document.documentElement.classList.contains('dark')) {
                            document.documentElement.classList.remove('dark');
                        }
                    }
                });
            });
            observer.observe(document.documentElement, { attributes: true });
        }
        """,
    ) as demo:

        # ── Hero Header ──
        mode_badge = "AI Mode" if MODELS_AVAILABLE else "Demo Mode"
        mode_color = "rgba(76,175,80,0.15)" if MODELS_AVAILABLE else "rgba(255,152,0,0.15)"
        mode_text_color = "#4caf50" if MODELS_AVAILABLE else "#ff9800"

        gr.HTML(f"""
        <div id="hero-header">
            <h1>Hệ Thống Phục Hồi Ảnh Cũ</h1>
            <p class="subtitle">Tự động làm nét, tăng độ phân giải & phục hồi khuôn mặt bằng AI</p>
            <div class="badge-row">
                <span class="badge" >{mode_badge}</span>
                <span class="badge">Real-ESRGAN</span>
                <span class="badge">Auto-Colorize</span>
                <span class="badge">Upscale 4×</span>
            </div>
        </div>
        """)

        with gr.Row(equal_height=False):

            # ── Left: Input + Settings ──
            with gr.Column(scale=4):
                input_image = gr.Image(
                    label="Upload ảnh cần phục hồi",
                    type="numpy",
                    height=420,
                    sources=["upload", "clipboard"],
                    elem_classes=["image-frame"],
                )

                with gr.Accordion("Cài Đặt Nâng Cao", open=False):
                    upscale_factor = gr.Radio(
                        choices=["2", "4"],
                        value="4",
                        label="Hệ số Upscale",
                        info="2× = nhanh · 4× = chất lượng cao",
                    )

                    face_enhance = gr.Checkbox(
                        value=True,
                        label="Phục hồi khuôn mặt (GFPGAN)",
                        info="Tái tạo chi tiết mắt, mũi, miệng",
                    )

                    colorize = gr.Checkbox(
                        value=True,
                        label="Tô màu ảnh trắng đen (Zhang ECCV16)",
                        info="Tự động thêm màu cho ảnh lịch sử B&W",
                    )

                    denoise_strength = gr.Slider(
                        minimum=0, maximum=1, value=0.5, step=0.1,
                        label="Độ mạnh khử nhiễu",
                        info="0 = giữ nguyên · 1 = khử tối đa",
                    )

                restore_btn = gr.Button(
                    "Phục Hồi Ảnh",
                    variant="primary",
                    size="lg",
                    elem_id="restore-btn",
                )

            # ── Right: Output ──
            with gr.Column(scale=5):
                output_image = gr.Image(
                    label="Kết quả phục hồi",
                    type="numpy",
                    format="jpeg",
                    height=420,
                    interactive=False,
                    elem_classes=["image-frame"],
                )

                result_info = gr.Markdown(
                    value=f"""### Sẵn sàng xử lý

{device_info}

**Hướng dẫn:**
1. Upload hoặc paste ảnh mờ/cũ vào ô bên trái
2. Điều chỉnh cài đặt (tùy chọn)
3. Nhấn **Phục Hồi Ảnh**
""",
                    elem_id="result-info",
                )

        # ── Before / After comparison (below) ──
        with gr.Accordion("So sánh Before / After", open=False):
            before_image = gr.Image(
                label="Ảnh gốc (Before)",
                type="numpy",
                format="jpeg",
                interactive=False,
                height=350,
            )

        # ── Footer ──
        gr.HTML("""
        <div id="app-footer">
            <p>Đồ Án Thị Giác Máy Tính — Phục Hồi Ảnh Lịch Sử Việt Nam</p>
            <p>Powered by <strong>Real-ESRGAN</strong> · <strong>GFPGAN v1.4</strong> · <strong>Gradio</strong></p>
        </div>
        """)

        # ── Event Handlers ──
        restore_btn.click(
            fn=process_fn,
            inputs=[input_image, upscale_factor, face_enhance, colorize, denoise_strength],
            outputs=[before_image, output_image, result_info],
            show_progress="minimal"
        )

    return demo


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(share=False, port=7860):
    """Khởi động web demo"""
    local_ip = get_local_ip()

    print()
    print("=" * 60)
    print("   HỆ THỐNG PHỤC HỒI ẢNH CŨ — WEB DEMO")
    print("=" * 60)
    print(f"  AI Models  : {'Ready' if MODELS_AVAILABLE else 'Not available'}")
    print(f"   Device     : {get_device_info()}")
    print(f"  URL        : http://{local_ip}:{port}")
    print("=" * 60)
    print()

    demo = create_ui()
    demo.launch(
        server_name=local_ip,
        server_port=port,
        share=share,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
