#!/usr/bin/env python3
"""
🖼️ Phục Hồi Ảnh Cũ — Quick Launcher

Chạy:
    python run_demo.py              # Default: port 7860
    python run_demo.py --port 8080  # Custom port
    python run_demo.py --share      # Tạo public link (Gradio share)
    python run_demo.py --cpu        # Ép chạy CPU (không dùng GPU)

Yêu cầu:
    pip install -r requirements.txt
    Weights tải vào thư mục weights/ (xem README.md)
"""

import argparse
import os
import sys
from pathlib import Path


def check_environment():
    """Kiểm tra môi trường trước khi chạy"""
    root = Path(__file__).parent
    weights_dir = root / "weights"

    print()
    print("🔍 Kiểm tra môi trường...")
    print()

    # ── Check Python packages ──
    required = {
        "torch": "torch",
        "cv2": "opencv-python",
        "gradio": "gradio",
        "numpy": "numpy",
        "PIL": "Pillow",
    }

    missing = []
    for module, package in required.items():
        try:
            __import__(module)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} — chưa cài!")
            missing.append(package)

    # Optional packages (for full pipeline)
    optional = {
        "basicsr": "basicsr",
        "realesrgan": "realesrgan",
        "gfpgan": "gfpgan",
        "facexlib": "facexlib",
    }

    print()
    print("  📦 AI packages (optional):")
    for module, package in optional.items():
        try:
            __import__(module)
            print(f"    ✅ {package}")
        except ImportError:
            print(f"    ⚠️  {package} — chưa cài (demo mode sẽ dùng fallback)")

    if missing:
        print()
        print(f"  ❌ Thiếu packages: {', '.join(missing)}")
        print(f"  → Chạy: pip install {' '.join(missing)}")
        print()
        return False

    # ── Check weights ──
    print()
    print("  📂 Model weights:")

    weight_files = {
        "RealESRGAN_x4plus.pth": ("Real-ESRGAN 4×", True),
        "GFPGANv1.4.pth": ("GFPGAN v1.4", False),
    }

    all_required_found = True
    for filename, (desc, required_flag) in weight_files.items():
        path = weights_dir / filename
        if path.exists():
            size_mb = path.stat().st_size / 1e6
            print(f"    ✅ {filename} ({size_mb:.0f} MB) — {desc}")
        else:
            tag = "BẮT BUỘC" if required_flag else "tùy chọn"
            print(f"    {'❌' if required_flag else '⚠️'}  {filename} — {desc} [{tag}]")
            if required_flag:
                all_required_found = False

    if not all_required_found:
        print()
        print("  ❌ Thiếu model weights bắt buộc!")
        print("  → Tải từ: https://github.com/xinntao/Real-ESRGAN/releases")
        print(f"  → Đặt vào: {weights_dir}")
        print()

    # ── Check GPU ──
    print()
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  🟢 GPU: {name} ({vram:.1f} GB VRAM)")
        else:
            print("  🟡 Không có GPU — sẽ chạy trên CPU (chậm hơn)")
    except ImportError:
        print("  🔴 PyTorch chưa cài — không thể check GPU")

    print()
    return True


def main():
    parser = argparse.ArgumentParser(
        description="🖼️ Phục Hồi Ảnh Cũ — Web Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
    python run_demo.py                  # Chạy mặc định
    python run_demo.py --port 8080      # Đổi port
    python run_demo.py --share          # Tạo public URL
    python run_demo.py --cpu            # Không dùng GPU
        """,
    )

    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Tạo public link qua Gradio")
    parser.add_argument("--cpu", action="store_true", help="Ép chạy CPU (bỏ qua GPU)")
    parser.add_argument("--skip-check", action="store_true", help="Bỏ qua kiểm tra môi trường")

    args = parser.parse_args()

    # Force CPU nếu yêu cầu
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print("🟡 Đã ép chạy CPU mode.")

    # Check environment
    if not args.skip_check:
        ok = check_environment()
        if not ok:
            print("⚠️ Môi trường chưa đầy đủ. Chạy với --skip-check để bỏ qua.")
            sys.exit(1)

    # Launch app
    from app.web_app import main as app_main
    app_main(share=args.share, port=args.port)


if __name__ == "__main__":
    main()
