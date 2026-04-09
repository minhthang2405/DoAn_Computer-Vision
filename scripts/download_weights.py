"""
Script tải pre-trained weights cho các models
"""

import os
import sys
import requests
from tqdm import tqdm
from pathlib import Path


# URLs của các pre-trained models
MODELS = {
    # Real-ESRGAN models
    "RealESRGAN_x4plus.pth": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "size_mb": 67
    },
    "RealESRGAN_x2plus.pth": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "size_mb": 67
    },
    
    # GFPGAN models
    "GFPGANv1.4.pth": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "size_mb": 348
    },
    
    # Face detection model (required by GFPGAN)
    "detection_Resnet50_Final.pth": {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        "size_mb": 109
    },
    
    # Face parsing model
    "parsing_parsenet.pth": {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
        "size_mb": 85
    }
}


def download_file(url: str, save_path: str, desc: str = None):
    """
    Tải file với progress bar
    
    Args:
        url: URL để tải
        save_path: Đường dẫn lưu file
        desc: Mô tả hiển thị
    """
    response = requests.get(url, stream=True)
    response.raise_for_status()  # Raise nếu 4xx/5xx
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    
    with open(save_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=desc or "Downloading") as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def download_all_weights(weights_dir: str = "weights", models: list = None):
    """
    Tải tất cả pre-trained weights
    
    Args:
        weights_dir: Thư mục lưu weights
        models: List tên models cần tải. None = tất cả
    """
    weights_path = Path(weights_dir)
    weights_path.mkdir(parents=True, exist_ok=True)
    
    # Tạo thư mục cho facexlib
    facexlib_path = weights_path / "facexlib"
    facexlib_path.mkdir(exist_ok=True)
    
    print("\n" + "="*60)
    print("📥 Tải Pre-trained Weights")
    print("="*60)
    
    total_size = sum(m["size_mb"] for m in MODELS.values())
    print(f"📊 Tổng dung lượng cần tải: ~{total_size} MB")
    print("="*60 + "\n")
    
    for model_name, info in MODELS.items():
        if models and model_name not in models:
            continue
            
        # Xác định thư mục lưu
        if "detection" in model_name or "parsing" in model_name:
            save_path = facexlib_path / model_name
        else:
            save_path = weights_path / model_name
        
        if save_path.exists():
            actual_mb = save_path.stat().st_size / (1024 * 1024)
            expected_mb = info['size_mb']
            if actual_mb >= expected_mb * 0.9:  # Cho phép 10% sai số
                print(f"✓ {model_name} đã tồn tại ({actual_mb:.1f} MB), bỏ qua.")
                continue
            else:
                print(f"⚠️ {model_name} bị incomplete ({actual_mb:.1f}/{expected_mb} MB), tải lại...")
            
        print(f"\n📥 Đang tải: {model_name} (~{info['size_mb']} MB)")
        
        try:
            download_file(info["url"], str(save_path), model_name)
            print(f"✓ Đã tải xong: {model_name}")
        except Exception as e:
            print(f"✗ Lỗi tải {model_name}: {e}")
            
    print("\n" + "="*60)
    print("✅ Hoàn tất tải weights!")
    print("="*60 + "\n")


def verify_weights(weights_dir: str = "weights"):
    """
    Kiểm tra các weights đã được tải
    
    Args:
        weights_dir: Thư mục chứa weights
    """
    weights_path = Path(weights_dir)
    
    print("\n" + "="*60)
    print("🔍 Kiểm tra Pre-trained Weights")
    print("="*60)
    
    all_ok = True
    
    for model_name, info in MODELS.items():
        if "detection" in model_name or "parsing" in model_name:
            file_path = weights_path / "facexlib" / model_name
        else:
            file_path = weights_path / model_name
            
        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"  ✓ {model_name}: {size_mb:.1f} MB")
        else:
            print(f"  ✗ {model_name}: KHÔNG TÌM THẤY")
            all_ok = False
            
    print("="*60)
    
    if all_ok:
        print("✅ Tất cả weights đã sẵn sàng!")
    else:
        print("⚠️ Một số weights bị thiếu. Chạy script để tải.")
        
    print("="*60 + "\n")
    
    return all_ok


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Tải pre-trained weights")
    parser.add_argument(
        "--weights-dir", 
        type=str, 
        default="weights",
        help="Thư mục lưu weights"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Chỉ kiểm tra, không tải"
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        help="Chỉ tải các models cụ thể"
    )
    
    args = parser.parse_args()
    
    if args.verify_only:
        verify_weights(args.weights_dir)
    else:
        download_all_weights(args.weights_dir, args.models)
        verify_weights(args.weights_dir)


if __name__ == "__main__":
    main()
