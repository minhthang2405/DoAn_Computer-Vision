"""
GFPGAN Model Wrapper
Cung cấp interface để phục hồi khuôn mặt trong ảnh cũ/hư hỏng
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch

# GFPGAN imports
try:
    from gfpgan import GFPGANer
    GFPGAN_AVAILABLE = True
except ImportError:
    GFPGAN_AVAILABLE = False
    print("Warning: GFPGAN chưa được cài đặt. Chạy: pip install gfpgan")


class GFPGANModel:
    """
    Wrapper class cho GFPGAN model - Face Restoration
    
    Chức năng:
    - Phát hiện khuôn mặt trong ảnh
    - Phục hồi chi tiết khuôn mặt (mắt, mũi, miệng, da)
    - Blend kết quả với background
    """
    
    # Pre-trained models
    MODELS = {
        "GFPGANv1.4": {
            "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        },
        "GFPGANv1.3": {
            "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
        },
        "RestoreFormer": {
            "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth",
        }
    }
    
    def __init__(
        self,
        model_name: str = "GFPGANv1.4",
        weights_dir: str = "weights",
        device: str = None,
        upscale: int = 2,
        bg_upsampler = None,
        channel_multiplier: int = 2
    ):
        """
        Khởi tạo GFPGAN model
        
        Args:
            model_name: Tên model (GFPGANv1.4, GFPGANv1.3, RestoreFormer)
            weights_dir: Thư mục chứa weights
            device: Device (cuda/cpu). None = auto detect
            upscale: Hệ số upscale cho output
            bg_upsampler: Background upsampler (RealESRGAN instance)
            channel_multiplier: Multiplier cho channels
        """
        if not GFPGAN_AVAILABLE:
            raise RuntimeError("GFPGAN chưa được cài đặt!")
            
        self.model_name = model_name
        self.weights_dir = weights_dir
        self.upscale = upscale
        self.bg_upsampler = bg_upsampler
        self.channel_multiplier = channel_multiplier
        
        # Auto detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        # Load model
        self._load_model()
        
    def _load_model(self):
        """Load GFPGAN model"""
        if self.model_name not in self.MODELS:
            raise ValueError(f"Model '{self.model_name}' không được hỗ trợ. "
                           f"Các models: {list(self.MODELS.keys())}")
        
        # Đường dẫn weight
        weight_path = os.path.join(self.weights_dir, f"{self.model_name}.pth")
        
        # Xác định arch dựa trên model
        if "RestoreFormer" in self.model_name:
            arch = "RestoreFormer"
        else:
            arch = "clean"
            
        # Tạo GFPGANer
        self.restorer = GFPGANer(
            model_path=weight_path,
            upscale=self.upscale,
            arch=arch,
            channel_multiplier=self.channel_multiplier,
            bg_upsampler=self.bg_upsampler
        )
        
        print(f"✓ Đã load GFPGAN model {self.model_name}")
        
    def enhance(
        self, 
        input_image, 
        has_aligned: bool = False,
        only_center_face: bool = False,
        paste_back: bool = True,
        weight: float = 0.5
    ):
        """
        Enhance khuôn mặt trong ảnh
        
        Args:
            input_image: Input ảnh (path, numpy BGR, hoặc PIL)
            has_aligned: True nếu ảnh đã được align (crop chỉ có mặt)
            only_center_face: Chỉ xử lý khuôn mặt ở trung tâm
            paste_back: Paste kết quả lại vào ảnh gốc
            weight: Trọng số blend (0=gốc, 1=restored)
            
        Returns:
            Tuple của (cropped_faces, restored_faces, restored_img)
        """
        # Convert input
        if isinstance(input_image, str):
            img = cv2.imread(input_image, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Không thể đọc ảnh từ {input_image}")
        elif isinstance(input_image, Image.Image):
            img = np.array(input_image)
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif isinstance(input_image, np.ndarray):
            img = input_image.copy()
            if img.dtype in [np.float32, np.float64]:
                img = np.clip(img * 255, 0, 255).astype(np.uint8)
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            raise TypeError(f"Không hỗ trợ input type: {type(input_image)}")
            
        # Enhance với GFPGAN
        cropped_faces, restored_faces, restored_img = self.restorer.enhance(
            img,
            has_aligned=has_aligned,
            only_center_face=only_center_face,
            paste_back=paste_back,
            weight=weight
        )
        
        return cropped_faces, restored_faces, restored_img
    
    def enhance_image(self, input_image, **kwargs) -> np.ndarray:
        """
        Enhance và trả về ảnh hoàn chỉnh
        
        Args:
            input_image: Input ảnh
            **kwargs: Tham số cho enhance()
            
        Returns:
            numpy.ndarray: Ảnh đã restore (BGR)
        """
        _, _, restored_img = self.enhance(input_image, **kwargs)
        return restored_img
    
    def enhance_pil(self, input_image, **kwargs) -> Image.Image:
        """
        Enhance và trả về PIL Image
        
        Args:
            input_image: Input ảnh
            **kwargs: Tham số cho enhance()
            
        Returns:
            PIL.Image: Ảnh đã restore
        """
        restored_img = self.enhance_image(input_image, **kwargs)
        restored_rgb = cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(restored_rgb)
    
    def enhance_faces_only(self, input_image) -> list:
        """
        Chỉ trích xuất và restore các khuôn mặt
        
        Args:
            input_image: Input ảnh
            
        Returns:
            List các khuôn mặt đã restore (numpy arrays)
        """
        _, restored_faces, _ = self.enhance(input_image, paste_back=False)
        return restored_faces
    
    def count_faces(self, input_image) -> int:
        """
        Đếm số khuôn mặt trong ảnh
        
        Args:
            input_image: Input ảnh
            
        Returns:
            Số lượng khuôn mặt phát hiện được
        """
        cropped_faces, _, _ = self.enhance(input_image, paste_back=False)
        return len(cropped_faces)
    
    def save(self, input_image, output_path: str, **kwargs):
        """
        Enhance và lưu ảnh
        
        Args:
            input_image: Input ảnh
            output_path: Đường dẫn lưu
            **kwargs: Tham số enhance
        """
        restored_img = self.enhance_image(input_image, **kwargs)
        cv2.imwrite(output_path, restored_img)
        print(f"✓ Đã lưu ảnh tại: {output_path}")
        
    def set_bg_upsampler(self, upsampler):
        """
        Set background upsampler (thường là Real-ESRGAN)
        
        Args:
            upsampler: Upsampler instance
        """
        self.bg_upsampler = upsampler
        self.restorer.bg_upsampler = upsampler


# Singleton cache
_gfpgan_cache = {}

def get_gfpgan_model(model_name: str = "GFPGANv1.4", **kwargs) -> GFPGANModel:
    """
    Lấy hoặc tạo GFPGAN model instance
    
    Args:
        model_name: Tên model
        **kwargs: Tham số khác
        
    Returns:
        GFPGANModel instance
    """
    if model_name not in _gfpgan_cache:
        _gfpgan_cache[model_name] = GFPGANModel(model_name=model_name, **kwargs)
        
    return _gfpgan_cache[model_name]
