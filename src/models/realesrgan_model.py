"""
Real-ESRGAN Model Wrapper
Cung cấp interface đơn giản để sử dụng Real-ESRGAN cho Super Resolution và Denoising
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch

# Real-ESRGAN imports
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REALESRGAN_AVAILABLE = True
except ImportError:
    REALESRGAN_AVAILABLE = False
    print("Warning: Real-ESRGAN chưa được cài đặt. Chạy: pip install realesrgan")


class RealESRGANModel:
    """
    Wrapper class cho Real-ESRGAN model
    
    Hỗ trợ:
    - Super Resolution 2x, 4x
    - Denoising
    - Tile-based processing cho ảnh lớn
    """
    
    # Các pre-trained models có sẵn
    MODELS = {
        "RealESRGAN_x4plus": {
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            "scale": 4,
            "num_block": 23
        },
        "RealESRGAN_x2plus": {
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            "scale": 2,
            "num_block": 23
        },
        "RealESRGAN_x4plus_anime_6B": {
            "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
            "scale": 4,
            "num_block": 6
        }
    }
    
    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        weights_dir: str = "weights",
        device: str = None,
        tile_size: int = 400,
        tile_pad: int = 10,
        denoise_strength: float = 0.5,
        half_precision: bool = True
    ):
        """
        Khởi tạo Real-ESRGAN model
        
        Args:
            model_name: Tên model (RealESRGAN_x4plus, RealESRGAN_x2plus, etc.)
            weights_dir: Thư mục chứa model weights
            device: Device để chạy model (cuda/cpu). None = auto detect
            tile_size: Kích thước tile cho ảnh lớn
            tile_pad: Padding giữa các tiles
            denoise_strength: Độ mạnh khử nhiễu (0.0 - 1.0)
            half_precision: Sử dụng FP16 để tăng tốc
        """
        if not REALESRGAN_AVAILABLE:
            raise RuntimeError("Real-ESRGAN chưa được cài đặt!")
            
        self.model_name = model_name
        self.weights_dir = weights_dir
        self.tile_size = tile_size
        self.tile_pad = tile_pad
        self.denoise_strength = denoise_strength
        self.half_precision = half_precision
        
        # Auto detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        # Load model
        self._load_model()
        
    def _load_model(self):
        """Load Real-ESRGAN model với pre-trained weights"""
        if self.model_name not in self.MODELS:
            raise ValueError(f"Model '{self.model_name}' không được hỗ trợ. "
                           f"Các models có sẵn: {list(self.MODELS.keys())}")
        
        model_info = self.MODELS[self.model_name]
        self.scale = model_info["scale"]
        
        # Tạo RRDBNet architecture
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=model_info["num_block"],
            num_grow_ch=32,
            scale=self.scale
        )
        
        # Đường dẫn weight file
        weight_path = os.path.join(self.weights_dir, f"{self.model_name}.pth")
        
        # Tạo RealESRGANer
        # [FIX BUG-C1] dni_weight chỉ hỗ trợ cho x4plus
        dni = self.denoise_strength if self.model_name == "RealESRGAN_x4plus" else None
        self.upsampler = RealESRGANer(
            scale=self.scale,
            model_path=weight_path,
            dni_weight=dni,
            model=model,
            tile=self.tile_size,
            tile_pad=self.tile_pad,
            pre_pad=0,
            half=self.half_precision and self.device == "cuda",
            gpu_id=0 if self.device == "cuda" else None
        )
        
        print(f"✓ Đã load model {self.model_name} trên {self.device.upper()}")
        
    def enhance(self, input_image, outscale: float = None):
        """
        Enhance ảnh với Real-ESRGAN
        
        Args:
            input_image: Có thể là:
                - str: Đường dẫn file ảnh
                - numpy.ndarray: Ảnh BGR (OpenCV format)
                - PIL.Image: Ảnh PIL
            outscale: Scale factor cuối cùng. None = sử dụng model scale
            
        Returns:
            numpy.ndarray: Ảnh đã enhance (BGR format)
        """
        # Convert input sang numpy array BGR
        if isinstance(input_image, str):
            # Load từ file
            img = cv2.imread(input_image, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Không thể đọc ảnh từ {input_image}")
        elif isinstance(input_image, Image.Image):
            # Convert PIL to OpenCV BGR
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
            
        # Set output scale
        if outscale is None:
            outscale = self.scale
            
        # Enhanced với Real-ESRGAN
        try:
            output, _ = self.upsampler.enhance(img, outscale=outscale)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("⚠️ Hết bộ nhớ GPU, thử giảm tile_size...")
                # [FIX BUG-M3] Clear VRAM cache trước khi retry
                torch.cuda.empty_cache()
                self.upsampler.tile = self.tile_size // 2
                try:
                    output, _ = self.upsampler.enhance(img, outscale=outscale)
                except RuntimeError:
                    torch.cuda.empty_cache()
                    self.upsampler.tile = self.tile_size // 4
                    output, _ = self.upsampler.enhance(img, outscale=outscale)
                finally:
                    self.upsampler.tile = self.tile_size  # Reset
            else:
                raise e
                
        return output
    
    def enhance_pil(self, input_image, outscale: float = None) -> Image.Image:
        """
        Enhance ảnh và trả về PIL Image
        
        Args:
            input_image: Input ảnh (path, numpy, hoặc PIL)
            outscale: Scale factor
            
        Returns:
            PIL.Image: Ảnh đã enhance
        """
        output = self.enhance(input_image, outscale)
        # Convert BGR to RGB và tạo PIL Image
        output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return Image.fromarray(output_rgb)
    
    def save(self, input_image, output_path: str, outscale: float = None):
        """
        Enhance và lưu ảnh
        
        Args:
            input_image: Input ảnh
            output_path: Đường dẫn lưu output
            outscale: Scale factor
        """
        output = self.enhance(input_image, outscale)
        cv2.imwrite(output_path, output)
        print(f"✓ Đã lưu ảnh enhanced tại: {output_path}")
        
    @property
    def model_scale(self) -> int:
        """Trả về scale factor của model hiện tại"""
        return self.scale
    
    def set_denoise_strength(self, strength: float):
        """
        Cập nhật denoise strength
        
        Args:
            strength: Giá trị từ 0.0 (không denoise) đến 1.0 (denoise mạnh)
        """
        new_strength = max(0.0, min(1.0, strength))
        # [FIX BUG-L4] Chỉ reload nếu giá trị thay đổi và model hỗ trợ
        if new_strength != self.denoise_strength and self.model_name == "RealESRGAN_x4plus":
            self.denoise_strength = new_strength
            self._load_model()
        else:
            self.denoise_strength = new_strength


# Singleton instance để tái sử dụng
_model_cache = {}

def get_realesrgan_model(model_name: str = "RealESRGAN_x4plus", **kwargs) -> RealESRGANModel:
    """
    Lấy hoặc tạo Real-ESRGAN model instance (singleton pattern)
    
    Args:
        model_name: Tên model
        **kwargs: Các tham số khác cho RealESRGANModel
        
    Returns:
        RealESRGANModel instance
    """
    cache_key = f"{model_name}_{kwargs.get('denoise_strength', 0.5)}"
    
    if cache_key not in _model_cache:
        _model_cache[cache_key] = RealESRGANModel(model_name=model_name, **kwargs)
        
    return _model_cache[cache_key]
