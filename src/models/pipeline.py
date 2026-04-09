"""
Image Restoration Pipeline
Tích hợp Real-ESRGAN và GFPGAN thành pipeline hoàn chỉnh
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import Union, Tuple, Optional
import yaml

from .realesrgan_model import RealESRGANModel, get_realesrgan_model, REALESRGAN_AVAILABLE
from .gfpgan_model import GFPGANModel, get_gfpgan_model, GFPGAN_AVAILABLE
from .colorizer import ImageColorizer


class ImageRestorationPipeline:
    """
    Pipeline tổng hợp cho phục hồi ảnh cũ
    
    Pipeline flow:
    1. Pre-processing: Resize, normalize
    2. Super Resolution + Denoising (Real-ESRGAN)
    3. Face Enhancement (GFPGAN) - optional
    4. Post-processing: Color correction
    """
    
    def __init__(
        self,
        upscale_factor: int = 4,
        face_enhance: bool = True,
        colorize: bool = False,
        denoise_strength: float = 0.5,
        weights_dir: str = "weights",
        device: str = None,
        tile_size: int = 400,
        config_path: str = None
    ):
        """
        Khởi tạo pipeline
        
        Args:
            upscale_factor: Hệ số upscale (2 hoặc 4)
            face_enhance: Có enhance khuôn mặt không
            denoise_strength: Độ mạnh khử nhiễu (0-1)
            weights_dir: Thư mục chứa model weights
            device: cuda/cpu/None(auto)
            tile_size: Kích thước tile cho ảnh lớn
            config_path: Đường dẫn file config.yaml
        """
        self.upscale_factor = upscale_factor
        self.face_enhance = face_enhance
        self.colorize = colorize
        self.denoise_strength = denoise_strength
        self.weights_dir = weights_dir
        self.tile_size = tile_size
        
        # Load config nếu có
        if config_path and os.path.exists(config_path):
            self._load_config(config_path)
            
        # Initialize models
        self._init_models(device)
        
    def _load_config(self, config_path: str):
        """Load configuration từ YAML file"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            
        model_config = config.get('model', {})
        self.upscale_factor = model_config.get('upscale_factor', self.upscale_factor)
        self.face_enhance = model_config.get('face_enhance', self.face_enhance)
        self.tile_size = model_config.get('tile_size', self.tile_size)
        
        realesrgan_config = config.get('realesrgan', {})
        self.denoise_strength = realesrgan_config.get('denoise_strength', self.denoise_strength)
        
        paths_config = config.get('paths', {})
        self.weights_dir = paths_config.get('weights_dir', self.weights_dir)
        
    def _init_models(self, device: str):
        """Khởi tạo các AI models"""
        # Chọn model dựa trên upscale factor
        if self.upscale_factor == 2:
            realesrgan_model = "RealESRGAN_x2plus"
        else:
            realesrgan_model = "RealESRGAN_x4plus"
            
        # Initialize Real-ESRGAN
        if REALESRGAN_AVAILABLE:
            try:
                self.realesrgan = RealESRGANModel(
                    model_name=realesrgan_model,
                    weights_dir=self.weights_dir,
                    device=device,
                    tile_size=self.tile_size,
                    denoise_strength=self.denoise_strength
                )
            except Exception as e:
                print(f"⚠️ Không thể load Real-ESRGAN: {e}")
                self.realesrgan = None
        else:
            self.realesrgan = None
            
        # Initialize GFPGAN nếu cần
        if self.face_enhance and GFPGAN_AVAILABLE:
            try:
                # Sử dụng Real-ESRGAN làm background upsampler
                bg_upsampler = self.realesrgan.upsampler if self.realesrgan else None
                
                self.gfpgan = GFPGANModel(
                    model_name="GFPGANv1.4",
                    weights_dir=self.weights_dir,
                    device=device,
                    upscale=self.upscale_factor,
                    bg_upsampler=bg_upsampler
                )
            except Exception as e:
                print(f"⚠️ Không thể load GFPGAN: {e}")
                self.gfpgan = None
        else:
            self.gfpgan = None
            
        # Initialize Colorizer nếu cần
        if self.colorize:
            try:
                self.colorizer = ImageColorizer(weights_dir=os.path.join(self.weights_dir, "colorization"))
            except Exception as e:
                print(f"⚠️ Không thể load Colorizer: {e}")
                self.colorizer = None
        else:
            self.colorizer = None
            
    def restore(
        self,
        input_image: Union[str, np.ndarray, Image.Image],
        detect_faces: bool = True,
        face_weight: float = 0.5,
        return_intermediate: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
        """
        Phục hồi ảnh với pipeline hoàn chỉnh
        
        Args:
            input_image: Input ảnh (path, numpy, hoặc PIL)
            detect_faces: Có detect và enhance face không
            face_weight: Blend weight cho face (0-1)
            return_intermediate: Trả về kết quả trung gian
            
        Returns:
            numpy.ndarray: Ảnh đã restore (BGR format)
            Nếu return_intermediate=True: (result, intermediates)
        """
        intermediates = {}
        
        # Convert input sang numpy BGR
        img = self._preprocess(input_image)
        intermediates['original'] = img.copy()
        
        # Step 0: Colorization (nếu được yêu cầu)
        if hasattr(self, 'colorizer') and self.colorizer is not None and getattr(self, 'colorize', False):
            try:
                img = self.colorizer.enhance(img)
                intermediates['colorized'] = img.copy()
            except Exception as e:
                print(f"⚠️ Colorization failed: {e}")
                
        # Step 1: Super Resolution + Denoising với Real-ESRGAN
        if self.realesrgan is not None:
            enhanced = self.realesrgan.enhance(img, outscale=self.upscale_factor)
            intermediates['super_resolution'] = enhanced.copy()
        else:
            # Fallback: simple resize
            h, w = img.shape[:2]
            enhanced = cv2.resize(img, (w * self.upscale_factor, h * self.upscale_factor), 
                                interpolation=cv2.INTER_CUBIC)
            intermediates['super_resolution'] = enhanced.copy()
            print("⚠️ Real-ESRGAN không khả dụng, sử dụng resize thông thường")
            
        # Step 2: Face Enhancement với GFPGAN
        if detect_faces and self.face_enhance and self.gfpgan is not None:
            try:
                _, _, face_enhanced = self.gfpgan.enhance(
                    enhanced, 
                    weight=face_weight,
                    paste_back=True
                )
                if face_enhanced is not None:
                    enhanced = face_enhanced
                    intermediates['face_enhanced'] = enhanced.copy()
            except Exception as e:
                print(f"⚠️ Face enhancement failed: {e}")
                
        # Step 3: Post-processing
        result = self._postprocess(enhanced)
        intermediates['final'] = result.copy()
        
        if return_intermediate:
            return result, intermediates
        return result
    
    def restore_pil(self, input_image, **kwargs) -> Image.Image:
        """
        Phục hồi và trả về PIL Image
        
        Args:
            input_image: Input ảnh
            **kwargs: Tham số cho restore()
            
        Returns:
            PIL.Image: Ảnh đã restore (RGB)
        """
        result = self.restore(input_image, **kwargs)
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        return Image.fromarray(result_rgb)
    
    def _preprocess(self, input_image) -> np.ndarray:
        """
        Tiền xử lý input image
        
        Args:
            input_image: Input ảnh
            
        Returns:
            numpy.ndarray: Ảnh BGR
        """
        if isinstance(input_image, str):
            img = cv2.imread(input_image, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Không thể đọc ảnh: {input_image}")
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
            # [FIX BUG-M4] Xử lý float input (0.0-1.0)
            if img.dtype in [np.float32, np.float64]:
                img = np.clip(img * 255, 0, 255).astype(np.uint8)
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            raise TypeError(f"Không hỗ trợ type: {type(input_image)}")
            
        return img
    
    def _postprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Hậu xử lý (color correction, etc.)
        
        Args:
            image: Ảnh BGR
            
        Returns:
            numpy.ndarray: Ảnh đã xử lý
        """
        # Đảm bảo giá trị trong range hợp lệ
        image = np.clip(image, 0, 255).astype(np.uint8)
        return image
    
    def save(
        self, 
        input_image, 
        output_path: str,
        quality: int = 95,
        **kwargs
    ):
        """
        Restore và lưu ảnh
        
        Args:
            input_image: Input ảnh
            output_path: Đường dẫn lưu
            quality: Chất lượng JPEG (1-100)
            **kwargs: Tham số restore
        """
        result = self.restore(input_image, **kwargs)
        
        # Xác định format từ extension
        ext = os.path.splitext(output_path)[1].lower()
        
        if ext in ['.jpg', '.jpeg']:
            cv2.imwrite(output_path, result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        elif ext == '.png':
            # [FIX BUG-M2] Compression 3 thay vì 9 (nhanh gấp 5x, chỉ lớn hơn ~5%)
            cv2.imwrite(output_path, result, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(output_path, result)
            
        print(f"✓ Đã lưu ảnh tại: {output_path}")
        
    def batch_restore(
        self,
        input_dir: str,
        output_dir: str,
        extensions: list = None,
        **kwargs
    ) -> list:
        """
        Restore batch ảnh trong thư mục
        
        Args:
            input_dir: Thư mục input
            output_dir: Thư mục output
            extensions: Các extension được hỗ trợ (None = default list)
            **kwargs: Tham số restore
            
        Returns:
            list: Danh sách file đã xử lý
        """
        # [FIX BUG-M6] Tránh mutable default argument
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        os.makedirs(output_dir, exist_ok=True)
        processed = []
        
        for filename in os.listdir(input_dir):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in extensions:
                continue
                
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, f"restored_{filename}")
            
            try:
                self.save(input_path, output_path, **kwargs)
                processed.append(filename)
            except Exception as e:
                print(f"✗ Lỗi xử lý {filename}: {e}")
                
        print(f"\n✓ Đã xử lý {len(processed)}/{len(os.listdir(input_dir))} ảnh")
        return processed
    
    @property
    def status(self) -> dict:
        """Trả về trạng thái các models"""
        return {
            'realesrgan': self.realesrgan is not None,
            'gfpgan': self.gfpgan is not None,
            'upscale_factor': self.upscale_factor,
            'face_enhance': self.face_enhance and self.gfpgan is not None,
            'denoise_strength': self.denoise_strength
        }


def create_pipeline(config_path: str = "config.yaml") -> ImageRestorationPipeline:
    """
    Factory function để tạo pipeline từ config file
    
    Args:
        config_path: Đường dẫn config
        
    Returns:
        ImageRestorationPipeline instance
    """
    return ImageRestorationPipeline(config_path=config_path)
