"""
Image Utilities
Các hàm tiện ích xử lý ảnh
"""

import os
import cv2
import numpy as np
from PIL import Image
from typing import Union, Tuple, List
import random


def load_image(path: str, mode: str = 'bgr') -> np.ndarray:
    """
    Load ảnh từ file
    
    Args:
        path: Đường dẫn file
        mode: 'bgr' hoặc 'rgb'
        
    Returns:
        numpy.ndarray: Ảnh
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {path}")
    
    if mode.lower() == 'rgb':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
    return img


def save_image(
    image: np.ndarray, 
    path: str, 
    quality: int = 95,
    mode: str = 'bgr'
):
    """
    Lưu ảnh ra file
    
    Args:
        image: Ảnh numpy array
        path: Đường dẫn lưu
        quality: Chất lượng JPEG
        mode: 'bgr' hoặc 'rgb'
    """
    if mode.lower() == 'rgb':
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
    ext = os.path.splitext(path)[1].lower()
    
    if ext in ['.jpg', '.jpeg']:
        cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    elif ext == '.png':
        cv2.imwrite(path, image)
    else:
        cv2.imwrite(path, image)


def resize_image(
    image: np.ndarray, 
    target_size: Union[int, Tuple[int, int]],
    keep_ratio: bool = True,
    interpolation: int = cv2.INTER_CUBIC
) -> np.ndarray:
    """
    Resize ảnh
    
    Args:
        image: Ảnh input
        target_size: Kích thước target (int hoặc tuple (w, h))
        keep_ratio: Giữ nguyên tỷ lệ
        interpolation: Phương pháp interpolation
        
    Returns:
        numpy.ndarray: Ảnh đã resize
    """
    h, w = image.shape[:2]
    
    if isinstance(target_size, int):
        if keep_ratio:
            if h > w:
                new_h = target_size
                new_w = int(w * target_size / h)
            else:
                new_w = target_size
                new_h = int(h * target_size / w)
        else:
            new_w = new_h = target_size
    else:
        new_w, new_h = target_size
        
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)


def center_crop(image: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
    """
    Crop ảnh từ tâm
    
    Args:
        image: Ảnh input
        crop_size: (width, height) của crop
        
    Returns:
        numpy.ndarray: Ảnh đã crop
    """
    h, w = image.shape[:2]
    crop_w, crop_h = crop_size
    
    start_x = max(0, (w - crop_w) // 2)
    start_y = max(0, (h - crop_h) // 2)
    
    return image[start_y:start_y+crop_h, start_x:start_x+crop_w]


def random_crop(image: np.ndarray, crop_size: Tuple[int, int]) -> np.ndarray:
    """
    Random crop ảnh
    
    Args:
        image: Ảnh input
        crop_size: (width, height)
        
    Returns:
        numpy.ndarray: Ảnh đã crop
    """
    h, w = image.shape[:2]
    crop_w, crop_h = crop_size
    
    if crop_w >= w:
        start_x = 0
    else:
        start_x = random.randint(0, w - crop_w)
        
    if crop_h >= h:
        start_y = 0
    else:
        start_y = random.randint(0, h - crop_h)
        
    return image[start_y:start_y+crop_h, start_x:start_x+crop_w]


def pad_image(
    image: np.ndarray, 
    target_size: Tuple[int, int],
    pad_value: int = 0
) -> np.ndarray:
    """
    Pad ảnh về kích thước target
    
    Args:
        image: Ảnh input
        target_size: (width, height) target
        pad_value: Giá trị padding
        
    Returns:
        numpy.ndarray: Ảnh đã pad
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size
    
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    
    return cv2.copyMakeBorder(
        image, 
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, 
        value=[pad_value] * 3
    )


def convert_color_space(
    image: np.ndarray, 
    from_space: str, 
    to_space: str
) -> np.ndarray:
    """
    Convert color space
    
    Args:
        image: Ảnh input
        from_space: 'bgr', 'rgb', 'gray', 'hsv', 'lab'
        to_space: 'bgr', 'rgb', 'gray', 'hsv', 'lab'
        
    Returns:
        numpy.ndarray: Ảnh đã convert
    """
    conversions = {
        ('bgr', 'rgb'): cv2.COLOR_BGR2RGB,
        ('rgb', 'bgr'): cv2.COLOR_RGB2BGR,
        ('bgr', 'gray'): cv2.COLOR_BGR2GRAY,
        ('rgb', 'gray'): cv2.COLOR_RGB2GRAY,
        ('gray', 'bgr'): cv2.COLOR_GRAY2BGR,
        ('gray', 'rgb'): cv2.COLOR_GRAY2RGB,
        ('bgr', 'hsv'): cv2.COLOR_BGR2HSV,
        ('hsv', 'bgr'): cv2.COLOR_HSV2BGR,
        ('bgr', 'lab'): cv2.COLOR_BGR2LAB,
        ('lab', 'bgr'): cv2.COLOR_LAB2BGR,
    }
    
    key = (from_space.lower(), to_space.lower())
    if key not in conversions:
        raise ValueError(f"Không hỗ trợ conversion: {from_space} -> {to_space}")
        
    return cv2.cvtColor(image, conversions[key])


def normalize_image(image: np.ndarray, mean: list = None, std: list = None) -> np.ndarray:
    """
    Normalize ảnh về [0, 1] hoặc với mean/std
    
    Args:
        image: Ảnh input uint8
        mean: Mean values
        std: Std values
        
    Returns:
        numpy.ndarray: Ảnh normalized float32
    """
    img = image.astype(np.float32) / 255.0
    
    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, -1)
        std = np.array(std).reshape(1, 1, -1)
        img = (img - mean) / std
        
    return img


def denormalize_image(image: np.ndarray, mean: list = None, std: list = None) -> np.ndarray:
    """
    Denormalize ảnh về uint8
    
    Args:
        image: Ảnh normalized
        mean: Mean values (nếu đã normalize)
        std: Std values (nếu đã normalize)
        
    Returns:
        numpy.ndarray: Ảnh uint8
    """
    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, -1)
        std = np.array(std).reshape(1, 1, -1)
        image = image * std + mean
        
    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    return image


def create_comparison_image(
    original: np.ndarray, 
    enhanced: np.ndarray,
    orientation: str = 'horizontal'
) -> np.ndarray:
    """
    Tạo ảnh so sánh before/after
    
    Args:
        original: Ảnh gốc
        enhanced: Ảnh đã enhance
        orientation: 'horizontal' hoặc 'vertical'
        
    Returns:
        numpy.ndarray: Ảnh so sánh
    """
    # [FIX BUG-C4] Copy cả hai ảnh để không modify gốc
    h_e, w_e = enhanced.shape[:2]
    original_resized = cv2.resize(original.copy(), (w_e, h_e))
    enhanced_copy = enhanced.copy()
    
    # Thêm label
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(original_resized, "Original", (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(enhanced_copy, "Enhanced", (10, 30), font, 1, (255, 255, 255), 2)
    
    if orientation == 'horizontal':
        return np.hstack([original_resized, enhanced_copy])
    else:
        return np.vstack([original_resized, enhanced_copy])


def pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image sang OpenCV BGR"""
    img = np.array(pil_image)
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # [FIX BUG-L1] Xử lý RGBA (4 channels)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR sang PIL Image"""
    if len(cv2_image.shape) == 2:
        return Image.fromarray(cv2_image)
    rgb = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def get_image_info(image: np.ndarray) -> dict:
    """
    Lấy thông tin về ảnh
    
    Args:
        image: Ảnh numpy
        
    Returns:
        dict: Thông tin ảnh
    """
    h, w = image.shape[:2]
    channels = image.shape[2] if len(image.shape) > 2 else 1
    
    return {
        'width': w,
        'height': h,
        'channels': channels,
        'dtype': str(image.dtype),
        'size_mb': image.nbytes / (1024 * 1024),
        'min_value': int(image.min()),
        'max_value': int(image.max()),
        'mean_value': float(image.mean())
    }
