"""
Dataset và Data Augmentation
Xử lý dữ liệu training cho image restoration
"""

import os
import random
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List, Optional, Callable
from pathlib import Path

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ImageDegradation:
    """
    Class tạo các loại degradation cho ảnh
    Dùng để tạo synthetic training pairs (HR -> LR)
    """
    
    @staticmethod
    def add_gaussian_noise(
        image: np.ndarray, 
        sigma_range: Tuple[float, float] = (5, 50)
    ) -> np.ndarray:
        """Thêm Gaussian noise"""
        sigma = random.uniform(*sigma_range)
        noise = np.random.normal(0, sigma, image.shape)
        noisy = np.clip(image + noise, 0, 255).astype(np.uint8)
        return noisy
    
    @staticmethod
    def add_poisson_noise(image: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Thêm Poisson noise"""
        noisy = np.random.poisson(image.astype(float) * scale) / scale
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return noisy
    
    @staticmethod
    def jpeg_compression(
        image: np.ndarray, 
        quality_range: Tuple[int, int] = (30, 70)
    ) -> np.ndarray:
        """Thêm JPEG compression artifacts"""
        quality = random.randint(*quality_range)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encoded = cv2.imencode('.jpg', image, encode_param)
        compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return compressed
    
    @staticmethod
    def gaussian_blur(
        image: np.ndarray, 
        kernel_range: Tuple[int, int] = (3, 15)
    ) -> np.ndarray:
        """Thêm Gaussian blur"""
        k = random.choice(range(kernel_range[0], kernel_range[1] + 1, 2))
        blurred = cv2.GaussianBlur(image, (k, k), 0)
        return blurred
    
    @staticmethod
    def motion_blur(
        image: np.ndarray, 
        kernel_size: int = 15
    ) -> np.ndarray:
        """Thêm motion blur"""
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[kernel_size // 2, :] = np.ones(kernel_size)
        kernel = kernel / kernel_size
        
        # Random angle
        angle = random.uniform(0, 180)
        # [FIX BUG-C2] Integer division cho center chính xác
        M = cv2.getRotationMatrix2D((kernel_size//2, kernel_size//2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        
        blurred = cv2.filter2D(image, -1, kernel)
        return blurred
    
    @staticmethod
    def downscale(
        image: np.ndarray, 
        scale: int = 4,
        interpolation: int = cv2.INTER_AREA
    ) -> np.ndarray:
        """Downscale ảnh"""
        h, w = image.shape[:2]
        downscaled = cv2.resize(image, (w // scale, h // scale), interpolation=interpolation)
        return downscaled
    
    @staticmethod
    def color_shift(
        image: np.ndarray, 
        shift_range: int = 20
    ) -> np.ndarray:
        """Thay đổi màu sắc (giả lập ảnh cũ phai màu)"""
        shift = np.random.randint(-shift_range, shift_range, 3)
        shifted = np.clip(image.astype(int) + shift, 0, 255).astype(np.uint8)
        return shifted
    
    @staticmethod
    def add_scratches(
        image: np.ndarray, 
        num_scratches: int = 5,
        color: Tuple[int, int, int] = (255, 255, 255)
    ) -> np.ndarray:
        """Thêm vết xước (giả lập ảnh cũ hư hỏng)"""
        h, w = image.shape[:2]
        result = image.copy()
        
        # [FIX BUG-M1] randint(0, w-1) thay vì randint(0, w) để tránh vượt biên
        for _ in range(num_scratches):
            x1 = random.randint(0, w - 1)
            y1 = random.randint(0, h - 1)
            x2 = random.randint(0, w - 1)
            y2 = random.randint(0, h - 1)
            thickness = random.randint(1, 3)
            cv2.line(result, (x1, y1), (x2, y2), color, thickness)
            
        return result
    
    @staticmethod
    def add_dust_spots(
        image: np.ndarray, 
        num_spots: int = 20
    ) -> np.ndarray:
        """Thêm vết bụi"""
        h, w = image.shape[:2]
        result = image.copy()
        
        for _ in range(num_spots):
            x = random.randint(0, w - 1)
            y = random.randint(0, h - 1)
            radius = random.randint(1, 5)
            color = random.randint(0, 100)
            cv2.circle(result, (x, y), radius, (color, color, color), -1)
            
        return result
    
    @staticmethod
    def sepia_effect(image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        """Thêm hiệu ứng sepia (ảnh cũ)"""
        # [FIX BUG-C3] Kernel đảo cột cho BGR input (OpenCV dùng BGR, không phải RGB)
        sepia_kernel = np.array([
            [0.131, 0.534, 0.272],
            [0.168, 0.686, 0.349],
            [0.189, 0.769, 0.393]
        ])
        
        sepia = cv2.transform(image, sepia_kernel)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        
        # Blend với ảnh gốc
        result = cv2.addWeighted(image, 1 - intensity, sepia, intensity, 0)
        return result


def create_degraded_pair(
    hr_image: np.ndarray,
    scale: int = 4,
    degradation_types: List[str] = None,
    probability: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo cặp HR-LR từ ảnh gốc
    
    Args:
        hr_image: Ảnh high-resolution
        scale: Hệ số downscale
        degradation_types: List loại degradation cần áp dụng
        probability: Xác suất áp dụng mỗi degradation
        
    Returns:
        Tuple (lr_image, hr_image)
    """
    if degradation_types is None:
        degradation_types = ['noise', 'blur', 'jpeg', 'color']
    
    degrader = ImageDegradation()
    lr = hr_image.copy()
    
    # Áp dụng các degradation ngẫu nhiên
    if 'noise' in degradation_types and random.random() < probability:
        lr = degrader.add_gaussian_noise(lr)
        
    if 'blur' in degradation_types and random.random() < probability:
        if random.random() < 0.5:
            lr = degrader.gaussian_blur(lr)
        else:
            lr = degrader.motion_blur(lr)
            
    if 'jpeg' in degradation_types and random.random() < probability:
        lr = degrader.jpeg_compression(lr)
        
    if 'color' in degradation_types and random.random() < probability:
        lr = degrader.color_shift(lr)
        
    if 'scratches' in degradation_types and random.random() < probability:
        lr = degrader.add_scratches(lr)
        
    if 'dust' in degradation_types and random.random() < probability:
        lr = degrader.add_dust_spots(lr)
        
    if 'sepia' in degradation_types and random.random() < probability:
        lr = degrader.sepia_effect(lr)
    
    # Downscale
    lr = degrader.downscale(lr, scale)
    
    return lr, hr_image


if TORCH_AVAILABLE:
    class ImageRestorationDataset(Dataset):
        """
        PyTorch Dataset cho image restoration training
        """
        
        def __init__(
            self,
            hr_dir: str,
            lr_dir: str = None,
            scale: int = 4,
            patch_size: int = 256,
            augment: bool = True,
            create_lr: bool = False,
            transform: Callable = None
        ):
            """
            Khởi tạo dataset
            
            Args:
                hr_dir: Thư mục ảnh high-resolution
                lr_dir: Thư mục ảnh low-resolution. None nếu create_lr=True
                scale: Hệ số scale
                patch_size: Kích thước patch để crop
                augment: Có augmentation không
                create_lr: Tạo LR images on-the-fly
                transform: Transform function bổ sung
            """
            self.hr_dir = Path(hr_dir)
            self.lr_dir = Path(lr_dir) if lr_dir else None
            self.scale = scale
            self.patch_size = patch_size
            self.augment = augment
            self.create_lr = create_lr
            self.transform = transform
            
            # Load danh sách ảnh
            extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            self.hr_files = []
            
            for ext in extensions:
                self.hr_files.extend(self.hr_dir.glob(f"*{ext}"))
                self.hr_files.extend(self.hr_dir.glob(f"*{ext.upper()}"))
            
            print(f"📁 Loaded {len(self.hr_files)} images from {hr_dir}")
            
        def __len__(self):
            return len(self.hr_files)
        
        def __getitem__(self, idx):
            # Load HR image — giữ BGR vì create_degraded_pair dùng BGR internally
            hr_path = self.hr_files[idx]
            hr = cv2.imread(str(hr_path), cv2.IMREAD_COLOR)
            
            # Get or create LR image
            if self.create_lr:
                lr, hr = create_degraded_pair(hr, self.scale)
            else:
                lr_path = self.lr_dir / hr_path.name
                if not lr_path.exists():
                    # Thử tìm với các extension khác
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                        candidate = self.lr_dir / f"{hr_path.stem}{ext}"
                        if candidate.exists():
                            lr_path = candidate
                            break
                            
                lr = cv2.imread(str(lr_path), cv2.IMREAD_COLOR)
            
            # Random crop
            if self.patch_size > 0:
                hr, lr = self._random_crop(hr, lr)
            
            # Augmentation
            if self.augment:
                hr, lr = self._augment(hr, lr)
            
            # Transform to tensor
            hr = self._to_tensor(hr)
            lr = self._to_tensor(lr)
            
            if self.transform:
                hr = self.transform(hr)
                lr = self.transform(lr)
            
            return {'lr': lr, 'hr': hr, 'filename': hr_path.name}
        
        def _random_crop(self, hr, lr):
            """Random crop patches"""
            h_hr, w_hr = hr.shape[:2]
            h_lr, w_lr = lr.shape[:2]
            
            lr_patch = self.patch_size // self.scale
            
            if h_lr >= lr_patch and w_lr >= lr_patch:
                x = random.randint(0, w_lr - lr_patch)
                y = random.randint(0, h_lr - lr_patch)
                
                lr = lr[y:y+lr_patch, x:x+lr_patch]
                
                x_hr = x * self.scale
                y_hr = y * self.scale
                hr = hr[y_hr:y_hr+self.patch_size, x_hr:x_hr+self.patch_size]
            
            return hr, lr
        
        def _augment(self, hr, lr):
            """Data augmentation"""
            # Random horizontal flip
            if random.random() < 0.5:
                hr = np.fliplr(hr).copy()
                lr = np.fliplr(lr).copy()
            
            # Random vertical flip
            if random.random() < 0.5:
                hr = np.flipud(hr).copy()
                lr = np.flipud(lr).copy()
            
            # Random rotation (90, 180, 270)
            k = random.randint(0, 3)
            hr = np.rot90(hr, k).copy()
            lr = np.rot90(lr, k).copy()
            
            return hr, lr
        
        def _to_tensor(self, img):
            """Convert numpy to tensor"""
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            return torch.from_numpy(img)


def create_dataloader(
    hr_dir: str,
    lr_dir: str = None,
    batch_size: int = 4,
    num_workers: int = 4,
    **kwargs
):
    """
    Factory function tạo DataLoader
    
    Args:
        hr_dir: Thư mục HR images
        lr_dir: Thư mục LR images
        batch_size: Batch size
        num_workers: Số worker
        **kwargs: Tham số cho Dataset
        
    Returns:
        DataLoader instance
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch chưa được cài đặt!")
        
    dataset = ImageRestorationDataset(hr_dir, lr_dir, **kwargs)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    return loader
