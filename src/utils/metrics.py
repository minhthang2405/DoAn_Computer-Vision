"""
Evaluation Metrics
Các metrics đánh giá chất lượng ảnh phục hồi
"""

import numpy as np
import cv2
from typing import Union
from PIL import Image

# Scikit-image metrics
try:
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

# LPIPS metric
try:
    import torch
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


def calculate_psnr(
    img1: np.ndarray, 
    img2: np.ndarray,
    data_range: int = 255
) -> float:
    """
    Tính Peak Signal-to-Noise Ratio (PSNR)
    
    Giá trị cao = chất lượng tốt. Thường:
    - >40 dB: Rất tốt
    - 30-40 dB: Tốt
    - 20-30 dB: Trung bình
    - <20 dB: Kém
    
    Args:
        img1: Ảnh gốc (ground truth)
        img2: Ảnh đã restore
        data_range: Phạm vi giá trị pixel (255 cho uint8)
        
    Returns:
        float: Giá trị PSNR (dB)
    """
    if SKIMAGE_AVAILABLE:
        return psnr(img1, img2, data_range=data_range)
    else:
        # Fallback implementation
        mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(data_range / np.sqrt(mse))


def calculate_ssim(
    img1: np.ndarray,
    img2: np.ndarray,
    multichannel: bool = True,
    data_range: int = 255
) -> float:
    """
    Tính Structural Similarity Index (SSIM)
    
    Giá trị từ -1 đến 1, cao = giống nhau hơn. Thường:
    - >0.95: Rất giống
    - 0.9-0.95: Giống
    - 0.8-0.9: Trung bình
    - <0.8: Khác biệt nhiều
    
    Args:
        img1: Ảnh gốc
        img2: Ảnh đã restore
        multichannel: Ảnh màu
        data_range: Phạm vi giá trị
        
    Returns:
        float: Giá trị SSIM
    """
    if SKIMAGE_AVAILABLE:
        # Chuyển đổi tham số cho phiên bản scikit-image mới
        if len(img1.shape) == 3:
            return ssim(img1, img2, data_range=data_range, channel_axis=2)
        else:
            return ssim(img1, img2, data_range=data_range)
    else:
        raise RuntimeError("Cần cài đặt scikit-image để tính SSIM")


class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity (LPIPS)
    
    Đo độ tương đồng cảm nhận của con người.
    Giá trị thấp = chất lượng tốt hơn (ngược với PSNR/SSIM)
    """
    
    def __init__(self, net: str = 'alex', device: str = None):
        """
        Khởi tạo LPIPS metric
        
        Args:
            net: Network backbone ('alex', 'vgg', 'squeeze')
            device: cuda/cpu
        """
        if not LPIPS_AVAILABLE:
            raise RuntimeError("Cần cài đặt lpips: pip install lpips")
            
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
        self.device = device
        self.loss_fn = lpips.LPIPS(net=net).to(device)
        self.loss_fn.eval()
        
    def calculate(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """
        Tính LPIPS distance
        
        Args:
            img1: Ảnh gốc (RGB, uint8)
            img2: Ảnh đã restore (RGB, uint8)
            
        Returns:
            float: LPIPS distance (càng thấp càng tốt)
        """
        # Convert sang tensor
        img1_tensor = self._to_tensor(img1)
        img2_tensor = self._to_tensor(img2)
        
        with torch.no_grad():
            distance = self.loss_fn(img1_tensor, img2_tensor)
            
        return distance.item()
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert numpy image sang tensor cho LPIPS"""
        # Normalize từ [0, 255] sang [-1, 1]
        img = img.astype(np.float32) / 255.0 * 2 - 1
        
        # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))
        
        # Add batch dimension
        tensor = torch.from_numpy(img).unsqueeze(0).to(self.device)
        
        return tensor


# [FIX BUG-C5] Singleton LPIPS - chỉ load model 1 lần
_lpips_singleton = None

def _get_lpips_singleton() -> LPIPSMetric:
    """Lấy hoặc tạo LPIPS singleton instance"""
    global _lpips_singleton
    if _lpips_singleton is None:
        _lpips_singleton = LPIPSMetric()
    return _lpips_singleton


def calculate_metrics(
    ground_truth: np.ndarray,
    restored: np.ndarray,
    include_lpips: bool = True
) -> dict:
    """
    Tính tất cả metrics
    
    Args:
        ground_truth: Ảnh gốc (RGB format - bắt buộc cho LPIPS)
        restored: Ảnh đã restore (cùng format RGB với ground_truth)
        include_lpips: Có tính LPIPS không (chậm hơn)
        
    Returns:
        dict: Dictionary chứa các metrics
    
    Note:
        [FIX BUG-L3] Input PHẢI là RGB (không phải BGR) vì LPIPS dùng AlexNet trained trên ImageNet RGB.
        Nếu input là BGR, convert trước: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    """
    # Đảm bảo cùng kích thước
    if ground_truth.shape != restored.shape:
        h, w = ground_truth.shape[:2]
        restored = cv2.resize(restored, (w, h))
        
    results = {}
    
    # PSNR
    results['psnr'] = calculate_psnr(ground_truth, restored)
    
    # SSIM
    try:
        results['ssim'] = calculate_ssim(ground_truth, restored)
    except Exception as e:
        results['ssim'] = None
        print(f"Warning: Không thể tính SSIM: {e}")
        
    # LPIPS - [FIX BUG-C5] Singleton pattern
    if include_lpips and LPIPS_AVAILABLE:
        try:
            results['lpips'] = _get_lpips_singleton().calculate(ground_truth, restored)
        except Exception as e:
            results['lpips'] = None
            print(f"Warning: Không thể tính LPIPS: {e}")
    else:
        results['lpips'] = None
        
    return results


def evaluate_batch(
    gt_images: list,
    restored_images: list,
    include_lpips: bool = True
) -> dict:
    """
    Đánh giá batch ảnh
    
    Args:
        gt_images: List ảnh ground truth
        restored_images: List ảnh restored
        include_lpips: Tính LPIPS
        
    Returns:
        dict: Metrics trung bình
    """
    all_metrics = []
    
    for gt, restored in zip(gt_images, restored_images):
        metrics = calculate_metrics(gt, restored, include_lpips)
        all_metrics.append(metrics)
        
    # Tính trung bình
    avg_metrics = {}
    for key in all_metrics[0].keys():
        values = [m[key] for m in all_metrics if m[key] is not None]
        if values:
            avg_metrics[key] = np.mean(values)
            avg_metrics[f'{key}_std'] = np.std(values)
        else:
            avg_metrics[key] = None
            
    avg_metrics['num_samples'] = len(gt_images)
    
    return avg_metrics


def print_metrics(metrics: dict, title: str = "Evaluation Results"):
    """
    In metrics đẹp
    
    Args:
        metrics: Dict metrics
        title: Tiêu đề
    """
    print(f"\n{'='*50}")
    print(f" {title}")
    print(f"{'='*50}")
    
    if 'psnr' in metrics and metrics['psnr'] is not None:
        print(f"  PSNR:  {metrics['psnr']:.2f} dB", end='')
        if 'psnr_std' in metrics:
            print(f" (±{metrics['psnr_std']:.2f})")
        else:
            print()
            
    if 'ssim' in metrics and metrics['ssim'] is not None:
        print(f"  SSIM:  {metrics['ssim']:.4f}", end='')
        if 'ssim_std' in metrics:
            print(f" (±{metrics['ssim_std']:.4f})")
        else:
            print()
            
    if 'lpips' in metrics and metrics['lpips'] is not None:
        print(f"  LPIPS: {metrics['lpips']:.4f}", end='')
        if 'lpips_std' in metrics:
            print(f" (±{metrics['lpips_std']:.4f})")
        else:
            print()
            
    if 'num_samples' in metrics:
        print(f"\n  Số mẫu: {metrics['num_samples']}")
        
    print(f"{'='*50}\n")
