"""
Colorization Wrapper cho Zhang et al. (ECCV 2016)
Dùng OpenCV DNN để chạy mô hình Caffe
"""

import os
import cv2
import numpy as np

class ImageColorizer:
    def __init__(self, weights_dir="weights/colorization"):
        self.weights_dir = weights_dir
        self.prototxt = os.path.join(weights_dir, "deploy.prototxt")
        self.caffemodel = os.path.join(weights_dir, "v2.caffemodel")
        self.pts_in_hull = os.path.join(weights_dir, "pts_in_hull.npy")
        
        self.net = None
        self._load_model()
        
    def _load_model(self):
        """Khởi tạo và load Caffe model thông qua OpenCV DNN"""
        if not (os.path.exists(self.prototxt) and os.path.exists(self.caffemodel) and os.path.exists(self.pts_in_hull)):
            raise FileNotFoundError(f"Thiếu file weights Caffe trong {self.weights_dir}. Cần có deploy.prototxt, v2.caffemodel, pts_in_hull.npy")
            
        print("Đang load Zhang Colorization model...")
        self.net = cv2.dnn.readNetFromCaffe(self.prototxt, self.caffemodel)
        
        # Load cluster centers
        pts = np.load(self.pts_in_hull)
        
        # Populate cluster centers as 1x1 convolution kernel
        pts = pts.transpose().reshape(2, 313, 1, 1)
        self.net.getLayer(self.net.getLayerId('class8_ab')).blobs = [pts.astype(np.float32)]
        
        # Populate scaled 1x1 convolution kernel
        self.net.getLayer(self.net.getLayerId('conv8_313_rh')).blobs = [np.full([1, 313], 2.606, np.float32)]

        print("✓ Đã load Zhang Colorization model")

    def enhance(self, img_bgr):
        """
        Tô màu cho ảnh B&W
        
        Args:
            img_bgr: Ảnh numpy dải (0, 255) không gian BGR
        Returns:
            Ảnh màu không gian BGR dải (0, 255)
        """
        h, w = img_bgr.shape[:2]
        
        # Đảm bảo ảnh là 3 kênh nếu đầu vào là Grayscale
        if len(img_bgr.shape) == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

        # Scale numpy array theo dải (0, 1) chuẩn bị convert LAB
        scaled = img_bgr.astype("float32") / 255.0
        lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
        
        # Extract L channel 
        L = lab[:,:,0]
        
        # Resize kênh L về kích thước đầu vào của model (224x224)
        L_req = cv2.resize(L, (224, 224))
        
        # Subtract mean (50) for L channel
        L_req -= 50
        
        # Chạy model dự đoán
        self.net.setInput(cv2.dnn.blobFromImage(L_req))
        ab = self.net.forward()[0, :, :, :].transpose((1, 2, 0))
        
        # Resize kênh a,b về kích thước ban đầu
        ab = cv2.resize(ab, (w, h))
        
        # Gộp L channel từ ban đầu với a,b channel
        colorized_lab = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
        
        # Convert lại sang BGR
        colorized_bgr = cv2.cvtColor(colorized_lab, cv2.COLOR_LAB2BGR)
        colorized_bgr = np.clip(colorized_bgr, 0.0, 1.0)
        colorized_bgr = (colorized_bgr * 255.0).astype("uint8")
        
        return colorized_bgr
