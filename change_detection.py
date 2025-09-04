import numpy as np
import cv2

def detect_changes(before_img, after_img, method="Image Differencing", threshold=0.15):
    threshold_value = int(threshold * 255)
    if method == "Image Differencing":
        change_map = cv2.absdiff(cv2.cvtColor(before_img, cv2.COLOR_RGB2GRAY),
                                 cv2.cvtColor(after_img, cv2.COLOR_RGB2GRAY)).astype(np.float32)
        change_map /= 255.0
        change_mask = (change_map > threshold).astype(np.uint8)
    elif method == "Normalized Difference":
        before_gray = cv2.cvtColor(before_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        after_gray = cv2.cvtColor(after_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        sum_img = before_gray + after_gray + 1e-10
        change_map = np.abs(before_gray - after_gray) / sum_img
        change_mask = (change_map > threshold).astype(np.uint8)
    else:  # CVA
        diff = (before_img.astype(np.float32) - after_img.astype(np.float32)) / 255.0
        change_map = np.sqrt(np.sum(diff**2, axis=2))
        change_map /= np.sqrt(3)
        change_mask = (change_map > threshold).astype(np.uint8)
    return change_mask, change_map