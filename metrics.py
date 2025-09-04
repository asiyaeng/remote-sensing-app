import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim, peak_signal_noise_ratio as psnr

def calculate_metrics(before_img, after_img, change_mask, ground_truth=None):
    metrics = {}
    if before_img.shape == after_img.shape:
        g1 = cv2.cvtColor(before_img, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(after_img, cv2.COLOR_RGB2GRAY)
        metrics["SSIM"] = float(ssim(g1, g2, data_range=g2.max() - g2.min()))
        metrics["PSNR"] = float(psnr(g1, g2, data_range=g2.max() - g2.min()))
    if ground_truth is not None:
        gt = (ground_truth > 0).astype(np.uint8)
        pred = (change_mask > 0).astype(np.uint8)
        acc = (gt == pred).sum() / gt.size
        iou = np.logical_and(gt, pred).sum() / np.logical_or(gt, pred).sum()
        metrics["Accuracy"] = float(acc)
        metrics["IoU"] = float(iou)
    return metrics