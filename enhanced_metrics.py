import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, jaccard_score, confusion_matrix

def calculate_enhanced_metrics(before_img, after_img, change_mask, ground_truth=None):
    metrics = {}
    if ground_truth is not None:
        gt = (ground_truth > 0).astype(np.uint8).flatten()
        pred = (change_mask > 0).astype(np.uint8).flatten()
        metrics["Precision"] = float(precision_score(gt, pred))
        metrics["Recall"] = float(recall_score(gt, pred))
        metrics["F1"] = float(f1_score(gt, pred))
        metrics["IoU"] = float(jaccard_score(gt, pred))
        metrics["ConfusionMatrix"] = confusion_matrix(gt, pred).tolist()
    return metrics