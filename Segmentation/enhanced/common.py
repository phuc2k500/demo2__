import os
import json
import numpy as np
import cv2
from pycocotools.coco import COCO
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import yaml
import sys

def seed_everything(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_binary_mask_from_coco(coco, image_id, img_shape):
    """
    Merge all COCO annotations for the given image_id into a single binary mask.
    """
    ann_ids = coco.getAnnIds(imgIds=image_id)
    anns = coco.loadAnns(ann_ids)
    mask = np.zeros(img_shape, dtype=np.uint8)
    for ann in anns:
        m = coco.annToMask(ann)
        mask = np.maximum(mask, m)
    return mask

def calculate_metrics(y_true, y_pred):
    """
    y_true: 1D array of true binary pixel labels
    y_pred: 1D array of predicted binary pixel labels
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape != (2, 2):
        # Edge case where only one class is present in both true and pred
        tn, fp, fn, tp = 0, 0, 0, 0
        if len(np.unique(y_true)) == 1 and y_true[0] == 0:
            tn = len(y_true)
        elif len(np.unique(y_true)) == 1 and y_true[0] == 1:
            tp = len(y_true)
    else:
        tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-15)
    precision = tp / (tp + fp + 1e-15)
    recall = tp / (tp + fn + 1e-15)
    f1 = 2 * precision * recall / (precision + recall + 1e-15)
    iou = tp / (tp + fp + fn + 1e-15)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'iou': float(iou),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }

def aggregate_confusion_matrix(all_y_true, all_y_pred):
    # This might take too much memory if we append all pixels.
    # Instead, accumulate TP, TN, FP, FN over batches
    tp, tn, fp, fn = 0, 0, 0, 0
    for y_t, y_p in zip(all_y_true, all_y_pred):
        cm = confusion_matrix(y_t.ravel(), y_p.ravel(), labels=[0, 1])
        tn += cm[0, 0]
        fp += cm[0, 1]
        fn += cm[1, 0]
        tp += cm[1, 1]
        
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-15)
    precision = tp / (tp + fp + 1e-15)
    recall = tp / (tp + fn + 1e-15)
    f1 = 2 * precision * recall / (precision + recall + 1e-15)
    iou = tp / (tp + fp + fn + 1e-15)
    
    return {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'iou': float(iou),
        'tp': int(tp), 'tn': int(tn), 'fp': int(fp), 'fn': int(fn)
    }

def save_environment(output_dir):
    env_info = {
        'python_version': sys.version,
        'packages': {}
    }
    try:
        import pkg_resources
        for dist in pkg_resources.working_set:
            env_info['packages'][dist.project_name] = dist.version
    except ImportError:
        pass
    
    with open(os.path.join(output_dir, 'environment.json'), 'w') as f:
        json.dump(env_info, f, indent=4)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)
