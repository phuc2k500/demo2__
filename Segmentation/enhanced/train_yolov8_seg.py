import os
import argparse
import pandas as pd
import torch
import cv2
import json
import numpy as np
import shutil
from ultralytics import YOLO

from common import seed_everything, load_config, calculate_metrics, save_environment, ensure_dir

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    
    config = load_config(args.config)
    seed_everything(config.get('seed', 42))
    
    out_dir = os.path.join(config['paths']['outputs_dir'], 'yolov8_seg')
    ensure_dir(out_dir)
    save_environment(out_dir)
    shutil.copy(args.config, os.path.join(out_dir, 'config.snapshot.yaml'))
    
    # Train
    model = YOLO(config['training']['yolov8_seg']['checkpoint'])
    results = model.train(
        data='yolo_dataset.yaml',
        epochs=config['training']['yolov8_seg']['epochs'],
        batch=config['training']['yolov8_seg']['batch_size'],
        project=os.path.abspath(out_dir),
        name='train_run',
        exist_ok=True,
        seed=config.get('seed', 42)
    )
    
    # Best model is saved in out_dir/train_run/weights/best.pt
    best_model_path = os.path.join(out_dir, 'train_run', 'weights', 'best.pt')
    
    # Convert history
    history_csv = os.path.join(out_dir, 'train_run', 'results.csv')
    if os.path.exists(history_csv):
        shutil.copy(history_csv, os.path.join(out_dir, 'history.csv'))
    
    # Threshold for YOLO is internal, but we can set conf.
    # YOLO validation chooses best metrics already. We just use conf=0.25 (default) or evaluate.
    with open(os.path.join(out_dir, 'threshold.json'), 'w') as f:
        json.dump({'threshold': 0.25}, f)
        
    # Evaluate on test set
    test_dir = 'yolo_dataset/images/test'
    test_img_files = sorted(os.listdir(test_dir))
    
    best_model = YOLO(best_model_path)
    
    preds_dir = os.path.join(out_dir, 'predictions')
    ensure_dir(preds_dir)
    
    # We also need true test masks. We can get them from COCO like unet did,
    # or just read from ground truth YOLO labels. But to be safe, let's read from COCO JSON.
    from pycocotools.coco import COCO
    from common import get_binary_mask_from_coco
    
    test_coco = COCO(os.path.join(config['data']['test_dir'], '_annotations.coco.json'))
    
    all_true = []
    all_pred = []
    
    for img_id in test_coco.imgs:
        img_info = test_coco.loadImgs(img_id)[0]
        img_name = img_info['file_name']
        
        true_mask = get_binary_mask_from_coco(test_coco, img_id, (img_info['height'], img_info['width']))
        all_true.append(true_mask.ravel())
        
        # Predict
        img_path = os.path.join(test_dir, img_name)
        res = best_model(img_path, conf=0.25, verbose=False)[0]
        
        pred_mask = np.zeros((img_info['height'], img_info['width']), dtype=np.uint8)
        if res.masks is not None:
            # Resize masks back to original image size if they aren't
            for m in res.masks.data:
                m_np = m.cpu().numpy()
                m_np = cv2.resize(m_np, (img_info['width'], img_info['height']), interpolation=cv2.INTER_NEAREST)
                pred_mask = np.maximum(pred_mask, (m_np > 0.5).astype(np.uint8))
                
        stem = os.path.splitext(img_name)[0]
        cv2.imwrite(os.path.join(preds_dir, f"{stem}.png"), pred_mask * 255)
        
        all_pred.append(pred_mask.ravel())
        
    true_concat = np.concatenate(all_true)
    pred_concat = np.concatenate(all_pred)
    
    metrics = calculate_metrics(true_concat, pred_concat)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)

if __name__ == '__main__':
    train()
