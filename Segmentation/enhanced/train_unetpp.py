import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
import torch.optim as optim
import cv2
import json
import numpy as np
from pycocotools.coco import COCO

from common import seed_everything, load_config, get_binary_mask_from_coco, calculate_metrics, save_environment, ensure_dir
from unetpp import UNetPP

class CrackDataset(Dataset):
    def __init__(self, img_dir, ann_file, img_size=(256, 256)):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.img_ids = list(self.coco.imgs.keys())
        self.img_size = img_size

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.img_size)
        image = image.astype(np.float32) / 255.0
        
        # Merge mask
        mask = get_binary_mask_from_coco(self.coco, img_id, (img_info['height'], img_info['width']))
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.float32)
        
        # Returns (C, H, W)
        return torch.tensor(image).permute(2, 0, 1), torch.tensor(mask).unsqueeze(0), img_info['file_name']

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    
    config = load_config(args.config)
    seed_everything(config.get('seed', 42))
    
    out_dir = os.path.join(config['paths']['outputs_dir'], 'unetpp')
    ensure_dir(out_dir)
    save_environment(out_dir)
    import shutil
    shutil.copy(args.config, os.path.join(out_dir, 'config.snapshot.yaml'))
    
    train_dir = config['data']['train_dir']
    valid_dir = config['data']['valid_dir']
    test_dir = config['data']['test_dir']
    
    train_dataset = CrackDataset(train_dir, os.path.join(train_dir, '_annotations.coco.json'))
    valid_dataset = CrackDataset(valid_dir, os.path.join(valid_dir, '_annotations.coco.json'))
    test_dataset = CrackDataset(test_dir, os.path.join(test_dir, '_annotations.coco.json'))
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['unetpp']['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config['training']['unetpp']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['unetpp']['batch_size'], shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNetPP().to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['unetpp']['learning_rate'])
    
    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['training']['unetpp']['patience']
    
    history = []
    
    for epoch in range(config['training']['unetpp']['epochs']):
        model.train()
        train_loss = 0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs) # outputs are (B, H, W, 1)
            # Match masks shape (B, 1, H, W) to (B, H, W, 1)
            masks = masks.permute(0, 2, 3, 1)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            
        train_loss /= len(train_dataset)
        
        model.eval()
        val_loss = 0
        all_true = []
        all_pred = []
        with torch.no_grad():
            for imgs, masks, _ in valid_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                masks_perm = masks.permute(0, 2, 3, 1)
                loss = criterion(outputs, masks_perm)
                val_loss += loss.item() * imgs.size(0)
                
                preds = torch.sigmoid(outputs).cpu().numpy()
                masks_np = masks_perm.cpu().numpy()
                all_true.append((masks_np > 0.5).astype(np.uint8))
                all_pred.append(preds)
        
        val_loss /= len(valid_dataset)
        
        # Calculate thresholds on validation
        preds_concat = np.concatenate(all_pred).ravel()
        true_concat = np.concatenate(all_true).ravel()
        
        # For simplicity, search some thresholds
        best_f1 = 0
        best_thresh = 0.5
        for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
            m = calculate_metrics(true_concat, (preds_concat > th).astype(np.uint8))
            if m['f1'] > best_f1:
                best_f1 = m['f1']
                best_thresh = th
                
        metrics_val = calculate_metrics(true_concat, (preds_concat > best_thresh).astype(np.uint8))
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_iou': metrics_val['iou']
        })
        print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(out_dir, 'best_model.pth'))
            with open(os.path.join(out_dir, 'threshold.json'), 'w') as f:
                json.dump({'threshold': best_thresh}, f)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping")
                break
                
    pd.DataFrame(history).to_csv(os.path.join(out_dir, 'history.csv'), index=False)
    
    # Test Evaluation
    model.load_state_dict(torch.load(os.path.join(out_dir, 'best_model.pth')))
    model.eval()
    with open(os.path.join(out_dir, 'threshold.json'), 'r') as f:
        best_thresh = json.load(f)['threshold']
        
    all_true_test = []
    all_pred_test = []
    
    preds_dir = os.path.join(out_dir, 'predictions')
    ensure_dir(preds_dir)
    
    test_coco = test_dataset.coco
    with torch.no_grad():
        for imgs, masks, filenames in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.sigmoid(outputs).cpu().numpy()
            
            for i in range(len(filenames)):
                img_name = filenames[i]
                img_id = next(k for k, v in test_coco.imgs.items() if v['file_name'] == img_name)
                img_info = test_coco.loadImgs(img_id)[0]
                
                true_mask = get_binary_mask_from_coco(test_coco, img_id, (img_info['height'], img_info['width']))
                
                # resize prediction back to original dimensions
                pred_mask = cv2.resize(preds[i], (img_info['width'], img_info['height']), interpolation=cv2.INTER_NEAREST)
                pred_mask_bin = (pred_mask > best_thresh).astype(np.uint8)
                
                stem = os.path.splitext(img_name)[0]
                cv2.imwrite(os.path.join(preds_dir, f"{stem}.png"), pred_mask_bin * 255)
                
                all_true_test.append(true_mask.ravel())
                all_pred_test.append(pred_mask_bin.ravel())
                
    true_concat_test = np.concatenate(all_true_test)
    pred_concat_test = np.concatenate(all_pred_test)
    metrics_test = calculate_metrics(true_concat_test, pred_concat_test)
    
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_test, f, indent=4)
        
if __name__ == '__main__':
    train()
