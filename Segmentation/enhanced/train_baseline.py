import os
import argparse
import json
import numpy as np
import pandas as pd
import cv2
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from pycocotools.coco import COCO
from common import seed_everything, load_config, get_binary_mask_from_coco, calculate_metrics, save_environment, ensure_dir

class CrackDataset(Dataset):
    def __init__(self, img_dir, ann_file, img_size=(160, 160)):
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
        
        mask = get_binary_mask_from_coco(self.coco, img_id, (img_info['height'], img_info['width']))
        mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
        mask = mask.astype(np.float32)
        
        return torch.tensor(image).permute(2, 0, 1), torch.tensor(mask).unsqueeze(0), img_info['file_name']

class CustomUNet(nn.Module):
    def __init__(self):
        super(CustomUNet, self).__init__()
        
        def conv_block(in_c, out_c, k=3, p=1):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=k, padding=p),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=k, padding=p),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )

        # layer1
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.pool1 = nn.MaxPool2d(2)
        
        # layer2
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        # layer3
        self.enc3 = conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        # layer4
        self.enc4 = conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # mid
        self.mid = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        
        # decoder 1
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=5, padding=2),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # decoder 2
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=5, padding=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # decoder 3
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=5, padding=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # decoder 4
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec4 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        
        self.final = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        m = self.mid(p4)
        
        d1 = self.up1(m)
        c1 = torch.cat([d1, e4], dim=1)
        d1 = self.dec1(c1)
        
        d2 = self.up2(d1)
        c2 = torch.cat([d2, e3], dim=1)
        d2 = self.dec2(c2)
        
        d3 = self.up3(d2)
        c3 = torch.cat([d3, e2], dim=1)
        d3 = self.dec3(c3)
        
        d4 = self.up4(d3)
        c4 = torch.cat([d4, e1], dim=1)
        d4 = self.dec4(c4)
        
        out = self.final(d4)
        return out

class CustomFCN(nn.Module):
    def __init__(self):
        super(CustomFCN, self).__init__()
        
        self.enc1 = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True))
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True))
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True))
        self.pool4 = nn.MaxPool2d(2)
        
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.final = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.pool1(x)
        x = self.enc2(x)
        x = self.pool2(x)
        x = self.enc3(x)
        x = self.pool3(x)
        x = self.enc4(x)
        x = self.pool4(x)
        
        x = self.dec1(x)
        x = self.dec2(x)
        x = self.dec3(x)
        x = self.dec4(x)
        out = self.final(x)
        return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--model', required=True, choices=['custom_unet', 'custom_fcn'])
    args = parser.parse_args()
    
    config = load_config(args.config)
    seed_everything(config.get('seed', 42))
    
    out_dir = os.path.join(config['paths']['outputs_dir'], args.model)
    ensure_dir(out_dir)
    save_environment(out_dir)
    shutil.copy(args.config, os.path.join(out_dir, 'config.snapshot.yaml'))
    
    train_dir = config['data']['train_dir']
    valid_dir = config['data']['valid_dir']
    test_dir = config['data']['test_dir']
    
    batch_size = config['training'].get(args.model, {}).get('batch_size', 4)
    epochs = config['training'].get(args.model, {}).get('epochs', 50)
    lr = config['training'].get(args.model, {}).get('learning_rate', 0.0001)
    patience = config['training'].get(args.model, {}).get('patience', 10)
    
    img_size = (160, 160)
    
    train_dataset = CrackDataset(train_dir, os.path.join(train_dir, '_annotations.coco.json'), img_size)
    valid_dataset = CrackDataset(valid_dir, os.path.join(valid_dir, '_annotations.coco.json'), img_size)
    test_dataset = CrackDataset(test_dir, os.path.join(test_dir, '_annotations.coco.json'), img_size)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print("Device check...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if args.model == 'custom_unet':
        print("Instantiating CustomUNet...")
        model = CustomUNet().to(device)
    else:
        print("Instantiating CustomFCN...")
        model = CustomFCN().to(device)
        
    print("Model initialized. Setting up loss and optimizer...")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    
    print("Starting training loop...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs) 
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
                loss = criterion(outputs, masks)
                val_loss += loss.item() * imgs.size(0)
                
                preds = torch.sigmoid(outputs).cpu().numpy()
                masks_np = masks.cpu().numpy()
                all_true.append((masks_np > 0.5).astype(np.uint8))
                all_pred.append(preds)
        
        val_loss /= len(valid_dataset)
        
        preds_concat = np.concatenate(all_pred).ravel()
        true_concat = np.concatenate(all_true).ravel()
        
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
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {metrics_val['iou']:.4f}")
        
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
                
                pred_mask = cv2.resize(preds[i][0], (img_info['width'], img_info['height']), interpolation=cv2.INTER_NEAREST)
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
    main()
