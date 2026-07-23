import os
import json
import argparse
import shutil
import yaml
from pycocotools.coco import COCO
from common import load_config, ensure_dir

def convert_coco_to_yolo(coco_json, output_dir, img_dir, split):
    coco = COCO(coco_json)
    
    img_out_dir = os.path.join(output_dir, 'images', split)
    lbl_out_dir = os.path.join(output_dir, 'labels', split)
    ensure_dir(img_out_dir)
    ensure_dir(lbl_out_dir)
    
    for img_id in coco.imgs:
        img_info = coco.loadImgs(img_id)[0]
        img_name = img_info['file_name']
        img_w = img_info['width']
        img_h = img_info['height']
        
        # copy image
        src_img = os.path.join(img_dir, img_name)
        dst_img = os.path.join(img_out_dir, img_name)
        if not os.path.exists(dst_img):
            shutil.copy(src_img, dst_img)
            
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        stem = os.path.splitext(img_name)[0]
        lbl_path = os.path.join(lbl_out_dir, f"{stem}.txt")
        
        with open(lbl_path, 'w') as f:
            for ann in anns:
                if 'segmentation' not in ann:
                    continue
                for seg in ann['segmentation']:
                    if isinstance(seg, list):
                        # Poly
                        poly = []
                        for i in range(0, len(seg), 2):
                            x = seg[i] / img_w
                            y = seg[i+1] / img_h
                            poly.append(f"{x:.6f} {y:.6f}")
                        if len(poly) >= 3:
                            f.write(f"0 {' '.join(poly)}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    
    config = load_config(args.config)
    yolo_dir = 'yolo_dataset'
    
    convert_coco_to_yolo(
        os.path.join(config['data']['train_dir'], '_annotations.coco.json'),
        yolo_dir,
        config['data']['train_dir'],
        'train'
    )
    convert_coco_to_yolo(
        os.path.join(config['data']['valid_dir'], '_annotations.coco.json'),
        yolo_dir,
        config['data']['valid_dir'],
        'valid'
    )
    convert_coco_to_yolo(
        os.path.join(config['data']['test_dir'], '_annotations.coco.json'),
        yolo_dir,
        config['data']['test_dir'],
        'test'
    )
    
    yaml_content = {
        'path': os.path.abspath(yolo_dir),
        'train': 'images/train',
        'val': 'images/valid',
        'test': 'images/test',
        'names': {0: 'crack'}
    }
    with open('yolo_dataset.yaml', 'w') as f:
        yaml.dump(yaml_content, f)
        
if __name__ == '__main__':
    main()
