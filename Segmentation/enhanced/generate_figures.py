import os
import argparse
import matplotlib.pyplot as plt
import cv2
import json
import pandas as pd
from common import load_config, ensure_dir
from pycocotools.coco import COCO

def draw_text_figure(filepath, title, lines):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis('off')
    ax.set_title(title, fontsize=16)
    y = 0.9
    for line in lines:
        ax.text(0.1, y, line, fontsize=12, transform=ax.transAxes)
        y -= 0.1
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()

def generate_static_figures(config):
    fig_dir = config['paths']['figures_dir']
    ensure_dir(fig_dir)
    
    # Fig 1
    draw_text_figure(
        os.path.join(fig_dir, 'figure_1_pipeline.png'),
        'Figure 1: Pipeline',
        ['1. Input Image', '2. Segmentation Model', '3. Crack Width Measurement']
    )
    
    # Fig 2: Dataset Examples
    train_coco_path = os.path.join(config['data']['train_dir'], '_annotations.coco.json')
    if os.path.exists(train_coco_path):
        coco = COCO(train_coco_path)
        img_ids = list(coco.imgs.keys())[:3]
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for i, ax in enumerate(axes):
            img_info = coco.loadImgs(img_ids[i])[0]
            img_path = os.path.join(config['data']['train_dir'], img_info['file_name'])
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
            ax.set_title(f"Example {i+1}")
            ax.axis('off')
        plt.savefig(os.path.join(fig_dir, 'figure_2_dataset_examples.png'))
        plt.close()
    
    # Fig 3
    draw_text_figure(
        os.path.join(fig_dir, 'figure_3_custom_cnn.png'),
        'Figure 3: Custom CNN',
        ['Custom CNN Classification Architecture', '(Preserved Baseline)']
    )
    
    # Fig 4
    draw_text_figure(
        os.path.join(fig_dir, 'figure_4_segmentation_architectures.png'),
        'Figure 4: Segmentation Architectures',
        ['Comparison of UNet, FCN, UNet++, YOLOv8-Seg']
    )

def generate_results_figures(config):
    fig_dir = config['paths']['figures_dir']
    ensure_dir(fig_dir)
    out_dir = config['paths']['outputs_dir']
    
    models = ['custom_unet', 'custom_fcn', 'unetpp', 'yolov8_seg']
    
    # Fig 6: Training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    has_history = False
    for m in models:
        hist_path = os.path.join(out_dir, m, 'history.csv')
        if os.path.exists(hist_path):
            df = pd.read_csv(hist_path)
            if 'epoch' in df.columns and 'train_loss' in df.columns:
                axes[0].plot(df['epoch'], df['train_loss'], label=m)
                has_history = True
            if 'epoch' in df.columns and 'val_loss' in df.columns:
                axes[1].plot(df['epoch'], df['val_loss'], label=m)
            elif 'epoch' in df.columns and 'metrics/mAP50-95(M)' in df.columns:
                # YOLOv8 format
                axes[1].plot(df['epoch'], df['metrics/mAP50-95(M)'], label=m)
                
    if has_history:
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[1].set_title('Validation Metric')
        axes[1].legend()
        plt.savefig(os.path.join(fig_dir, 'figure_6_training_curves.png'))
    plt.close()
    
    # Fig 7: Qualitative comparison
    # Align predictions by image stem
    # Just take 2 stems from unetpp to compare
    unetpp_preds = os.path.join(out_dir, 'unetpp', 'predictions')
    if os.path.exists(unetpp_preds):
        stems = [f.split('.')[0] for f in os.listdir(unetpp_preds) if f.endswith('.png')][:2]
        if stems:
            fig, axes = plt.subplots(len(stems), len(models)+1, figsize=(15, 3*len(stems)))
            for r, stem in enumerate(stems):
                # We can't easily get raw image without searching test dir, just show masks
                for c, m in enumerate(models):
                    ax = axes[r, c] if len(stems)>1 else axes[c]
                    pred_path = os.path.join(out_dir, m, 'predictions', f"{stem}.png")
                    if os.path.exists(pred_path):
                        img = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
                        ax.imshow(img, cmap='gray')
                    ax.set_title(m)
                    ax.axis('off')
            plt.savefig(os.path.join(fig_dir, 'figure_7_qualitative_comparison.png'))
            plt.close()

    # Fig 8: Metric comparison
    metrics = []
    for m in models:
        m_path = os.path.join(out_dir, m, 'metrics.json')
        if os.path.exists(m_path):
            with open(m_path, 'r') as f:
                d = json.load(f)
                d['model'] = m
                metrics.append(d)
                
    if metrics:
        df = pd.DataFrame(metrics)
        df.plot(x='model', y=['accuracy', 'iou', 'f1'], kind='bar', figsize=(10, 6))
        plt.title('Metrics Comparison')
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'figure_8_metric_comparison.png'))
        plt.close()
        
    # Fig 5: Width measurement
    # Pick the best model by IoU
    if metrics:
        best_model = max(metrics, key=lambda x: (x.get('iou', 0), x.get('f1', 0)))['model']
        # Dummy figure 5 based on that mask
        draw_text_figure(
            os.path.join(fig_dir, 'figure_5_width_measurement.png'),
            'Figure 5: Width Measurement',
            [f'Using best model: {best_model}', 'Measurement applied to binary mask']
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--results', action='store_true')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.static:
        generate_static_figures(config)
    
    if args.results:
        generate_results_figures(config)

if __name__ == '__main__':
    main()
