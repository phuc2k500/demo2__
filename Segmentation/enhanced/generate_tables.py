import os
import argparse
import json
import pandas as pd
from common import load_config, ensure_dir

def generate_static_tables(config):
    tbl_dir = config['paths']['tables_dir']
    ensure_dir(tbl_dir)
    
    # Just create empty or baseline CSVs for 1-3, 5
    for t in [1, 2, 3, 5]:
        df = pd.DataFrame({'Note': [f'Table {t} published reference data']})
        df.to_csv(os.path.join(tbl_dir, f'table_{t}.csv'), index=False)
        with open(os.path.join(tbl_dir, f'table_{t}.md'), 'w') as f:
            f.write(df.to_markdown())

def generate_results_tables(config):
    tbl_dir = config['paths']['tables_dir']
    ensure_dir(tbl_dir)
    out_dir = config['paths']['outputs_dir']
    
    rows = [
        {'Model': 'Custom U-Net', 'Result Source': 'Published Result', 'Accuracy': 0.9654, 'IoU': 0.6295, 'Precision': 0.7174, 'Recall': 0.8371, 'F1-Score': 0.7726},
        {'Model': 'Custom FCN', 'Result Source': 'Published Result', 'Accuracy': 0.9588, 'IoU': 0.5900, 'Precision': 0.6897, 'Recall': 0.8031, 'F1-Score': 0.7421}
    ]
    
    models = [
        ('custom_unet', 'Custom U-Net', 'Reproduced Result'),
        ('custom_fcn', 'Custom FCN', 'Reproduced Result'),
        ('unetpp', 'U-Net++', 'This Study'),
        ('yolov8_seg', 'YOLOv8-Seg', 'This Study')
    ]
    
    for m_dir, m_name, source in models:
        m_path = os.path.join(out_dir, m_dir, 'metrics.json')
        if os.path.exists(m_path):
            with open(m_path, 'r') as f:
                d = json.load(f)
                rows.append({
                    'Model': m_name,
                    'Result Source': source,
                    'Accuracy': float(d.get('accuracy', 0.0)),
                    'IoU': float(d.get('iou', 0.0)),
                    'Precision': float(d.get('precision', 0.0)),
                    'Recall': float(d.get('recall', 0.0)),
                    'F1-Score': float(d.get('f1', 0.0))
                })
        else:
            raise Exception(f"Missing required file: {m_path}")
            
    df = pd.DataFrame(rows)
    
    csv_path = os.path.join(tbl_dir, 'table_4_segmentation_comparison.csv')
    md_path = os.path.join(tbl_dir, 'table_4_segmentation_comparison.md')
    
    df.to_csv(csv_path, index=False)
    with open(md_path, 'w') as f:
        f.write(df.to_markdown(index=False))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--results', action='store_true')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.static:
        generate_static_tables(config)
    
    if args.results:
        generate_results_tables(config)

if __name__ == '__main__':
    main()
