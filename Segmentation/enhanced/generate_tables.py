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
    
    models = ['custom_unet', 'custom_fcn', 'unetpp', 'yolov8_seg']
    
    rows = []
    for m in models:
        m_path = os.path.join(out_dir, m, 'metrics.json')
        if os.path.exists(m_path):
            with open(m_path, 'r') as f:
                d = json.load(f)
                d['Model'] = m
                rows.append(d)
        else:
            # Add with N/A
            rows.append({'Model': m, 'accuracy': 'N/A', 'iou': 'N/A', 'precision': 'N/A', 'recall': 'N/A', 'f1': 'N/A'})
            
    df = pd.DataFrame(rows)
    # Reorder columns
    cols = ['Model', 'accuracy', 'iou', 'precision', 'recall', 'f1']
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols]
    
    df.to_csv(os.path.join(tbl_dir, 'table_4_metrics.csv'), index=False)
    with open(os.path.join(tbl_dir, 'table_4_metrics.md'), 'w') as f:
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
