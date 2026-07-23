import os
import argparse
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Prepare YOLO data
    print("Preparing YOLO data...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'prepare_yolo.py'), '--config', args.config], check=True)
    
    # 2. Train Custom U-Net baseline
    print("Training Custom U-Net...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'train_baseline.py'), '--config', args.config, '--model', 'custom_unet'], check=True)
    
    # 3. Train Custom FCN baseline
    print("Training Custom FCN...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'train_baseline.py'), '--config', args.config, '--model', 'custom_fcn'], check=True)
    
    # 4. Train UNet++
    print("Training UNet++...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'train_unetpp.py'), '--config', args.config], check=True)
    
    # 5. Train YOLOv8-Seg
    print("Training YOLOv8-Seg...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'train_yolov8_seg.py'), '--config', args.config], check=True)
    
    # 6. Generate Static Figures and Tables
    print("Generating static figures and tables...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'generate_figures.py'), '--config', args.config, '--static'], check=True)
    subprocess.run([sys.executable, os.path.join(script_dir, 'generate_tables.py'), '--config', args.config, '--static'], check=True)

    # 7. Generate Result Figures and Tables
    print("Generating result figures and tables...")
    subprocess.run([sys.executable, os.path.join(script_dir, 'generate_figures.py'), '--config', args.config, '--results'], check=True)
    subprocess.run([sys.executable, os.path.join(script_dir, 'generate_tables.py'), '--config', args.config, '--results'], check=True)

if __name__ == '__main__':
    main()
