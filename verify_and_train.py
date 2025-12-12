"""
Quick Verification and Training Script
Checks your dataset and starts training
"""

import os
import sys
import subprocess
from pathlib import Path


def check_dataset(dataset_dir='data/images'):
    """Check if dataset is ready for training"""
    print("="*70)
    print("Dataset Verification")
    print("="*70)
    
    from prepare_dataset import print_dataset_stats, validate_dataset
    
    # Check stats
    print_dataset_stats(dataset_dir)
    
    # Validate
    print("\n")
    is_valid = validate_dataset(dataset_dir)
    
    return is_valid


def start_training(dataset_dir='data/images', model_type='video'):
    """Start training process"""
    print("\n" + "="*70)
    print("Starting Training")
    print("="*70)
    
    if model_type == 'video':
        print("\nTraining Video Model (Face-Focused)...")
        cmd = [
            sys.executable,
            'train_face_focused_model.py',
            '--dataset', dataset_dir,
            '--out', 'models',
            '--epochs', '50',
            '--batch', '12',
            '--backbone', 'resnet50',
            '--frames', '24'
        ]
    elif model_type == 'image':
        print("\nTraining Image Model...")
        cmd = [
            sys.executable,
            'train_image_model.py',
            '--dataset', dataset_dir,
            '--out', 'models',
            '--epochs', '30',
            '--batch', '32'
        ]
    elif model_type == 'all':
        print("\nTraining All Models...")
        cmd = [
            sys.executable,
            'train_all_models.py',
            '--train-all',
            '--dataset', dataset_dir,
            '--epochs', '40'
        ]
    else:
        print(f"Unknown model type: {model_type}")
        return False
    
    print(f"\nRunning: {' '.join(cmd)}")
    print("\n⚠️  This will take several hours. Do not interrupt!")
    print("Press Ctrl+C to cancel, or wait for training to complete.\n")
    
    response = input("Start training? (y/n): ")
    if response.lower() != 'y':
        print("Training cancelled.")
        return False
    
    try:
        subprocess.run(cmd)
        print("\n✅ Training completed!")
        return True
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user.")
        return False
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        return False


def main():
    print("="*70)
    print("Dataset Verification and Training")
    print("="*70)
    
    # Check dataset
    is_valid = check_dataset()
    
    if not is_valid:
        print("\n❌ Dataset has issues. Please fix them before training.")
        print("\nTips:")
        print("  - Run: python prepare_dataset.py validate")
        print("  - Run: python prepare_dataset.py stats")
        print("  - Fix missing directories or files")
        return
    
    print("\n✅ Dataset is valid and ready for training!")
    
    # Ask what to train
    print("\nWhat would you like to train?")
    print("  1. Video Model (Face-Focused) - Recommended")
    print("  2. Image Model")
    print("  3. All Models")
    print("  4. Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        start_training(model_type='video')
    elif choice == '2':
        start_training(model_type='image')
    elif choice == '3':
        start_training(model_type='all')
    else:
        print("Exiting...")


if __name__ == '__main__':
    main()

