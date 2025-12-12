"""
Complete Training Script for All Models
Trains image, video, and audio models with proper dataset
"""

import os
import subprocess
import sys
import argparse
from pathlib import Path


def check_dataset(dataset_dir='data/images'):
    """Check if dataset exists and has sufficient data"""
    dataset_path = Path(dataset_dir)
    
    required_dirs = [
        'Train/Real', 'Train/Fake',
        'Validation/Real', 'Validation/Fake',
        'Test/Real', 'Test/Fake',
    ]
    
    print("Checking dataset...")
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if not full_path.exists():
            print(f"❌ Missing: {dir_path}")
            return False
    
    # Count files
    train_real = len(list((dataset_path / 'Train' / 'Real').glob('*.*')))
    train_fake = len(list((dataset_path / 'Train' / 'Fake').glob('*.*')))
    
    total_train = train_real + train_fake
    
    print(f"✅ Dataset found:")
    print(f"   Train Real: {train_real}")
    print(f"   Train Fake: {train_fake}")
    print(f"   Total Train: {total_train}")
    
    if total_train < 500:
        print(f"\n⚠️  WARNING: Only {total_train} training samples.")
        print("   Recommended: At least 2,000-5,000 samples for good accuracy.")
        response = input("   Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return False
    
    return True


def train_image_model(dataset_dir='data/images', output_dir='models', epochs=30):
    """Train image deepfake detection model"""
    print("\n" + "="*70)
    print("TRAINING IMAGE MODEL")
    print("="*70)
    
    cmd = [
        sys.executable,
        'train_image_model.py',
        '--dataset', dataset_dir,
        '--out', output_dir,
        '--epochs', str(epochs),
        '--batch', '32',
        '--workers', '0'  # Set to 0 to avoid pickling issues
    ]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("✅ Image model training completed!")
        return True
    else:
        print("❌ Image model training failed!")
        return False


def train_video_model(dataset_dir='data/images', output_dir='models', epochs=40, model_type='face_focused'):
    """Train video deepfake detection model"""
    print("\n" + "="*70)
    print(f"TRAINING VIDEO MODEL ({model_type})")
    print("="*70)
    
    if model_type == 'face_focused':
        script = 'train_face_focused_model.py'
        cmd = [
            sys.executable,
            script,
            '--dataset', dataset_dir,
            '--out', output_dir,
            '--epochs', str(epochs),
            '--batch', '12',
            '--backbone', 'resnet50',
            '--frames', '24',
            '--workers', '0'  # Set to 0 to avoid pickling issues
        ]
    elif model_type == 'temporal':
        script = 'train_video_model_advanced.py'
        cmd = [
            sys.executable,
            script,
            '--dataset', dataset_dir,
            '--out', output_dir,
            '--epochs', str(epochs),
            '--batch', '16',
            '--model-type', 'temporal_cnn',
            '--backbone', 'resnet50',
            '--frames', '24',
            '--workers', '0'  # Set to 0 to avoid pickling issues
        ]
    else:
        print(f"Unknown model type: {model_type}")
        return False
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print(f"✅ Video model ({model_type}) training completed!")
        return True
    else:
        print(f"❌ Video model ({model_type}) training failed!")
        return False


def main():
    parser = argparse.ArgumentParser(description='Train all deepfake detection models')
    parser.add_argument('--dataset', type=str, default='data/images',
                        help='Dataset directory')
    parser.add_argument('--out', type=str, default='models',
                        help='Output directory for models')
    parser.add_argument('--train-image', action='store_true',
                        help='Train image model')
    parser.add_argument('--train-video', action='store_true',
                        help='Train video model')
    parser.add_argument('--train-all', action='store_true',
                        help='Train all models')
    parser.add_argument('--video-type', type=str, default='face_focused',
                        choices=['face_focused', 'temporal'],
                        help='Video model type')
    parser.add_argument('--epochs', type=int, default=40,
                        help='Number of epochs')
    parser.add_argument('--skip-check', action='store_true',
                        help='Skip dataset validation')
    
    args = parser.parse_args()
    
    print("="*70)
    print("DEEPFAKE DETECTION MODEL TRAINING")
    print("="*70)
    
    # Check dataset
    if not args.skip_check:
        if not check_dataset(args.dataset):
            print("\n❌ Dataset check failed. Please prepare your dataset first.")
            print("   Use: python prepare_dataset.py create")
            print("   Then: python prepare_dataset.py organize --source <your_data>")
            return
    else:
        print("⚠️  Skipping dataset check...")
    
    results = {}
    
    # Train models based on flags
    if args.train_all or args.train_image:
        results['image'] = train_image_model(args.dataset, args.out, args.epochs)
    
    if args.train_all or args.train_video:
        results['video'] = train_video_model(args.dataset, args.out, args.epochs, args.video_type)
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    
    for model_type, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{model_type.upper()}: {status}")
    
    if all(results.values()):
        print("\n🎉 All training completed successfully!")
        print(f"\nModels saved to: {args.out}/")
        print("Restart your Flask app to use the trained models.")
    else:
        print("\n⚠️  Some training failed. Check the error messages above.")
    
    print("="*70)


if __name__ == '__main__':
    main()

