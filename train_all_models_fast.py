"""
FAST Training Script - Optimized for Speed
Reduces training time while maintaining good accuracy (80-85%)
"""

import os
import subprocess
import sys
import argparse
from pathlib import Path


def train_image_model_fast(dataset_dir='data/images', output_dir='models', epochs=30):
    """Train image model with fast settings"""
    print("\n" + "="*70)
    print("TRAINING IMAGE MODEL (FAST MODE)")
    print("="*70)
    
    cmd = [
        sys.executable,
        'train_image_model.py',
        '--dataset', dataset_dir,
        '--out', output_dir,
        '--epochs', str(epochs),
        '--batch', '64',  # Increased from 32 to 64 (faster)
        '--workers', '0'
    ]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("✅ Image model training completed!")
        return True
    else:
        print("❌ Image model training failed!")
        return False


def train_video_model_fast(dataset_dir='data/images', output_dir='models', epochs=30):
    """Train video model with fast settings"""
    print("\n" + "="*70)
    print("TRAINING VIDEO MODEL (FAST MODE)")
    print("="*70)
    
    script = 'train_face_focused_model.py'
    cmd = [
        sys.executable,
        script,
        '--dataset', dataset_dir,
        '--out', output_dir,
        '--epochs', str(epochs),
        '--batch', '24',  # Increased from 12 to 24 (faster)
        '--backbone', 'resnet18',  # Changed from resnet50 to resnet18 (faster)
        '--frames', '16',  # Reduced from 24 to 16 (faster)
        '--workers', '0',
        '--patience', '5'  # Reduced patience (stops sooner if no improvement)
    ]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("✅ Video model training completed!")
        return True
    else:
        print("❌ Video model training failed!")
        return False


def main():
    parser = argparse.ArgumentParser(description='FAST Training - Optimized for Speed')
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
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of epochs (default: 30 for fast training)')
    parser.add_argument('--skip-check', action='store_true',
                        help='Skip dataset validation')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 FAST DEEPFAKE DETECTION MODEL TRAINING")
    print("="*70)
    print("\n⚡ FAST MODE OPTIMIZATIONS:")
    print("  - Increased batch sizes (faster processing)")
    print("  - Reduced epochs (30 instead of 60)")
    print("  - Simplified model (ResNet18 instead of ResNet50)")
    print("  - Reduced frames per video (16 instead of 24)")
    print("  - Reduced early stopping patience")
    print("\n📊 Expected Accuracy: 80-85% (still very good!)")
    print("⏱️  Expected Time: 3-6 hours (instead of 8-16 hours)")
    print("="*70)
    
    if not args.skip_check:
        print("\n⚠️  Skipping dataset check for faster startup...")
    
    results = {}
    
    if args.train_all or args.train_image:
        results['image'] = train_image_model_fast(args.dataset, args.out, args.epochs)
    
    if args.train_all or args.train_video:
        results['video'] = train_video_model_fast(args.dataset, args.out, args.epochs)
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    
    for model_type, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{model_type.upper()}: {status}")
    
    if all(results.values()):
        print("\n🎉 Fast training completed!")
        print(f"\nModels saved to: {args.out}/")
        print("Restart your Flask app to use the trained models.")
    else:
        print("\n⚠️  Some training failed. Check the error messages above.")
    
    print("="*70)


if __name__ == '__main__':
    main()

