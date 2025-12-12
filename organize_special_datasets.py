"""
Organize Special Dataset Structures
Handles FaceForensics, DeepfakeTIMIT, and other non-standard structures
"""

import os
import shutil
from pathlib import Path
import argparse


def organize_faceforensics(source_dir, target_dir='data/images'):
    """Organize FaceForensics dataset"""
    print("Organizing FaceForensics dataset...")
    
    source = Path(source_dir)
    target = Path(target_dir)
    
    # Create target structure
    for split in ['Train', 'Validation', 'Test']:
        for label in ['Real', 'Fake']:
            os.makedirs(target / split / label, exist_ok=True)
    
    # FaceForensics structure: dataset/original_sequences/ = Real, dataset/manipulated_sequences/ = Fake
    original_seq = source / 'dataset' / 'original_sequences'
    manipulated_seq = source / 'dataset' / 'manipulated_sequences'
    
    real_count = 0
    fake_count = 0
    
    # Copy real videos (original sequences)
    if original_seq.exists():
        for video_file in original_seq.rglob('*.mp4'):
            try:
                shutil.copy2(video_file, target / 'Train' / 'Real' / video_file.name)
                real_count += 1
            except Exception as e:
                print(f"Error copying {video_file}: {e}")
    
    # Copy fake videos (manipulated sequences - Deepfakes, Face2Face, etc.)
    if manipulated_seq.exists():
        for manipulation_type in ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']:
            manip_dir = manipulated_seq / manipulation_type
            if manip_dir.exists():
                for video_file in manip_dir.rglob('*.mp4'):
                    try:
                        shutil.copy2(video_file, target / 'Train' / 'Fake' / f"{manipulation_type}_{video_file.name}")
                        fake_count += 1
                    except Exception as e:
                        print(f"Error copying {video_file}: {e}")
    
    print(f"✅ Organized FaceForensics:")
    print(f"   Real videos: {real_count}")
    print(f"   Fake videos: {fake_count}")
    
    return real_count + fake_count


def organize_deepfaketimit(source_dir, target_dir='data/images'):
    """Organize DeepfakeTIMIT dataset"""
    print("Organizing DeepfakeTIMIT dataset...")
    print("⚠️  Note: DeepfakeTIMIT needs manual organization or specific rules")
    
    source = Path(source_dir)
    target = Path(target_dir)
    
    # Create target structure
    for split in ['Train', 'Validation', 'Test']:
        for label in ['Real', 'Fake']:
            os.makedirs(target / split / label, exist_ok=True)
    
    # DeepfakeTIMIT structure is complex - files are named with speaker/video IDs
    # Real videos usually don't have manipulation markers, fake ones do
    
    real_count = 0
    fake_count = 0
    
    # Look for all video files
    for video_file in source.rglob('*.avi'):
        filename = video_file.name.lower()
        
        # DeepfakeTIMIT fake videos often have specific patterns
        # This is a simplified approach - may need adjustment based on actual dataset
        if any(marker in filename for marker in ['fake', 'deepfake', 'swap']):
            try:
                shutil.copy2(video_file, target / 'Train' / 'Fake' / video_file.name)
                fake_count += 1
            except Exception as e:
                print(f"Error copying {video_file}: {e}")
        else:
            # Assume real if no fake markers (this may need manual review)
            try:
                shutil.copy2(video_file, target / 'Train' / 'Real' / video_file.name)
                real_count += 1
            except Exception as e:
                print(f"Error copying {video_file}: {e}")
    
    print(f"✅ Organized DeepfakeTIMIT:")
    print(f"   Real videos: {real_count}")
    print(f"   Fake videos: {fake_count}")
    print("⚠️  Please manually verify Real/Fake classification if needed!")
    
    return real_count + fake_count


def main():
    parser = argparse.ArgumentParser(description='Organize special dataset structures')
    parser.add_argument('--faceforensics', type=str, default=None,
                        help='Path to FaceForensics-master folder')
    parser.add_argument('--deepfaketimit', type=str, default=None,
                        help='Path to DeepfakeTIMIT folder')
    parser.add_argument('--target', type=str, default='data/images',
                        help='Target directory for organized data')
    
    args = parser.parse_args()
    
    total = 0
    
    if args.faceforensics:
        count = organize_faceforensics(args.faceforensics, args.target)
        total += count
    
    if args.deepfaketimit:
        count = organize_deepfaketimit(args.deepfaketimit, args.target)
        total += count
    
    if total > 0:
        print(f"\n✅ Total files organized: {total}")
        print(f"Data is now in: {args.target}")
        print("\nNext step: Run stats to check:")
        print("python prepare_dataset.py stats")
    else:
        print("\nNo datasets organized. Use --faceforensics or --deepfaketimit flags.")


if __name__ == '__main__':
    main()

