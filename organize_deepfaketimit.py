"""
Organize DeepfakeTIMIT Dataset
Handles the lower_quality and higher_quality folder structure
"""

import os
import shutil
from pathlib import Path
import argparse


def organize_deepfaketimit(source_dir, target_dir='data/images'):
    """Organize DeepfakeTIMIT dataset with lower_quality and higher_quality folders"""
    print("="*70)
    print("Organizing DeepfakeTIMIT Dataset")
    print("="*70)
    
    source = Path(source_dir)
    target = Path(target_dir)
    
    # Create target structure
    for split in ['Train', 'Validation', 'Test']:
        for label in ['Real', 'Fake']:
            os.makedirs(target / split / label, exist_ok=True)
    
    real_count = 0
    fake_count = 0
    
    # Organize files from both quality folders
    quality_folders = ['lower_quality', 'higher_quality']
    
    for quality_folder in quality_folders:
        quality_path = source / quality_folder
        if not quality_path.exists():
            print(f"⚠️  Folder not found: {quality_folder}")
            continue
        
        print(f"\nProcessing {quality_folder} folder...")
        
        # Process all video files in this quality folder
        video_extensions = ['.mov', '.avi', '.mp4', '.mkv', '.webm']
        
        for video_file in quality_path.rglob('*'):
            if video_file.is_file() and video_file.suffix.lower() in video_extensions:
                filename_lower = video_file.name.lower()
                
                # Determine if Real or Fake
                is_fake = False
                
                # Deepfake files often have patterns like:
                # - Contains speaker IDs separated by dash: "fadg0-fram1"
                # - Original files have "-original" in name
                # - Fake files have two speaker IDs (source-target)
                
                if '-original' in filename_lower:
                    # Original videos are REAL
                    label = 'Real'
                    dest_name = video_file.name
                elif any(char.isdigit() for char in filename_lower.split('-')[0] if len(filename_lower.split('-')) > 1):
                    # Files with format like "fadg0-fram1" or "sa1-video-mrcz0" are likely fakes
                    # (two speaker IDs suggests face swap)
                    parts = filename_lower.replace('.avi', '').replace('.mov', '').split('-')
                    if len(parts) >= 2:
                        # Check if it looks like speaker-speaker pattern (fake)
                        # Real videos usually just have one speaker ID
                        if any('video' in part or 'roi' in part for part in parts):
                            label = 'Fake'
                            dest_name = f"{quality_folder}_{video_file.name}"
                            is_fake = True
                        else:
                            # Could be either, but if it has two distinct parts, likely fake
                            label = 'Fake'
                            dest_name = f"{quality_folder}_{video_file.name}"
                            is_fake = True
                    else:
                        label = 'Real'
                        dest_name = f"{quality_folder}_{video_file.name}"
                else:
                    # Default: if filename suggests manipulation (has multiple IDs), treat as fake
                    # Otherwise, treat as real
                    if len(filename_lower.split('-')) > 2 or 'roi' in filename_lower:
                        label = 'Fake'
                        dest_name = f"{quality_folder}_{video_file.name}"
                        is_fake = True
                    else:
                        label = 'Real'
                        dest_name = f"{quality_folder}_{video_file.name}"
                
                # Copy to appropriate folder (70% train, 15% validation, 15% test)
                import random
                rand = random.random()
                if rand < 0.7:
                    split = 'Train'
                elif rand < 0.85:
                    split = 'Validation'
                else:
                    split = 'Test'
                
                try:
                    dest_path = target / split / label / dest_name
                    
                    # Handle duplicates
                    if dest_path.exists():
                        dest_name = f"{quality_folder}_{video_file.stem}_{random.randint(1000,9999)}{video_file.suffix}"
                        dest_path = target / split / label / dest_name
                    
                    shutil.copy2(video_file, dest_path)
                    
                    if label == 'Real':
                        real_count += 1
                    else:
                        fake_count += 1
                        
                except Exception as e:
                    print(f"⚠️  Error copying {video_file.name}: {e}")
    
    # Also handle files in root directory
    print("\nProcessing root directory files...")
    for video_file in source.glob('*.mov'):
        filename_lower = video_file.name.lower()
        
        if '-original' in filename_lower:
            label = 'Real'
        else:
            # Files without -original that have multiple parts are likely fakes
            label = 'Fake'
        
        import random
        rand = random.random()
        if rand < 0.7:
            split = 'Train'
        elif rand < 0.85:
            split = 'Validation'
        else:
            split = 'Test'
        
        try:
            dest_path = target / split / label / video_file.name
            if not dest_path.exists():
                shutil.copy2(video_file, dest_path)
                if label == 'Real':
                    real_count += 1
                else:
                    fake_count += 1
        except Exception as e:
            print(f"⚠️  Error copying {video_file.name}: {e}")
    
    print("\n" + "="*70)
    print("Organization Complete!")
    print("="*70)
    print(f"✅ Real videos organized: {real_count}")
    print(f"✅ Fake videos organized: {fake_count}")
    print(f"✅ Total: {real_count + fake_count} files")
    print(f"\nFiles are now in: {target}")
    print("\n⚠️  Note: DeepfakeTIMIT classification is based on filename patterns.")
    print("   Please verify Real/Fake labels if needed!")
    
    return real_count + fake_count


def main():
    parser = argparse.ArgumentParser(description='Organize DeepfakeTIMIT dataset')
    parser.add_argument('--source', type=str, 
                        default=r'C:\Users\Barun\Downloads\DeepfakeTIMIT',
                        help='Path to DeepfakeTIMIT folder')
    parser.add_argument('--target', type=str, default='data/images',
                        help='Target directory for organized data')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.source):
        print(f"❌ Source directory not found: {args.source}")
        print("\nPlease provide correct path:")
        print("python organize_deepfaketimit.py --source \"C:\\Users\\Barun\\Downloads\\DeepfakeTIMIT\"")
        return
    
    organize_deepfaketimit(args.source, args.target)
    
    print("\n✅ Done! Check your database:")
    print("python prepare_dataset.py stats")


if __name__ == '__main__':
    main()

