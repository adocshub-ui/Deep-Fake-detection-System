"""
Dataset Preparation and Organization Script
Helps organize files into proper dataset structure for training
"""

import os
import shutil
import argparse
from pathlib import Path
from collections import Counter
import random


def create_dataset_structure(base_dir='data'):
    """Create the proper dataset directory structure"""
    # Determine if base_dir is already 'images' or should be 'data/images'
    if base_dir.endswith('images'):
        images_base = base_dir
    else:
        images_base = os.path.join(base_dir, 'images')
    
    dirs = [
        os.path.join(images_base, 'Train/Real'),
        os.path.join(images_base, 'Train/Fake'),
        os.path.join(images_base, 'Validation/Real'),
        os.path.join(images_base, 'Validation/Fake'),
        os.path.join(images_base, 'Test/Real'),
        os.path.join(images_base, 'Test/Fake'),
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created: {dir_path}")
    
    print(f"\n✅ Dataset structure created in '{images_base}/'")
    return images_base


def get_file_type(filepath):
    """Determine if file is image, video, or audio"""
    ext = Path(filepath).suffix.lower()
    
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'}
    audio_exts = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma'}
    
    if ext in image_exts:
        return 'image'
    elif ext in video_exts:
        return 'video'
    elif ext in audio_exts:
        return 'audio'
    else:
        return None


def organize_files(source_dir, target_dir='data/images', train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Organize files from source directory into dataset structure
    
    Expected source structure:
    source_dir/
        Real/          # Real files
        Fake/          # Fake files
    OR
    source_dir/
        file1_real.jpg
        file2_fake.jpg
        ...
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1.0"
    
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    # Create target structure
    for split in ['Train', 'Validation', 'Test']:
        for label in ['Real', 'Fake']:
            os.makedirs(target_path / split / label, exist_ok=True)
    
    real_files = []
    fake_files = []
    
    # Collect files - try organized structure first
    if (source_path / 'Real').exists() and (source_path / 'Fake').exists():
        print("Detected organized structure (Real/ and Fake/ folders)")
        real_files = list((source_path / 'Real').rglob('*.*'))
        fake_files = list((source_path / 'Fake').rglob('*.*'))
    else:
        # Try to detect from filenames
        print("Detecting files from filenames...")
        all_files = list(source_path.rglob('*.*'))
        
        for file in all_files:
            filename_lower = file.name.lower()
            if any(keyword in filename_lower for keyword in ['real', 'genuine', 'authentic', 'true']):
                real_files.append(file)
            elif any(keyword in filename_lower for keyword in ['fake', 'deepfake', 'ai', 'generated', 'synthetic', 'fake']):
                fake_files.append(file)
            else:
                # Ask user or skip
                print(f"⚠️  Could not determine label for: {file.name}")
    
    # Filter by file type
    real_files = [f for f in real_files if get_file_type(str(f)) in ['image', 'video']]
    fake_files = [f for f in fake_files if get_file_type(str(f)) in ['image', 'video']]
    
    print(f"\nFound:")
    print(f"  Real files: {len(real_files)}")
    print(f"  Fake files: {len(fake_files)}")
    
    if len(real_files) == 0 and len(fake_files) == 0:
        print("❌ No files found! Check your source directory.")
        return
    
    # Shuffle and split
    random.shuffle(real_files)
    random.shuffle(fake_files)
    
    def split_files(files):
        n = len(files)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train = files[:train_end]
        val = files[train_end:val_end]
        test = files[val_end:]
        
        return train, val, test
    
    real_train, real_val, real_test = split_files(real_files)
    fake_train, fake_val, fake_test = split_files(fake_files)
    
    # Copy files
    splits = {
        'Train': {'Real': real_train, 'Fake': fake_train},
        'Validation': {'Real': real_val, 'Fake': fake_val},
        'Test': {'Real': real_test, 'Fake': fake_test},
    }
    
    total_copied = 0
    for split_name, labels in splits.items():
        for label_name, files in labels.items():
            target_folder = target_path / split_name / label_name
            for file in files:
                try:
                    shutil.copy2(file, target_folder / file.name)
                    total_copied += 1
                except Exception as e:
                    print(f"⚠️  Error copying {file.name}: {e}")
    
    print(f"\n✅ Copied {total_copied} files to dataset structure")
    print_dataset_stats(target_dir)


def print_dataset_stats(dataset_dir='data/images'):
    """Print statistics about the dataset"""
    dataset_path = Path(dataset_dir)
    
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    stats = {}
    for split in ['Train', 'Validation', 'Test']:
        stats[split] = {}
        for label in ['Real', 'Fake']:
            folder = dataset_path / split / label
            if folder.exists():
                files = list(folder.glob('*.*'))
                stats[split][label] = len(files)
            else:
                stats[split][label] = 0
    
    # Print table
    print(f"\n{'Split':<15} {'Real':<15} {'Fake':<15} {'Total':<15}")
    print("-" * 60)
    
    total_real = 0
    total_fake = 0
    
    for split in ['Train', 'Validation', 'Test']:
        real_count = stats[split]['Real']
        fake_count = stats[split]['Fake']
        total = real_count + fake_count
        
        total_real += real_count
        total_fake += fake_count
        
        print(f"{split:<15} {real_count:<15} {fake_count:<15} {total:<15}")
    
    print("-" * 60)
    print(f"{'TOTAL':<15} {total_real:<15} {total_fake:<15} {total_real + total_fake:<15}")
    
    # Balance check
    balance_ratio = min(total_real, total_fake) / max(total_real, total_fake) if max(total_real, total_fake) > 0 else 0
    print(f"\nBalance Ratio: {balance_ratio:.2%} (1.0 = perfectly balanced)")
    
    if balance_ratio < 0.7:
        print("⚠️  WARNING: Dataset is imbalanced! Try to get more samples for the smaller class.")
    elif balance_ratio < 0.9:
        print("ℹ️  Dataset is somewhat imbalanced. Consider adding more samples.")
    else:
        print("✅ Dataset is well-balanced!")
    
    # Minimum requirements check
    print("\nMinimum Requirements Check:")
    print("-" * 60)
    
    min_train = 500
    min_total = 1000
    
    if total_real + total_fake < min_total:
        print(f"⚠️  Total samples ({total_real + total_fake}) is below minimum ({min_total})")
        print(f"   Recommended: 2,000-5,000 samples for good accuracy")
    else:
        print(f"✅ Total samples ({total_real + total_fake}) meets minimum requirements")
    
    if stats['Train']['Real'] + stats['Train']['Fake'] < min_train:
        print(f"⚠️  Training samples ({stats['Train']['Real'] + stats['Train']['Fake']}) is below minimum ({min_train})")
    else:
        print(f"✅ Training samples ({stats['Train']['Real'] + stats['Train']['Fake']}) meets minimum requirements")
    
    print("="*60)


def validate_dataset(dataset_dir='data/images'):
    """Validate dataset quality and structure"""
    dataset_path = Path(dataset_dir)
    
    print("\n" + "="*60)
    print("DATASET VALIDATION")
    print("="*60)
    
    issues = []
    
    # Check structure
    required_dirs = [
        'Train/Real', 'Train/Fake',
        'Validation/Real', 'Validation/Fake',
        'Test/Real', 'Test/Fake',
    ]
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if not full_path.exists():
            issues.append(f"Missing directory: {dir_path}")
    
    # Check for empty directories
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if full_path.exists():
            files = list(full_path.glob('*.*'))
            if len(files) == 0:
                issues.append(f"Empty directory: {dir_path}")
    
    # Check file formats
    supported_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp',
                      '.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'}
    
    for dir_path in required_dirs:
        full_path = dataset_path / dir_path
        if full_path.exists():
            for file in full_path.glob('*.*'):
                if file.suffix.lower() not in supported_exts:
                    issues.append(f"Unsupported file format: {file}")
                    break  # Only report once per directory
    
    if issues:
        print("\n⚠️  ISSUES FOUND:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n✅ No issues found! Dataset structure is valid.")
    
    print_dataset_stats(dataset_dir)
    
    return len(issues) == 0


def main():
    parser = argparse.ArgumentParser(description='Dataset preparation and organization tool')
    parser.add_argument('command', choices=['create', 'organize', 'stats', 'validate'],
                        help='Command to execute')
    parser.add_argument('--source', type=str, default=None,
                        help='Source directory for organize command')
    parser.add_argument('--target', type=str, default='data/images',
                        help='Target dataset directory')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                        help='Ratio of training data (default: 0.7)')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='Ratio of validation data (default: 0.15)')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='Ratio of test data (default: 0.15)')
    
    args = parser.parse_args()
    
    if args.command == 'create':
        create_dataset_structure(args.target)
    
    elif args.command == 'organize':
        if args.source is None:
            print("❌ Error: --source directory required for organize command")
            return
        if not os.path.exists(args.source):
            print(f"❌ Error: Source directory '{args.source}' does not exist")
            return
        organize_files(args.source, args.target, args.train_ratio, args.val_ratio, args.test_ratio)
    
    elif args.command == 'stats':
        print_dataset_stats(args.target)
    
    elif args.command == 'validate':
        validate_dataset(args.target)


if __name__ == '__main__':
    main()

