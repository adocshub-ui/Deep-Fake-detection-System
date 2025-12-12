"""
Automated Database Builder for Deepfake Detection
Downloads and organizes datasets automatically
"""

import os
import sys
import subprocess
import json
from pathlib import Path
import requests
from tqdm import tqdm


def check_and_install_dependencies():
    """Install required packages"""
    print("Checking dependencies...")
    packages = ['requests', 'tqdm']
    
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"✅ {pkg} installed")
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg], 
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def create_database_structure():
    """Create the database folder structure"""
    print("\nCreating database structure...")
    
    from prepare_dataset import create_dataset_structure
    base_dir = create_dataset_structure('data')
    
    print("✅ Database structure created!")
    return base_dir


def download_sample_datasets(output_dir='data/downloads/samples'):
    """Download sample datasets from public sources"""
    print("\n" + "="*70)
    print("Downloading Sample Datasets")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Create instructions file
    instructions = """
# Sample Dataset Download Instructions

## Option 1: Download from Kaggle (Easiest)

1. Install Kaggle API:
   pip install kaggle

2. Get your Kaggle API credentials:
   - Go to: https://www.kaggle.com/settings/account
   - Download kaggle.json
   - Place in: C:/Users/<your_username>/.kaggle/kaggle.json

3. Download DFDC Preview:
   kaggle competitions download -c deepfake-detection-challenge

## Option 2: Download from GitHub Repositories

### Celeb-DF:
- Visit: https://github.com/yuezunli/celeb-deepfakeforensics
- Follow their download instructions
- Download from Google Drive link

### FaceForensics++:
- Visit: https://github.com/ondyari/FaceForensics
- Follow their download instructions
- Use their download script

## Option 3: Use Public Test Samples

Search GitHub for:
- "deepfake dataset sample"
- "deepfake detection dataset"
- Public domain test sets
"""
    
    with open(os.path.join(output_dir, 'DOWNLOAD_INSTRUCTIONS.md'), 'w', encoding='utf-8') as f:
        f.write(instructions)
    
    print(f"✅ Download instructions saved to: {output_dir}/DOWNLOAD_INSTRUCTIONS.md")
    
    # Try to download a small sample if possible
    print("\n⚠️  Note: Most datasets require manual download or API access.")
    print("   See DOWNLOAD_INSTRUCTIONS.md for detailed steps.")
    
    return output_dir


def organize_downloaded_data(source_dir, target_dir='data/images'):
    """Organize downloaded data into training format"""
    print("\n" + "="*70)
    print("Organizing Downloaded Data")
    print("="*70)
    
    if not os.path.exists(source_dir):
        print(f"❌ Source directory not found: {source_dir}")
        return False
    
    from prepare_dataset import organize_files
    
    try:
        organize_files(source_dir, target_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        print(f"\n✅ Data organized successfully!")
        
        # Show stats
        from prepare_dataset import print_dataset_stats
        print_dataset_stats(target_dir)
        
        return True
    except Exception as e:
        print(f"❌ Error organizing data: {e}")
        return False


def create_database_from_existing(output_dir='data/images'):
    """Create database structure and check for existing data"""
    print("\n" + "="*70)
    print("Database Setup")
    print("="*70)
    
    # Create structure
    create_database_structure()
    
    # Check if data already exists
    train_real = Path(output_dir) / 'Train' / 'Real'
    train_fake = Path(output_dir) / 'Train' / 'Fake'
    
    if train_real.exists() and train_fake.exists():
        real_files = list(train_real.glob('*.*'))
        fake_files = list(train_fake.glob('*.*'))
        
        if len(real_files) > 0 or len(fake_files) > 0:
            print(f"\n✅ Found existing data:")
            print(f"   Real files: {len(real_files)}")
            print(f"   Fake files: {len(fake_files)}")
            
            from prepare_dataset import print_dataset_stats
            print_dataset_stats(output_dir)
            
            return True
    
    print("\n⚠️  No data found in database.")
    print("   You need to add Real and Fake videos/images.")
    print("\n   Options:")
    print("   1. Download from public datasets (see DOWNLOAD_INSTRUCTIONS.md)")
    print("   2. Use your own files (organize with prepare_dataset.py)")
    
    return False


def create_download_script():
    """Create automated download script"""
    script_content = '''"""
Automated Dataset Downloader
Downloads public deepfake datasets
"""

import os
import subprocess
import sys

def setup_kaggle():
    """Setup Kaggle API"""
    print("Setting up Kaggle API...")
    
    try:
        import kaggle
        print("✅ Kaggle already installed")
    except ImportError:
        print("Installing Kaggle...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaggle'])
    
    print("\n⚠️  You need to configure Kaggle:")
    print("1. Go to: https://www.kaggle.com/settings/account")
    print("2. Create API token")
    print("3. Download kaggle.json")
    print("4. Place in: C:/Users/<username>/.kaggle/kaggle.json")
    
    input("\nPress Enter after configuring Kaggle...")

def download_dfdc():
    """Download DFDC Preview dataset"""
    try:
        import kaggle
        
        output_dir = "data/downloads/dfdc"
        os.makedirs(output_dir, exist_ok=True)
        
        print("Downloading DFDC Preview...")
        print("⚠️  This is a large download (~5GB). Make sure you have space!")
        
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            print("Cancelled.")
            return
        
        kaggle.api.dataset_download_files(
            "deepfake-detection-challenge",
            path=output_dir,
            unzip=True
        )
        
        print(f"✅ Downloaded to {output_dir}")
        print("Now organize with: python build_database.py --organize data/downloads/dfdc")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure Kaggle is configured correctly.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--setup-kaggle', action='store_true')
    parser.add_argument('--download-dfdc', action='store_true')
    
    args = parser.parse_args()
    
    if args.setup_kaggle:
        setup_kaggle()
    elif args.download_dfdc:
        download_dfdc()
    else:
        print("Options:")
        print("  --setup-kaggle    Setup Kaggle API")
        print("  --download-dfdc   Download DFDC dataset")
'''
    
    script_path = 'download_datasets_auto.py'
    with open(script_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"✅ Download script created: {script_path}")
    return script_path


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Build deepfake detection database')
    parser.add_argument('--create', action='store_true',
                        help='Create database structure')
    parser.add_argument('--organize', type=str, default=None,
                        help='Organize downloaded data (provide source directory)')
    parser.add_argument('--target', type=str, default='data/images',
                        help='Target directory for organized data')
    parser.add_argument('--check', action='store_true',
                        help='Check existing database')
    parser.add_argument('--full-setup', action='store_true',
                        help='Full database setup (create structure + instructions)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("Deepfake Detection Database Builder")
    print("="*70)
    
    # Install dependencies
    check_and_install_dependencies()
    
    if args.organize:
        # Organize downloaded data
        organize_downloaded_data(args.organize, args.target)
    
    elif args.check:
        # Check existing database
        create_database_from_existing(args.target)
    
    elif args.full_setup:
        # Full setup
        create_database_structure()
        download_sample_datasets()
        create_download_script()
        create_database_from_existing()
        
        print("\n" + "="*70)
        print("Database Setup Complete!")
        print("="*70)
        print("\nNext steps:")
        print("1. Download datasets (see data/downloads/samples/DOWNLOAD_INSTRUCTIONS.md)")
        print("2. Organize: python build_database.py --organize <source_dir>")
        print("3. Train: python train_all_models.py --train-all")
    
    elif args.create:
        # Just create structure
        create_database_structure()
        print("\n✅ Database structure created!")
        print("Now add your files to:")
        print("  - data/images/Train/Real/")
        print("  - data/images/Train/Fake/")
    
    else:
        # Default: full setup
        print("\nRunning full database setup...")
        create_database_structure()
        download_sample_datasets()
        create_download_script()
        
        # Check existing data
        has_data = create_database_from_existing()
        
        if not has_data:
            print("\n" + "="*70)
            print("Database Structure Created!")
            print("="*70)
            print("\n📁 Folder structure ready at: data/images/")
            print("\n📝 Next steps:")
            print("1. Add your Real videos/images to: data/images/Train/Real/")
            print("2. Add your Fake videos/images to: data/images/Train/Fake/")
            print("3. Or download public datasets (see DOWNLOAD_INSTRUCTIONS.md)")
            print("4. Organize: python build_database.py --organize <source>")
            print("5. Train: python train_all_models.py --train-all")


if __name__ == '__main__':
    main()

