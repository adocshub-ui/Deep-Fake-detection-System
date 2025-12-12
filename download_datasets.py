"""
Automated Dataset Downloader for Deepfake Detection Training
Downloads public datasets and organizes them into proper format
"""

import os
import argparse
import requests
import zipfile
import tarfile
from pathlib import Path
import subprocess
import sys
from tqdm import tqdm
import json


def download_file(url, output_path, description="Downloading"):
    """Download a file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'wb') as f, tqdm(
        desc=description,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
    
    return os.path.exists(output_path)


def extract_zip(zip_path, extract_to):
    """Extract zip file"""
    print(f"Extracting {zip_path} to {extract_to}...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"✅ Extracted to {extract_to}")


def extract_tar(tar_path, extract_to):
    """Extract tar/tar.gz file"""
    print(f"Extracting {tar_path} to {extract_to}...")
    os.makedirs(extract_to, exist_ok=True)
    mode = 'r:gz' if tar_path.endswith('.gz') else 'r'
    with tarfile.open(tar_path, mode) as tar_ref:
        tar_ref.extractall(extract_to)
    print(f"✅ Extracted to {extract_to}")


def download_faceforensics_samples(output_dir='data/downloads/faceforensics'):
    """Download sample from FaceForensics++ dataset"""
    print("\n" + "="*70)
    print("FaceForensics++ Dataset")
    print("="*70)
    print("Note: Full dataset requires academic access.")
    print("Downloading sample/preview data...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # FaceForensics++ is available but requires academic access
    # We'll provide instructions and download script for manual download
    instructions = """
FaceForensics++ Dataset:
========================
This is a large academic dataset. To download:

1. Visit: https://github.com/ondyari/FaceForensics
2. Read the README for download instructions
3. Or use the provided script below

The dataset contains:
- Real videos from YouTube
- Fake videos (DeepFakes, Face2Face, FaceSwap, NeuralTextures)
- Split: Train/Val/Test with labels

Size: ~1.4 TB (full dataset)
"""
    print(instructions)
    
    # Create download script
    download_script = output_dir + "/download_faceforensics.sh"
    with open(download_script.replace('.sh', '.bat'), 'w') as f:
        f.write("""@echo off
REM FaceForensics++ Download Script
REM Visit: https://github.com/ondyari/FaceForensics
REM Follow their instructions for downloading

echo FaceForensics++ requires academic access
echo Please visit: https://github.com/ondyari/FaceForensics
echo And follow their download instructions
pause
""")
    
    print(f"✅ Download script created: {download_script}")
    return False  # Requires manual download


def download_celebrity_deepfake(output_dir='data/downloads/celebdf'):
    """Download Celeb-DF dataset information"""
    print("\n" + "="*70)
    print("Celeb-DF Dataset")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    info = """
Celeb-DF Dataset Information:
==============================
Website: https://github.com/yuezunli/celeb-deepfakeforensics

This dataset contains:
- Real videos of celebrities
- Deepfake videos (high quality)

To download:
1. Visit: https://github.com/yuezunli/celeb-deepfakeforensics
2. Follow their download instructions
3. Dataset is available on Google Drive (requires permission)

Size: ~5 GB
"""
    print(info)
    
    # Create README with instructions
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, 'w') as f:
        f.write(info)
        f.write("\n\nDownload Steps:\n")
        f.write("1. Visit the GitHub repository\n")
        f.write("2. Request access if needed\n")
        f.write("3. Download using provided links\n")
        f.write("4. Extract to this folder\n")
    
    print(f"✅ Instructions saved to: {readme_path}")
    return False  # Requires manual download


def download_deepfakedetection_challenge(output_dir='data/downloads/dfdc'):
    """Download DFDC Preview dataset"""
    print("\n" + "="*70)
    print("Deepfake Detection Challenge (DFDC) Preview")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # DFDC Preview dataset URL (this might need updating)
    dfdc_info = """
DFDC Preview Dataset:
=====================
Website: https://www.kaggle.com/c/deepfake-detection-challenge

This dataset contains:
- Real videos
- Deepfake videos (various methods)

To download:
1. Visit: https://www.kaggle.com/c/deepfake-detection-challenge
2. Sign up/login to Kaggle
3. Go to Data tab
4. Download train_sample_videos.zip (small preview)
5. Or download full dataset (requires competition access)

Size: Preview ~5GB, Full ~470GB
"""
    print(dfdc_info)
    
    # Check if kaggle is available
    try:
        import kaggle
        print("\n✅ Kaggle API available")
        print("You can download using: kaggle competitions download -c deepfake-detection-challenge")
    except ImportError:
        print("\n⚠️  Kaggle API not installed")
        print("Install: pip install kaggle")
        print("Then configure: kaggle.json in ~/.kaggle/")
    
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, 'w') as f:
        f.write(dfdc_info)
    
    print(f"✅ Instructions saved to: {readme_path}")
    return False  # Requires Kaggle access


def download_sample_deepfake_videos(output_dir='data/downloads/samples'):
    """Download some sample deepfake videos from public sources"""
    print("\n" + "="*70)
    print("Downloading Sample Deepfake Videos")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Note: We can't download copyrighted content automatically
    # Instead, we'll create a script to help users get samples
    
    info = """
Sample Deepfake Videos:
======================
For training/testing, you can:

1. Create your own using deepfake tools:
   - DeepFaceLab: https://github.com/iperov/DeepFaceLab
   - FaceSwap: https://github.com/deepfakes/faceswap
   - Wav2Lip: https://github.com/Rudrabha/Wav2Lip

2. Use public test samples:
   - Various deepfake demo videos online
   - Academic paper supplementary materials
   - Public domain test sets

3. Download from:
   - GitHub repositories with sample datasets
   - Academic research datasets
   - Open source deepfake projects
"""
    print(info)
    
    # Create a helper script
    script_path = os.path.join(output_dir, "get_samples.py")
    script_content = '''"""
Helper script to organize manually downloaded samples
Put your downloaded Real and Fake videos in respective folders
"""
import os
import shutil
from pathlib import Path

def organize_samples(source_dir, target_dir):
    """Organize manually downloaded samples"""
    source = Path(source_dir)
    target = Path(target_dir)
    
    # Create target structure
    (target / "Real").mkdir(parents=True, exist_ok=True)
    (target / "Fake").mkdir(parents=True, exist_ok=True)
    
    # Look for files
    for file in source.rglob("*.*"):
        if file.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv', '.jpg', '.jpeg', '.png']:
            # Try to determine if Real or Fake from filename or folder
            filename = file.name.lower()
            if any(kw in filename for kw in ['real', 'genuine', 'authentic']):
                shutil.copy2(file, target / "Real" / file.name)
            elif any(kw in filename for kw in ['fake', 'deepfake', 'ai', 'generated']):
                shutil.copy2(file, target / "Fake" / file.name)
            else:
                print(f"Could not determine: {file.name}")
    
    print(f"Organized samples to {target_dir}")

if __name__ == '__main__':
    organize_samples('downloads/manual', 'data/downloads/organized')
'''
    
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"✅ Helper script created: {script_path}")
    return True


def download_from_kaggle(dataset_name, output_dir):
    """Download dataset from Kaggle using Kaggle API"""
    try:
        import kaggle
        print(f"\nDownloading {dataset_name} from Kaggle...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Download dataset
        kaggle.api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
        
        print(f"✅ Downloaded to {output_dir}")
        return True
    except ImportError:
        print("❌ Kaggle API not installed")
        print("Install: pip install kaggle")
        print("Configure: Place kaggle.json in ~/.kaggle/ or C:/Users/<username>/.kaggle/")
        return False
    except Exception as e:
        print(f"❌ Error downloading: {e}")
        return False


def create_download_helper():
    """Create a comprehensive download helper script"""
    helper_content = '''"""
Comprehensive Dataset Download Helper
Automates downloading from various sources
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    packages = ['requests', 'tqdm', 'kaggle']
    for pkg in packages:
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg])

def download_via_git_clone(repo_url, output_dir):
    """Clone git repository with dataset"""
    print(f"Cloning {repo_url}...")
    os.makedirs(output_dir, exist_ok=True)
    subprocess.run(['git', 'clone', repo_url, output_dir])

def main():
    print("Dataset Download Helper")
    print("="*70)
    
    # Install requirements
    install_requirements()
    
    # Instructions for major datasets
    print("\nMajor Deepfake Datasets:")
    print("-" * 70)
    print("1. FaceForensics++: https://github.com/ondyari/FaceForensics")
    print("2. Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics")
    print("3. DFDC: https://www.kaggle.com/c/deepfake-detection-challenge")
    print("4. DeepFakeTIMIT: https://www.idiap.ch/dataset/deepfaketimit")
    
    print("\nTo download:")
    print("1. Visit the repository/website")
    print("2. Follow their download instructions")
    print("3. Use prepare_dataset.py to organize")

if __name__ == '__main__':
    main()
'''
    
    with open('download_helper.py', 'w') as f:
        f.write(helper_content)
    
    print("✅ Created download_helper.py")


def organize_downloaded_data(source_dir, target_dir='data/images'):
    """Organize downloaded data into training format"""
    print("\n" + "="*70)
    print("Organizing Downloaded Data")
    print("="*70)
    
    from prepare_dataset import organize_files
    
    if os.path.exists(source_dir):
        organize_files(source_dir, target_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        print(f"\n✅ Data organized to {target_dir}")
        return True
    else:
        print(f"❌ Source directory not found: {source_dir}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Download and organize deepfake detection datasets')
    parser.add_argument('--source', type=str, choices=['faceforensics', 'celebdf', 'dfdc', 'samples', 'kaggle', 'all'],
                        default='samples',
                        help='Dataset source to download')
    parser.add_argument('--kaggle-dataset', type=str, default=None,
                        help='Kaggle dataset name (e.g., username/dataset-name)')
    parser.add_argument('--output', type=str, default='data/downloads',
                        help='Output directory for downloads')
    parser.add_argument('--organize', type=str, default=None,
                        help='Organize downloaded data (provide source directory)')
    parser.add_argument('--target', type=str, default='data/images',
                        help='Target directory for organized data')
    
    args = parser.parse_args()
    
    print("="*70)
    print("Deepfake Detection Dataset Downloader")
    print("="*70)
    
    if args.organize:
        # Just organize existing data
        organize_downloaded_data(args.organize, args.target)
        return
    
    # Download datasets
    if args.source == 'faceforensics' or args.source == 'all':
        download_faceforensics_samples(os.path.join(args.output, 'faceforensics'))
    
    if args.source == 'celebdf' or args.source == 'all':
        download_celebrity_deepfake(os.path.join(args.output, 'celebdf'))
    
    if args.source == 'dfdc' or args.source == 'all':
        download_deepfakedetection_challenge(os.path.join(args.output, 'dfdc'))
    
    if args.source == 'samples' or args.source == 'all':
        download_sample_deepfake_videos(os.path.join(args.output, 'samples'))
    
    if args.source == 'kaggle' and args.kaggle_dataset:
        download_from_kaggle(args.kaggle_dataset, os.path.join(args.output, 'kaggle'))
    
    # Create helper scripts
    create_download_helper()
    
    print("\n" + "="*70)
    print("Download Summary")
    print("="*70)
    print("\nMost datasets require manual download or API access.")
    print("\nNext steps:")
    print("1. Download datasets manually from provided links")
    print("2. Place them in data/downloads/")
    print("3. Run: python download_datasets.py --organize <source_dir> --target data/images")
    print("4. Or use: python prepare_dataset.py organize --source <your_data>")
    print("\nAfter organizing, train models:")
    print("python train_all_models.py --train-all --dataset data/images")


if __name__ == '__main__':
    main()

