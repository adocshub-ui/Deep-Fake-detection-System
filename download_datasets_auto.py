"""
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
    
    print("
⚠️  You need to configure Kaggle:")
    print("1. Go to: https://www.kaggle.com/settings/account")
    print("2. Create API token")
    print("3. Download kaggle.json")
    print("4. Place in: C:/Users/<username>/.kaggle/kaggle.json")
    
    input("
Press Enter after configuring Kaggle...")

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
