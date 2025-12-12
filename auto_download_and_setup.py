"""
Automatic Dataset Download and Setup
Downloads publicly available datasets and prepares them for training
"""

import os
import subprocess
import sys
import json
from pathlib import Path


def install_dependencies():
    """Install required packages"""
    print("Installing dependencies...")
    packages = ['requests', 'tqdm']
    
    for pkg in packages:
        try:
            __import__(pkg.replace('-', '_'))
            print(f"✅ {pkg} already installed")
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', pkg], 
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Check kaggle separately (doesn't need to authenticate on import)
    try:
        import kaggle
        print("✅ kaggle already installed")
    except ImportError:
        print("Installing kaggle...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'kaggle'], 
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        print("⚠️  kaggle installed but not configured (needs kaggle.json)")


def create_dataset_links():
    """Create a JSON file with dataset download links and instructions"""
    datasets = {
        "faceforensics_plus": {
            "name": "FaceForensics++",
            "url": "https://github.com/ondyari/FaceForensics",
            "description": "Large academic dataset with real and fake videos",
            "size": "~1.4 TB",
            "access": "Academic/Research",
            "download_method": "GitHub repository with download script",
            "instructions": [
                "1. Visit https://github.com/ondyari/FaceForensics",
                "2. Read README for download instructions",
                "3. Run their download script",
                "4. Extract to data/downloads/faceforensics/"
            ]
        },
        "celeb_df": {
            "name": "Celeb-DF",
            "url": "https://github.com/yuezunli/celeb-deepfakeforensics",
            "description": "Celebrity deepfake dataset (high quality)",
            "size": "~5 GB",
            "access": "Public (Google Drive)",
            "download_method": "Google Drive link",
            "instructions": [
                "1. Visit https://github.com/yuezunli/celeb-deepfakeforensics",
                "2. Follow download instructions",
                "3. Download from Google Drive",
                "4. Extract to data/downloads/celebdf/"
            ]
        },
        "dfdc": {
            "name": "Deepfake Detection Challenge",
            "url": "https://www.kaggle.com/c/deepfake-detection-challenge",
            "description": "Facebook/Meta deepfake detection challenge dataset",
            "size": "Preview: ~5GB, Full: ~470GB",
            "access": "Kaggle (requires account)",
            "download_method": "Kaggle API or manual download",
            "instructions": [
                "1. Create Kaggle account",
                "2. Install kaggle: pip install kaggle",
                "3. Configure kaggle.json",
                "4. Run: kaggle competitions download -c deepfake-detection-challenge",
                "5. Or download manually from Kaggle website"
            ]
        },
        "deepfaketimit": {
            "name": "DeepFakeTIMIT",
            "url": "https://www.idiap.ch/dataset/deepfaketimit",
            "description": "Deepfake dataset based on VidTIMIT",
            "size": "~500 MB",
            "access": "Public (academic use)",
            "download_method": "Website registration",
            "instructions": [
                "1. Visit https://www.idiap.ch/dataset/deepfaketimit",
                "2. Register and request access",
                "3. Download dataset",
                "4. Extract to data/downloads/deepfaketimit/"
            ]
        },
        "public_samples": {
            "name": "Public Sample Datasets",
            "description": "Small public samples for testing",
            "sources": [
                "GitHub repositories with sample datasets",
                "Academic paper supplementary materials",
                "Open source deepfake projects"
            ],
            "instructions": [
                "1. Search GitHub for 'deepfake dataset sample'",
                "2. Check academic paper supplementary materials",
                "3. Use public domain test sets"
            ]
        }
    }
    
    os.makedirs('data/downloads', exist_ok=True)
    links_file = 'data/downloads/dataset_links.json'
    
    with open(links_file, 'w', encoding='utf-8') as f:
        json.dump(datasets, f, indent=2)
    
    print(f"✅ Dataset links saved to: {links_file}")
    return datasets


def create_download_scripts():
    """Create automated download scripts"""
    scripts_dir = 'data/downloads/scripts'
    os.makedirs(scripts_dir, exist_ok=True)
    
    # Kaggle download script
    kaggle_script = f'''"""
Kaggle Dataset Download Script
Requires: pip install kaggle
Configure: Place kaggle.json in ~/.kaggle/ or C:/Users/<username>/.kaggle/
"""

import kaggle
import os

def download_dfdc_preview():
    """Download DFDC Preview dataset"""
    output_dir = "data/downloads/dfdc"
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        kaggle.api.dataset_download_files(
            "deepfake-detection-challenge",
            path=output_dir,
            unzip=True
        )
        print(f"✅ Downloaded to {{output_dir}}")
    except Exception as e:
        print(f"❌ Error: {{e}}")
        print("Make sure you have:")
        print("1. Installed kaggle: pip install kaggle")
        print("2. Configured kaggle.json in ~/.kaggle/")
        print("3. Accepted competition rules on Kaggle")

if __name__ == '__main__':
    download_dfdc_preview()
'''
    
    with open(os.path.join(scripts_dir, 'download_kaggle.py'), 'w', encoding='utf-8') as f:
        f.write(kaggle_script)
    
    # Git clone script for GitHub datasets
    git_script = f'''"""
Git Clone Script for Dataset Repositories
"""

import subprocess
import os

def clone_dataset_repos():
    """Clone dataset repositories from GitHub"""
    repos = {{
        "faceforensics": "https://github.com/ondyari/FaceForensics",
        "celebdf": "https://github.com/yuezunli/celeb-deepfakeforensics",
    }}
    
    for name, url in repos.items():
        output_dir = f"data/downloads/{{name}}"
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Cloning {{name}}...")
        try:
            subprocess.run(["git", "clone", url, output_dir], check=True)
            print(f"✅ Cloned to {{output_dir}}")
        except subprocess.CalledProcessError:
            print(f"⚠️  Could not clone {{name}} (git may not be installed)")
        except Exception as e:
            print(f"❌ Error cloning {{name}}: {{e}}")

if __name__ == '__main__':
    clone_dataset_repos()
'''
    
    with open(os.path.join(scripts_dir, 'clone_repos.py'), 'w', encoding='utf-8') as f:
        f.write(git_script)
    
    print(f"✅ Download scripts created in: {scripts_dir}")


def create_quick_setup_guide():
    """Create a quick setup guide"""
    guide = '''# 🚀 Quick Dataset Download and Setup Guide

## Option 1: Use Public Datasets (Recommended)

### Step 1: Choose a Dataset

**Easiest to Start:**
- **DFDC Preview** (Kaggle) - ~5GB, easy download
- **Celeb-DF** - ~5GB, Google Drive
- **Public samples** - Small, for testing

**For High Accuracy:**
- **FaceForensics++** - ~1.4TB, best quality (requires academic access)

### Step 2: Download Dataset

#### For DFDC (Kaggle):
```bash
# Install Kaggle API
pip install kaggle

# Configure (place kaggle.json in ~/.kaggle/)
# Download from: https://www.kaggle.com/settings/account

# Download dataset
python data/downloads/scripts/download_kaggle.py
```

#### For Celeb-DF:
1. Visit: https://github.com/yuezunli/celeb-deepfakeforensics
2. Follow download instructions
3. Download from Google Drive
4. Extract to `data/downloads/celebdf/`

#### For FaceForensics++:
1. Visit: https://github.com/ondyari/FaceForensics
2. Read README
3. Run their download script
4. Extract to `data/downloads/faceforensics/`

### Step 3: Organize Data

Once downloaded, organize into training format:

```bash
# If you have Real/ and Fake/ folders
python prepare_dataset.py organize --source data/downloads/<dataset_name> --target data/images

# This will automatically split into Train/Val/Test
```

### Step 4: Train Models

```bash
# Train all models
python train_all_models.py --train-all --dataset data/images --epochs 40
```

---

## Option 2: Create Your Own Dataset

### Using Deepfake Tools:

1. **DeepFaceLab**: https://github.com/iperov/DeepFaceLab
2. **FaceSwap**: https://github.com/deepfakes/faceswap
3. **Wav2Lip**: https://github.com/Rudrabha/Wav2Lip

### Steps:
1. Record/gather real videos
2. Create deepfakes using tools above
3. Organize:
   - Real videos → `your_data/Real/`
   - Fake videos → `your_data/Fake/`
4. Run: `python prepare_dataset.py organize --source your_data --target data/images`

---

## Option 3: Use Existing Dataset (If You Have Data)

If you already have Real and Fake videos:

```bash
# 1. Create structure
python prepare_dataset.py create

# 2. Organize your files
python prepare_dataset.py organize --source /path/to/your/files --target data/images

# 3. Check stats
python prepare_dataset.py stats

# 4. Train
python train_all_models.py --train-all --dataset data/images
```

---

## Quick Reference

```bash
# Check dataset stats
python prepare_dataset.py stats

# Validate dataset
python prepare_dataset.py validate

# Download helper
python download_datasets.py --source samples

# Organize downloaded data
python download_datasets.py --organize data/downloads/<dataset> --target data/images

# Train models
python train_all_models.py --train-all --dataset data/images
```

---

## 📊 Dataset Recommendations

| Dataset | Size | Difficulty | Quality |
|---------|------|------------|---------|
| DFDC Preview | ~5GB | Easy | Good |
| Celeb-DF | ~5GB | Medium | Very Good |
| FaceForensics++ | ~1.4TB | Hard | Excellent |
| Your Own | Varies | Medium | Depends |

**Start with DFDC Preview or Celeb-DF for quick results!**
'''
    
    with open('DOWNLOAD_SETUP_GUIDE.md', 'w', encoding='utf-8') as f:
        f.write(guide)
    
    print("✅ Quick setup guide created: DOWNLOAD_SETUP_GUIDE.md")


def main():
    print("="*70)
    print("Automatic Dataset Download and Setup")
    print("="*70)
    
    # Install dependencies
    install_dependencies()
    
    # Create dataset structure
    from prepare_dataset import create_dataset_structure
    print("\nCreating dataset structure...")
    create_dataset_structure('data')
    
    # Create dataset links file
    print("\nCreating dataset links...")
    create_download_scripts()
    
    # Create download scripts
    print("\nCreating download scripts...")
    create_download_scripts()
    
    # Create quick guide
    print("\nCreating setup guide...")
    create_quick_setup_guide()
    
    # Create dataset links JSON
    datasets = create_dataset_links()
    
    print("\n" + "="*70)
    print("Setup Complete!")
    print("="*70)
    
    print("\n📋 Available Datasets:")
    for key, info in datasets.items():
        print(f"\n{info['name']}:")
        print(f"  URL: {info.get('url', 'N/A')}")
        print(f"  Size: {info.get('size', 'N/A')}")
        print(f"  Access: {info.get('access', 'N/A')}")
    
    print("\n📁 Files Created:")
    print("  - data/downloads/dataset_links.json (Dataset information)")
    print("  - data/downloads/scripts/ (Download scripts)")
    print("  - DOWNLOAD_SETUP_GUIDE.md (Complete guide)")
    
    print("\n🚀 Next Steps:")
    print("  1. Read DOWNLOAD_SETUP_GUIDE.md")
    print("  2. Choose a dataset to download")
    print("  3. Download and organize")
    print("  4. Train models with: python train_all_models.py --train-all")
    
    print("\n💡 Recommendation:")
    print("  Start with DFDC Preview (Kaggle) or Celeb-DF for easiest setup!")


if __name__ == '__main__':
    main()

