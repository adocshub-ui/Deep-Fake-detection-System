#!/usr/bin/env python3
"""
Train image model on files from uploads/real and uploads/fake folders
"""
import os
import shutil
from pathlib import Path
import json
from PIL import Image
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def organize_uploads_for_training():
    """Copy files ONLY from uploads/real and uploads/fake to training structure - FAST TRAINING"""
    print("📁 Organizing uploaded files for FAST training (uploads only)...")
    
    # Create temporary training structure
    temp_train_dir = Path('data/temp_training')
    temp_train_dir.mkdir(parents=True, exist_ok=True)
    
    (temp_train_dir / 'Train/Real').mkdir(parents=True, exist_ok=True)
    (temp_train_dir / 'Train/Fake').mkdir(parents=True, exist_ok=True)
    (temp_train_dir / 'Validation/Real').mkdir(parents=True, exist_ok=True)
    (temp_train_dir / 'Validation/Fake').mkdir(parents=True, exist_ok=True)
    (temp_train_dir / 'Test/Real').mkdir(parents=True, exist_ok=True)
    (temp_train_dir / 'Test/Fake').mkdir(parents=True, exist_ok=True)
    
    # Get files from uploads ONLY
    real_source = Path('uploads/real/images')
    fake_source = Path('uploads/fake/images')
    
    real_files = list(real_source.glob('*.*')) if real_source.exists() else []
    fake_files = list(fake_source.glob('*.*')) if fake_source.exists() else []
    
    # Filter only image files that can be processed (skip .avif as it requires special codec)
    # We'll process: .jpg, .jpeg, .png, .jfif, .webp
    image_extensions = {'.jpg', '.jpeg', '.png', '.jfif', '.webp'}
    real_images = [f for f in real_files if f.suffix.lower() in image_extensions]
    fake_images = [f for f in fake_files if f.suffix.lower() in image_extensions]
    
    # Count skipped .avif files
    avif_real = len([f for f in real_files if f.suffix.lower() == '.avif'])
    avif_fake = len([f for f in fake_files if f.suffix.lower() == '.avif'])
    if avif_real > 0 or avif_fake > 0:
        print(f"⚠️  Skipping {avif_real} real and {avif_fake} fake .avif files (not supported)")
    
    print(f"📸 Found {len(real_images)} real images and {len(fake_images)} fake images from uploads")
    
    if len(real_images) == 0 and len(fake_images) == 0:
        print("❌ No valid images found in uploads folders!")
        return None
    
    if len(real_images) < 5 or len(fake_images) < 5:
        print(f"⚠️  Warning: Low training data (Real: {len(real_images)}, Fake: {len(fake_images)})")
        print("   Training will proceed with what's available.")
    
    # Split into train/val/test (70/15/15)
    def split_files(files):
        n = len(files)
        train_end = int(n * 0.7)
        val_end = int(n * 0.85)
        return files[:train_end], files[train_end:val_end], files[val_end:]
    
    real_train, real_val, real_test = split_files(real_images)
    fake_train, fake_val, fake_test = split_files(fake_images)
    
    # Copy and convert files
    def copy_to_dest(files, dest_folder, file_type):
        for i, src_file in enumerate(files):
            try:
                # Convert to .jpg if needed (for compatibility with ImageFolder)
                base_name = src_file.stem
                dest_path = temp_train_dir / dest_folder / f"{file_type}_{i}_{base_name}.jpg"
                
                # Try to read and convert image - skip if corrupted
                try:
                    # Try PIL first
                    img = Image.open(src_file)
                    # Verify it's actually an image
                    img.verify()
                    img = Image.open(src_file)  # Reopen after verify
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    # Resize if too large (faster processing)
                    if img.size[0] > 1000 or img.size[1] > 1000:
                        img.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
                    img.save(dest_path, 'JPEG', quality=90)
                except Exception:
                    # Try cv2 as fallback
                    try:
                        img_bgr = cv2.imread(str(src_file), cv2.IMREAD_COLOR)
                        if img_bgr is not None and img_bgr.size > 0:
                            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                            # Resize if too large
                            h, w = img_rgb.shape[:2]
                            if w > 1000 or h > 1000:
                                scale = min(1000/w, 1000/h)
                                new_w, new_h = int(w*scale), int(h*scale)
                                img_rgb = cv2.resize(img_rgb, (new_w, new_h))
                            img_pil = Image.fromarray(img_rgb)
                            img_pil.save(dest_path, 'JPEG', quality=90)
                        else:
                            # Skip corrupted file silently
                            return
                    except Exception:
                        # Skip corrupted file silently
                        return
            except Exception:
                # Skip corrupted file silently
                pass
    
    print("📋 Copying files to training structure...")
    copy_to_dest(real_train, 'Train/Real', 'real')
    copy_to_dest(real_val, 'Validation/Real', 'real')
    copy_to_dest(real_test, 'Test/Real', 'real')
    
    copy_to_dest(fake_train, 'Train/Fake', 'fake')
    copy_to_dest(fake_val, 'Validation/Fake', 'fake')
    copy_to_dest(fake_test, 'Test/Fake', 'fake')
    
    print(f"✅ Organized {len(real_images)} real and {len(fake_images)} fake images")
    print(f"   Train: {len(real_train)} real, {len(fake_train)} fake")
    print(f"   Validation: {len(real_val)} real, {len(fake_val)} fake")
    print(f"   Test: {len(real_test)} real, {len(fake_test)} fake")
    
    return str(temp_train_dir)

def main():
    print("🚀 Training model on uploaded files...")
    print("=" * 60)
    
    # Organize files
    dataset_path = organize_uploads_for_training()
    if not dataset_path:
        print("❌ Failed to organize files. Exiting.")
        return
    
    # Check if we have minimum files
    train_real = len(list(Path(dataset_path).glob('Train/Real/*.*')))
    train_fake = len(list(Path(dataset_path).glob('Train/Fake/*.*')))
    
    if train_real < 5 or train_fake < 5:
        print(f"⚠️  Warning: Low number of training files (Real: {train_real}, Fake: {train_fake})")
        print("   Training may not be very accurate with so few samples.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Training cancelled.")
            return
    
    print("\n🎯 Starting training...")
    print("=" * 60)
    
    try:
        # Import training function
        from train_image_model import train
        
        # Train the model - FAST MODE (ResNet18 is faster than ResNet50)
        print("⚡ Starting ULTRA-FAST training mode...")
        print("   - Using ResNet18 (fastest)")
        print("   - 5 epochs max with early stopping")
        print("   - Training ONLY on your uploaded files")
        print("   - Estimated time: 2-3 minutes")
        
        # We need to modify the train function to use ResNet18, so let's do it inline
        from train_image_model import build_dataloaders, build_model, evaluate
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.cuda.amp import GradScaler, autocast
        from torch.utils.data import DataLoader
        
        # Build dataloaders
        train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(
            dataset_path, batch_size=16, num_workers=0, use_weighted_sampler=True
        )
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {device}")
        
        # Build ResNet18 model (faster than ResNet50)
        model = build_model(num_classes=len(idx_to_class), arch='resnet18').to(device)
        
        # Faster training settings
        optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1, verbose=False)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        scaler = GradScaler(enabled=torch.cuda.is_available())
        
        best_val_acc = 0.0
        best_state = None
        patience_left = 2  # Early stop faster
        
        print("\n🚀 FAST Training started (5 epochs max)...")
        for epoch in range(1, 6):  # 5 epochs max - FAST!
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0
            
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=torch.cuda.is_available()):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                
                preds = logits.argmax(dim=1)
                running_correct += (preds == labels).sum().item()
                running_total += labels.size(0)
                running_loss += loss.item() * labels.size(0)
            
            train_acc = running_correct / max(1, running_total)
            train_loss = running_loss / max(1, running_total)
            
            val_acc, val_loss = evaluate(model, val_loader, device)
            scheduler.step(val_acc)
            
            print(f"Epoch {epoch}/5 - Train: Acc={train_acc:.3f}, Loss={train_loss:.4f} | Val: Acc={val_acc:.3f}, Loss={val_loss:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = model.state_dict().copy()
                patience_left = 2
                print(f"   ✓ Best model saved!")
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print(f"⏹️  Early stopping at epoch {epoch} (no improvement)")
                    break
        
        if best_state:
            model.load_state_dict(best_state)
            print(f"✅ Loaded best model (Val Acc: {best_val_acc:.3f})")
        
        # Evaluate on test set
        test_acc, test_loss = evaluate(model, test_loader, device)
        print(f"\n📊 Final Test Accuracy: {test_acc:.3f}, Loss: {test_loss:.4f}")
        
        # Save model
        os.makedirs('models', exist_ok=True)
        model_path = os.path.join('models', 'image_resnet18.pt')
        torch.save(model.state_dict(), model_path)
        
        # Save labels
        labels_path = os.path.join('models', 'image_labels.json')
        with open(labels_path, 'w') as f:
            json.dump({str(v): k for k, v in idx_to_class.items()}, f, indent=2)
        
        print("\n✅ FAST TRAINING completed successfully!")
        print(f"📁 Model saved to: models/image_resnet18.pt")
        print(f"📁 Labels saved to: models/image_labels.json")
        print(f"🎯 Model trained on YOUR uploaded files only!")
        
        # Cleanup temp directory
        print("\n🧹 Cleaning up temporary files...")
        shutil.rmtree(dataset_path, ignore_errors=True)
        print("✅ Cleanup complete!")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()

