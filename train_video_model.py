import argparse
import json
import os
from typing import Dict, Tuple, List
import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from collections import Counter
from PIL import Image
from sklearn.model_selection import train_test_split


class VideoFrameDataset(Dataset):
    """Dataset that extracts frames from videos or uses images as frames"""
    def __init__(self, video_paths: List[str], labels: List[int], transform=None, frames_per_video: int = 10):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.frames_per_video = frames_per_video
        
    def __len__(self):
        return len(self.video_paths)
    
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract frames from video or load image"""
        frames = []
        
        # Check if it's a video file
        if video_path.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return []
            
            frame_count = 0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total_frames // self.frames_per_video)
            
            while len(frames) < self.frames_per_video:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % step == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                
                frame_count += 1
                
                # Safety break
                if frame_count >= total_frames:
                    break
            
            cap.release()
            
            # If we didn't get enough frames, repeat the last frame
            while len(frames) < self.frames_per_video:
                if frames:
                    frames.append(frames[-1])
                else:
                    # Create a blank frame if video couldn't be read
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
        else:
            # Treat as image - repeat it multiple times
            try:
                img = cv2.imread(video_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    for _ in range(self.frames_per_video):
                        frames.append(img_rgb)
                else:
                    frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
            except:
                frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
        
        return frames
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        frames = self.extract_frames(video_path)
        
        # Apply transforms to each frame
        transformed_frames = []
        for frame in frames:
            # Resize if needed
            if frame.shape[:2] != (224, 224):
                frame = cv2.resize(frame, (224, 224))
            
            # Convert to PIL Image
            pil_frame = Image.fromarray(frame)
            
            if self.transform:
                pil_frame = self.transform(pil_frame)
            
            transformed_frames.append(pil_frame)
        
        # Stack frames: [T, C, H, W] -> [C, T, H, W] for 3D CNN or use first frame
        # For simplicity, we'll use average pooling of frames and use ResNet
        if len(transformed_frames) > 0:
            # Use the first frame (or average multiple frames)
            frame_tensor = transformed_frames[0]
        else:
            frame_tensor = transforms.ToTensor()(Image.new('RGB', (224, 224)))
        
        return frame_tensor, label


class VideoFrameDatasetMultiFrame(Dataset):
    """Dataset that uses multiple frames per video for temporal analysis"""
    def __init__(self, video_paths: List[str], labels: List[int], transform=None, frames_per_video: int = 10):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.frames_per_video = frames_per_video
        
    def __len__(self):
        return len(self.video_paths)
    
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract frames from video or load image"""
        frames = []
        
        if video_path.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return []
            
            frame_count = 0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            step = max(1, total_frames // self.frames_per_video)
            
            while len(frames) < self.frames_per_video:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % step == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame_rgb)
                
                frame_count += 1
                if frame_count >= total_frames:
                    break
            
            cap.release()
            
            while len(frames) < self.frames_per_video:
                if frames:
                    frames.append(frames[-1])
                else:
                    frames.append(np.zeros((224, 224, 3), dtype=np.uint8))
        else:
            try:
                img = cv2.imread(video_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    for _ in range(self.frames_per_video):
                        frames.append(img_rgb)
                else:
                    frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
            except:
                frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
        
        return frames
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        frames = self.extract_frames(video_path)
        
        transformed_frames = []
        for frame in frames:
            if frame.shape[:2] != (224, 224):
                frame = cv2.resize(frame, (224, 224))
            
            pil_frame = Image.fromarray(frame)
            
            if self.transform:
                pil_frame = self.transform(pil_frame)
            else:
                pil_frame = transforms.ToTensor()(pil_frame)
            
            transformed_frames.append(pil_frame)
        
        # Stack into tensor: [T, C, H, W]
        frames_tensor = torch.stack(transformed_frames)  # [T, C, H, W]
        
        return frames_tensor, label


def load_data_from_images(dataset_root: str, max_samples_per_class: int = None):
    """Load image data to use as video frames"""
    train_dir = os.path.join(dataset_root, 'Train')
    val_dir = os.path.join(dataset_root, 'Validation')
    test_dir = os.path.join(dataset_root, 'Test')
    
    def collect_files(directory, label_name):
        label_dir = os.path.join(directory, label_name)
        if not os.path.exists(label_dir):
            return []
        
        files = []
        for f in os.listdir(label_dir):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.mp4', '.avi', '.mov', '.mkv')):
                files.append(os.path.join(label_dir, f))
        
        if max_samples_per_class:
            files = files[:max_samples_per_class]
        
        return files
    
    # Load training data
    train_real = collect_files(train_dir, 'Real')
    train_fake = collect_files(train_dir, 'Fake')
    
    # Load validation data
    val_real = collect_files(val_dir, 'Real')
    val_fake = collect_files(val_dir, 'Fake')
    
    # Load test data
    test_real = collect_files(test_dir, 'Real')
    test_fake = collect_files(test_dir, 'Fake')
    
    train_paths = train_real + train_fake
    train_labels = [0] * len(train_real) + [1] * len(train_fake)
    
    val_paths = val_real + val_fake
    val_labels = [0] * len(val_real) + [1] * len(val_fake)
    
    test_paths = test_real + test_fake
    test_labels = [0] * len(test_real) + [1] * len(test_fake)
    
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def build_dataloaders(dataset_root: str, batch_size: int, num_workers: int, use_multi_frame: bool = False, max_samples: int = None):
    """Build dataloaders from image dataset"""
    (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels) = load_data_from_images(dataset_root, max_samples)
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        normalize,
    ])
    
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    if use_multi_frame:
        train_ds = VideoFrameDatasetMultiFrame(train_paths, train_labels, transform=train_tf)
        val_ds = VideoFrameDatasetMultiFrame(val_paths, val_labels, transform=eval_tf)
        test_ds = VideoFrameDatasetMultiFrame(test_paths, test_labels, transform=eval_tf)
    else:
        train_ds = VideoFrameDataset(train_paths, train_labels, transform=train_tf)
        val_ds = VideoFrameDataset(val_paths, val_labels, transform=eval_tf)
        test_ds = VideoFrameDataset(test_paths, test_labels, transform=eval_tf)
    
    idx_to_class = {0: 'real', 1: 'fake'}
    
    # Use weighted sampler for imbalanced data
    labels = train_labels
    counts = Counter(labels)
    total = sum(counts.values())
    class_weights = {cls: total / (len(counts) * cnt) for cls, cnt in counts.items()}
    sample_weights = [class_weights[y] for y in labels]
    sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader, test_loader, idx_to_class


def build_model(num_classes: int, arch: str = 'resnet18') -> nn.Module:
    """Build ResNet model for video frame classification"""
    arch = arch.lower()
    if arch == 'resnet50':
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes),
        )
        return model
    elif arch == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model
    else:
        raise ValueError(f"Unsupported arch: {arch}")


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, tta: bool = False) -> Tuple[float, float]:
    """Evaluate model on dataset"""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        if not tta:
            logits = model(inputs)
        else:
            logits1 = model(inputs)
            logits2 = model(torch.flip(inputs, dims=[3]))
            logits = (logits1 + logits2) / 2
        
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        loss_sum += loss.item() * labels.size(0)
    
    acc = correct / max(1, total)
    avg_loss = loss_sum / max(1, total)
    return acc, avg_loss


def train(
    dataset_root: str,
    output_dir: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    num_workers: int,
    early_stop_patience: int,
    arch: str = 'resnet18',
    max_samples: int = None,
):
    """Train video deepfake detection model"""
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading data...")
    train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(
        dataset_root, batch_size, num_workers, use_multi_frame=False, max_samples=max_samples
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = build_model(num_classes=len(idx_to_class), arch=arch).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    
    best_val_acc = 0.0
    best_state = None
    patience_left = early_stop_patience
    
    print(f"\nStarting training for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=torch.cuda.is_available()):
                logits = model(inputs)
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
        
        val_acc, val_loss = evaluate(model, val_loader, device, tta=True)
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch:03d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            patience_left = early_stop_patience
            print(f"  -> New best validation accuracy: {best_val_acc:.4f}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('Early stopping triggered.')
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Final evaluation on test set
    test_acc, test_loss = evaluate(model, test_loader, device, tta=True)
    print(f"\nFinal Test Results:")
    print(f"  Test loss: {test_loss:.4f}")
    print(f"  Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # Save model
    model_path = os.path.join(output_dir, 'video_resnet18.pt')
    labels_path = os.path.join(output_dir, 'video_labels.json')
    
    torch.save(model.state_dict(), model_path)
    with open(labels_path, 'w') as f:
        json.dump(idx_to_class, f)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Labels saved to: {labels_path}")
    
    if test_acc >= 0.80:
        print(f"\n✅ Model achieved target accuracy (≥80%)!")
    else:
        print(f"\n⚠️  Model accuracy below target (80%). Consider training longer or adjusting hyperparameters.")


def main():
    parser = argparse.ArgumentParser(description='Train video deepfake classifier')
    parser.add_argument('--dataset', type=str, default=os.path.join('data', 'images'), 
                        help='Root containing Train/Validation/Test directories')
    parser.add_argument('--out', type=str, default='models', help='Output directory for model artifacts')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'resnet50'], 
                        help='Model architecture')
    parser.add_argument('--max-samples', type=int, default=None, 
                        help='Maximum samples per class (for faster training/testing)')
    args = parser.parse_args()
    
    train(
        dataset_root=args.dataset,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        weight_decay=args.wd,
        num_workers=args.workers,
        early_stop_patience=args.patience,
        arch=args.arch,
        max_samples=args.max_samples,
    )


if __name__ == '__main__':
    main()

