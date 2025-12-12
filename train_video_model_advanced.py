"""
Advanced Video Deepfake Detection Training Script
Uses multiple approaches for better accuracy:
1. Frame-level CNN with temporal aggregation
2. Optical flow features
3. Temporal consistency analysis
"""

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


class TemporalVideoDataset(Dataset):
    """Dataset that extracts multiple frames with temporal information"""
    def __init__(self, video_paths: List[str], labels: List[int], transform=None, 
                 frames_per_video: int = 16, use_optical_flow: bool = False):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.use_optical_flow = use_optical_flow
        
    def __len__(self):
        return len(self.video_paths)
    
    def compute_optical_flow(self, frame1, frame2):
        """Compute dense optical flow between two frames"""
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Convert flow to RGB visualization
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 1] = 255
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return flow_rgb
    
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
            
            # Extract evenly spaced frames
            if total_frames > 0:
                step = max(1, total_frames // self.frames_per_video)
                frame_indices = [i * step for i in range(self.frames_per_video)]
            else:
                frame_indices = list(range(self.frames_per_video))
            
            saved_frames = []
            current_idx = 0
            
            while len(saved_frames) < self.frames_per_video:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if current_idx in frame_indices or len(saved_frames) == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    saved_frames.append(frame_rgb)
                    if len(saved_frames) >= self.frames_per_video:
                        break
                
                current_idx += 1
                
                # Safety break
                if current_idx >= 1000:  # Limit to prevent infinite loops
                    break
            
            cap.release()
            
            # If we didn't get enough frames, repeat the last frame
            if saved_frames:
                while len(saved_frames) < self.frames_per_video:
                    saved_frames.append(saved_frames[-1])
                frames = saved_frames
            else:
                frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
        
        else:
            # Treat as image - repeat it multiple times
            try:
                img = cv2.imread(video_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    frames = [img_rgb] * self.frames_per_video
                else:
                    frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
            except:
                frames = [np.zeros((224, 224, 3), dtype=np.uint8)] * self.frames_per_video
        
        return frames
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        frames = self.extract_frames(video_path)
        
        # Resize all frames to 224x224
        frames = [cv2.resize(frame, (224, 224)) if frame.shape[:2] != (224, 224) else frame for frame in frames]
        
        # Compute optical flow if requested
        if self.use_optical_flow and len(frames) > 1:
            flow_frames = []
            for i in range(len(frames) - 1):
                flow = self.compute_optical_flow(frames[i], frames[i+1])
                flow_frames.append(flow)
            # Pad with last flow frame
            if flow_frames:
                flow_frames.append(flow_frames[-1])
            frames = flow_frames if flow_frames else frames
        
        # Apply transforms to each frame
        transformed_frames = []
        for frame in frames:
            pil_frame = Image.fromarray(frame)
            
            if self.transform:
                pil_frame = self.transform(pil_frame)
            else:
                pil_frame = transforms.ToTensor()(pil_frame)
            
            transformed_frames.append(pil_frame)
        
        # Stack frames: [T, C, H, W]
        frames_tensor = torch.stack(transformed_frames)  # [T, C, H, W]
        
        return frames_tensor, label


class TemporalCNN(nn.Module):
    """CNN with temporal aggregation for video classification"""
    def __init__(self, backbone='resnet18', num_classes=2, dropout=0.3):
        super().__init__()
        
        # Load pre-trained backbone
        if backbone == 'resnet18':
            backbone_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            in_features = backbone_model.fc.in_features
        elif backbone == 'resnet50':
            backbone_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            in_features = backbone_model.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(backbone_model.children())[:-1])
        
        # Temporal aggregation
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # x shape: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        
        # Process each frame through backbone
        x = x.view(B * T, C, H, W)
        features = self.backbone(x)  # [B*T, in_features, 1, 1]
        features = features.view(B * T, -1)  # [B*T, in_features]
        
        # Reshape for temporal dimension
        features = features.view(B, T, -1)  # [B, T, in_features]
        features = features.transpose(1, 2)  # [B, in_features, T]
        
        # Temporal pooling
        pooled = self.temporal_pool(features)  # [B, in_features, 1]
        pooled = pooled.squeeze(-1)  # [B, in_features]
        
        # Classify
        logits = self.classifier(pooled)
        
        return logits


class LSTMVideoClassifier(nn.Module):
    """LSTM-based video classifier using CNN features"""
    def __init__(self, backbone='resnet18', num_classes=2, hidden_size=256, num_layers=2, dropout=0.3):
        super().__init__()
        
        # Load pre-trained backbone
        if backbone == 'resnet18':
            backbone_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            in_features = backbone_model.fc.in_features
        elif backbone == 'resnet50':
            backbone_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            in_features = backbone_model.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(backbone_model.children())[:-1])
        self.feature_dim = in_features
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size * 2, 512),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # x shape: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        
        # Process each frame through backbone
        x = x.view(B * T, C, H, W)
        features = self.backbone(x)  # [B*T, in_features, 1, 1]
        features = features.view(B * T, -1)  # [B*T, in_features]
        
        # Reshape for LSTM: [B, T, in_features]
        features = features.view(B, T, -1)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(features)
        
        # Use last hidden state
        # lstm_out: [B, T, hidden_size * 2]
        # Take the last timestep
        final_features = lstm_out[:, -1, :]  # [B, hidden_size * 2]
        
        # Classify
        logits = self.classifier(final_features)
        
        return logits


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


def build_dataloaders(dataset_root: str, batch_size: int, num_workers: int, 
                     use_optical_flow: bool = False, max_samples: int = None,
                     frames_per_video: int = 16):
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
    
    train_ds = TemporalVideoDataset(train_paths, train_labels, transform=train_tf, 
                                    frames_per_video=frames_per_video, use_optical_flow=use_optical_flow)
    val_ds = TemporalVideoDataset(val_paths, val_labels, transform=eval_tf,
                                  frames_per_video=frames_per_video, use_optical_flow=use_optical_flow)
    test_ds = TemporalVideoDataset(test_paths, test_labels, transform=eval_tf,
                                   frames_per_video=frames_per_video, use_optical_flow=use_optical_flow)
    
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
            # TTA: original + horizontal flip
            logits1 = model(inputs)
            # Flip horizontally
            flipped = torch.flip(inputs, dims=[4])  # Flip last dimension (width)
            logits2 = model(flipped)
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
    model_type: str = 'temporal_cnn',
    backbone: str = 'resnet18',
    use_optical_flow: bool = False,
    frames_per_video: int = 16,
    max_samples: int = None,
):
    """Train video deepfake detection model"""
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("Video Deepfake Detection Model Training")
    print("=" * 60)
    print(f"Model Type: {model_type}")
    print(f"Backbone: {backbone}")
    print(f"Frames per video: {frames_per_video}")
    print(f"Optical Flow: {use_optical_flow}")
    print("=" * 60)
    
    print("\nLoading data...")
    train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(
        dataset_root, batch_size, num_workers, use_optical_flow=use_optical_flow,
        max_samples=max_samples, frames_per_video=frames_per_video
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build model
    num_classes = len(idx_to_class)
    if model_type == 'temporal_cnn':
        model = TemporalCNN(backbone=backbone, num_classes=num_classes).to(device)
    elif model_type == 'lstm':
        model = LSTMVideoClassifier(backbone=backbone, num_classes=num_classes).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    
    best_val_acc = 0.0
    best_state = None
    patience_left = early_stop_patience
    
    print(f"\nStarting training for {epochs} epochs...")
    print("-" * 60)
    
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
        
        print(f"Epoch {epoch:03d}/{epochs} | "
              f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Val: loss={val_loss:.4f} acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            patience_left = early_stop_patience
            print(f"  → New best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('Early stopping triggered.')
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    
    # Final evaluation on test set
    test_acc, test_loss = evaluate(model, test_loader, device, tta=True)
    print("\n" + "=" * 60)
    print("Final Test Results:")
    print("=" * 60)
    print(f"  Test loss: {test_loss:.4f}")
    print(f"  Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print("=" * 60)
    
    # Save model
    model_filename = f'video_{model_type}_{backbone}.pt'
    model_path = os.path.join(output_dir, model_filename)
    labels_path = os.path.join(output_dir, 'video_labels.json')
    
    torch.save(model.state_dict(), model_path)
    with open(labels_path, 'w') as f:
        json.dump(idx_to_class, f)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Labels saved to: {labels_path}")
    
    if test_acc >= 0.80:
        print(f"\n✅ Model achieved target accuracy (≥80%)!")
    elif test_acc >= 0.75:
        print(f"\n⚠️  Model accuracy is good ({test_acc*100:.2f}%) but below target. Consider:")
        print("   - Training for more epochs")
        print("   - Using ResNet50 backbone")
        print("   - Increasing frames per video")
        print("   - Using LSTM model type")
    else:
        print(f"\n⚠️  Model accuracy below target. Consider:")
        print("   - Training for more epochs (--epochs 50)")
        print("   - Using ResNet50 backbone (--backbone resnet50)")
        print("   - Increasing frames per video (--frames 24)")
        print("   - Using LSTM model type (--model-type lstm)")


def main():
    parser = argparse.ArgumentParser(description='Train advanced video deepfake classifier')
    parser.add_argument('--dataset', type=str, default=os.path.join('data', 'images'), 
                        help='Root containing Train/Validation/Test directories')
    parser.add_argument('--out', type=str, default='models', help='Output directory')
    parser.add_argument('--epochs', type=int, default=40, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (lower for temporal models)')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--model-type', type=str, default='temporal_cnn', 
                        choices=['temporal_cnn', 'lstm'],
                        help='Model architecture type')
    parser.add_argument('--backbone', type=str, default='resnet18', 
                        choices=['resnet18', 'resnet50'],
                        help='Backbone CNN architecture')
    parser.add_argument('--frames', type=int, default=16, 
                        help='Number of frames per video')
    parser.add_argument('--optical-flow', action='store_true',
                        help='Use optical flow features (slower but potentially more accurate)')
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
        model_type=args.model_type,
        backbone=args.backbone,
        use_optical_flow=args.optical_flow,
        frames_per_video=args.frames,
        max_samples=args.max_samples,
    )


if __name__ == '__main__':
    main()

