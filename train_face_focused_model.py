"""
Face-Focused Video Deepfake Detection Training
Specifically analyzes facial structure to detect AI-generated videos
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
# Using OpenCV's built-in face detection (no extra dependencies needed)

class FaceFocusedVideoDataset(Dataset):
    """Dataset that extracts and focuses on facial regions from videos/images"""
    def __init__(self, video_paths: List[str], labels: List[int], transform=None, 
                 frames_per_video: int = 16, face_crop_size: int = 224):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.face_crop_size = face_crop_size
        
        # Store cascade path instead of CascadeClassifier object (fixes pickling issue)
        self.cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if not os.path.exists(self.cascade_path):
            alt_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
            if os.path.exists(alt_path):
                self.cascade_path = alt_path
            else:
                self.cascade_path = None
    
    def _get_face_cascade(self):
        """Get face cascade classifier (created fresh each time to avoid pickling issues)"""
        if self.cascade_path and os.path.exists(self.cascade_path):
            return cv2.CascadeClassifier(self.cascade_path)
        return None
        
    def __len__(self):
        return len(self.video_paths)
    
    def detect_and_extract_face(self, frame):
        """Detect and extract face region from frame"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Get face cascade (created fresh to avoid pickling issues)
            face_cascade = self._get_face_cascade()
            
            if face_cascade is not None:
                # Use OpenCV Haar cascade for face detection
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
                
                if len(faces) > 0:
                    # Use the largest face detected
                    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
                    x, y, w, h = faces[0]
                else:
                    # If no face detected, try a different scale
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(30, 30))
                    if len(faces) > 0:
                        faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
                        x, y, w, h = faces[0]
                    else:
                        # Fallback: use center crop (assumes face is centered)
                        h, w_full = frame.shape[:2]
                        center_x, center_y = w_full // 2, h // 2
                        crop_size = min(h, w_full)
                        x = max(0, center_x - crop_size // 2)
                        y = max(0, center_y - crop_size // 2)
                        w = min(w_full - x, crop_size)
                        h = min(h - y, crop_size)
            else:
                # No cascade available, use center crop
                h, w_full = frame.shape[:2]
                center_x, center_y = w_full // 2, h // 2
                crop_size = min(h, w_full)
                x = max(0, center_x - crop_size // 2)
                y = max(0, center_y - crop_size // 2)
                w = min(w_full - x, crop_size)
                h = min(h - y, crop_size)
        except Exception as e:
            # Fallback: use center crop
            h, w_full = frame.shape[:2]
            center_x, center_y = w_full // 2, h // 2
            crop_size = min(h, w_full)
            x = max(0, center_x - crop_size // 2)
            y = max(0, center_y - crop_size // 2)
            w = min(w_full - x, crop_size)
            h = min(h - y, crop_size)
        
        # Expand face region slightly for context
        margin = 0.3
        x = max(0, int(x - w * margin))
        y = max(0, int(y - h * margin))
        w = min(frame.shape[1] - x, int(w * (1 + 2 * margin)))
        h = min(frame.shape[0] - y, int(h * (1 + 2 * margin)))
        
        # Extract and resize face region
        face_roi = frame[y:y+h, x:x+w]
        if face_roi.size == 0:
            # Use full frame if face extraction failed
            face_roi = frame
        
        face_resized = cv2.resize(face_roi, (self.face_crop_size, self.face_crop_size))
        return cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    
    def extract_faces_from_video(self, video_path: str) -> List[np.ndarray]:
        """Extract face regions from video frames"""
        faces_list = []
        
        if video_path.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return []
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 0:
                frame_interval = max(1, total_frames // self.frames_per_video)
                frame_positions = [i * frame_interval for i in range(min(self.frames_per_video, total_frames // frame_interval))]
            else:
                frame_positions = list(range(self.frames_per_video))
            
            for frame_pos in frame_positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
                ret, frame = cap.read()
                if not ret:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                
                # Extract face region
                face_frame = self.detect_and_extract_face(frame)
                faces_list.append(face_frame)
                
                if len(faces_list) >= self.frames_per_video:
                    break
            
            cap.release()
        
        else:
            # For images, treat as single frame video
            try:
                img = cv2.imread(video_path)
                if img is not None:
                    face_frame = self.detect_and_extract_face(img)
                    for _ in range(self.frames_per_video):
                        faces_list.append(face_frame)
            except:
                pass
        
        # Pad with blank images if needed
        while len(faces_list) < self.frames_per_video:
            if faces_list:
                faces_list.append(faces_list[-1])
            else:
                faces_list.append(np.zeros((self.face_crop_size, self.face_crop_size, 3), dtype=np.uint8))
        
        return faces_list
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        faces = self.extract_faces_from_video(video_path)
        
        # Resize all faces
        faces = [cv2.resize(face, (224, 224)) if face.shape[:2] != (224, 224) else face for face in faces]
        
        # Apply transforms
        transformed_faces = []
        for face in faces:
            pil_face = Image.fromarray(face)
            
            if self.transform:
                pil_face = self.transform(pil_face)
            else:
                pil_face = transforms.ToTensor()(pil_face)
            
            transformed_faces.append(pil_face)
        
        # Stack faces: [T, C, H, W]
        faces_tensor = torch.stack(transformed_faces)  # [T, C, H, W]
        
        return faces_tensor, label


class FaceFocusedCNN(nn.Module):
    """CNN specifically designed for face structure analysis"""
    def __init__(self, backbone='resnet50', num_classes=2, dropout=0.3):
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
        
        # Temporal aggregation for video
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
        # Enhanced classifier for facial structure analysis
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout * 0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        # x shape: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        
        # Process each face through backbone
        x = x.view(B * T, C, H, W)
        features = self.backbone(x)
        features = features.view(B * T, -1)
        
        # Reshape for temporal dimension
        features = features.view(B, T, -1).transpose(1, 2)  # [B, in_features, T]
        
        # Temporal pooling
        pooled = self.temporal_pool(features).squeeze(-1)  # [B, in_features]
        
        # Classify based on face structure
        logits = self.classifier(pooled)
        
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
    
    train_real = collect_files(train_dir, 'Real')
    train_fake = collect_files(train_dir, 'Fake')
    val_real = collect_files(val_dir, 'Real')
    val_fake = collect_files(val_dir, 'Fake')
    test_real = collect_files(test_dir, 'Real')
    test_fake = collect_files(test_dir, 'Fake')
    
    train_paths = train_real + train_fake
    train_labels = [0] * len(train_real) + [1] * len(train_fake)
    
    val_paths = val_real + val_fake
    val_labels = [0] * len(val_real) + [1] * len(val_fake)
    
    test_paths = test_real + test_fake
    test_labels = [0] * len(test_real) + [1] * len(test_fake)
    
    return (train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels)


def build_dataloaders(dataset_root: str, batch_size: int, num_workers: int, frames_per_video: int = 16, max_samples: int = None):
    """Build dataloaders focusing on face detection"""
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
    
    train_ds = FaceFocusedVideoDataset(train_paths, train_labels, transform=train_tf, frames_per_video=frames_per_video)
    val_ds = FaceFocusedVideoDataset(val_paths, val_labels, transform=eval_tf, frames_per_video=frames_per_video)
    test_ds = FaceFocusedVideoDataset(test_paths, test_labels, transform=eval_tf, frames_per_video=frames_per_video)
    
    idx_to_class = {0: 'real', 1: 'fake'}
    
    # Use weighted sampler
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
            logits1 = model(inputs)
            logits2 = model(torch.flip(inputs, dims=[4]))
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
    backbone: str = 'resnet50',
    frames_per_video: int = 16,
    max_samples: int = None,
):
    """Train face-focused video deepfake detection model"""
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 70)
    print("Face-Focused Video Deepfake Detection Model Training")
    print("=" * 70)
    print(f"Backbone: {backbone}")
    print(f"Frames per video: {frames_per_video}")
    print("Focus: Facial structure analysis for AI detection")
    print("=" * 70)
    
    print("\nLoading data with face detection...")
    train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(
        dataset_root, batch_size, num_workers, frames_per_video=frames_per_video, max_samples=max_samples
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = FaceFocusedCNN(backbone=backbone, num_classes=len(idx_to_class)).to(device)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    
    best_val_acc = 0.0
    best_state = None
    patience_left = early_stop_patience
    
    print(f"\nStarting training for {epochs} epochs...")
    print("-" * 70)
    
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
    
    # Final evaluation
    test_acc, test_loss = evaluate(model, test_loader, device, tta=True)
    print("\n" + "=" * 70)
    print("Final Test Results:")
    print("=" * 70)
    print(f"  Test loss: {test_loss:.4f}")
    print(f"  Test accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print("=" * 70)
    
    # Save model
    model_filename = f'video_face_focused_{backbone}.pt'
    model_path = os.path.join(output_dir, model_filename)
    labels_path = os.path.join(output_dir, 'video_face_labels.json')
    
    torch.save(model.state_dict(), model_path)
    with open(labels_path, 'w') as f:
        json.dump(idx_to_class, f)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Labels saved to: {labels_path}")
    
    if test_acc >= 0.85:
        print(f"\n✅ Model achieved excellent accuracy (≥85%)!")
    elif test_acc >= 0.80:
        print(f"\n✅ Model achieved good accuracy ({test_acc*100:.2f}%)")
        print("   Consider training longer for even better results.")
    else:
        print(f"\n⚠️  Model accuracy: {test_acc*100:.2f}%")
        print("   Consider:")
        print("   - Training for more epochs (--epochs 60)")
        print("   - Using ResNet50 backbone")
        print("   - Increasing frames per video (--frames 24)")


def main():
    parser = argparse.ArgumentParser(description='Train face-focused video deepfake classifier')
    parser.add_argument('--dataset', type=str, default=os.path.join('data', 'images'), 
                        help='Root containing Train/Validation/Test directories')
    parser.add_argument('--out', type=str, default='models', help='Output directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=12, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--workers', type=int, default=0, help='Number of data loading workers (0 recommended to avoid pickling issues)')
    parser.add_argument('--patience', type=int, default=7, help='Early stopping patience')
    parser.add_argument('--backbone', type=str, default='resnet50', 
                        choices=['resnet18', 'resnet50'],
                        help='Backbone CNN architecture')
    parser.add_argument('--frames', type=int, default=16, 
                        help='Number of frames per video')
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
        backbone=args.backbone,
        frames_per_video=args.frames,
        max_samples=args.max_samples,
    )


if __name__ == '__main__':
    main()
