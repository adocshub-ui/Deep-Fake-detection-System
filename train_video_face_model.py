"""
Advanced Video Deepfake Detection with Face Structure Analysis
Focuses on facial features to distinguish AI-generated from real videos
"""

import argparse
import json
import os
from typing import Dict, Tuple, List
import cv2
import numpy as np
import dlib
from imutils import face_utils

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from collections import Counter
from PIL import Image


class FaceDetector:
    """Face detection and landmark extraction for video frames"""
    def __init__(self):
        # Try to use dlib face detector (more accurate)
        try:
            self.face_detector = dlib.get_frontal_face_detector()
            predictor_path = 'shape_predictor_68_face_landmarks.dat'
            if os.path.exists(predictor_path):
                self.landmark_predictor = dlib.shape_predictor(predictor_path)
                self.has_landmarks = True
            else:
                self.landmark_predictor = None
                self.has_landmarks = False
            self.use_dlib = True
        except:
            # Fallback to OpenCV Haar Cascade
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.use_dlib = False
            self.has_landmarks = False
    
    def detect_faces_opencv(self, frame):
        """Detect faces using OpenCV Haar Cascade"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces
    
    def detect_faces_dlib(self, frame):
        """Detect faces using dlib"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector(gray)
        return faces
    
    def extract_face_features(self, frame, face_rect):
        """Extract face region and compute features"""
        if self.use_dlib:
            x, y, w, h = face_rect.left(), face_rect.top(), face_rect.width(), face_rect.height()
        else:
            x, y, w, h = face_rect
        
        # Extract face region
        face_roi = frame[y:y+h, x:x+w]
        if face_roi.size == 0:
            return None
        
        # Resize face to fixed size
        face_resized = cv2.resize(face_roi, (224, 224))
        
        # Extract landmarks if available
        landmarks = None
        if self.use_dlib and self.has_landmarks:
            try:
                shape = self.landmark_predictor(gray, face_rect)
                landmarks = face_utils.shape_to_np(shape)
            except:
                pass
        
        return {
            'face_image': face_resized,
            'bbox': (x, y, w, h),
            'landmarks': landmarks
        }
    
    def get_face_structure_features(self, frame, faces):
        """Analyze face structure for AI detection"""
        if len(faces) == 0:
            return None
        
        features = {
            'face_count': len(faces),
            'face_sizes': [],
            'face_positions': [],
            'face_ratios': [],
            'facial_symmetry': [],
            'eye_spacing': [],
            'face_shape_consistency': []
        }
        
        for face in faces:
            if self.use_dlib:
                x, y, w, h = face.left(), face.top(), face.width(), face.height()
            else:
                x, y, w, h = face
            
            # Face size relative to frame
            frame_area = frame.shape[0] * frame.shape[1]
            face_area = w * h
            face_ratio = face_area / frame_area if frame_area > 0 else 0
            features['face_ratios'].append(face_ratio)
            features['face_sizes'].append((w, h))
            features['face_positions'].append((x, y))
            
            # Extract landmarks for symmetry analysis
            if self.use_dlib and self.has_landmarks and self.landmark_predictor:
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    shape = self.landmark_predictor(gray, face if self.use_dlib else dlib.rectangle(x, y, x+w, y+h))
                    landmarks = face_utils.shape_to_np(shape)
                    
                    # Calculate facial symmetry (left vs right face)
                    face_center_x = x + w // 2
                    left_points = [p for p in landmarks if p[0] < face_center_x]
                    right_points = [p for p in landmarks if p[0] > face_center_x]
                    
                    if len(left_points) > 0 and len(right_points) > 0:
                        left_centroid = np.mean(left_points, axis=0)
                        right_centroid = np.mean(right_points, axis=0)
                        symmetry = 1.0 - (np.abs(left_centroid[1] - right_centroid[1]) / h) if h > 0 else 0.5
                        features['facial_symmetry'].append(symmetry)
                    
                    # Eye spacing analysis
                    if len(landmarks) >= 68:
                        left_eye = landmarks[36:42]  # Left eye landmarks
                        right_eye = landmarks[42:48]  # Right eye landmarks
                        left_eye_center = np.mean(left_eye, axis=0)
                        right_eye_center = np.mean(right_eye, axis=0)
                        eye_distance = np.linalg.norm(left_eye_center - right_eye_center)
                        eye_spacing_ratio = eye_distance / w if w > 0 else 0.5
                        features['eye_spacing'].append(eye_spacing_ratio)
                        
                except Exception as e:
                    print(f"Error extracting landmarks: {e}")
                    features['facial_symmetry'].append(0.5)
                    features['eye_spacing'].append(0.5)
            else:
                features['facial_symmetry'].append(0.5)
                features['eye_spacing'].append(0.5)
        
        return features


class VideoFaceDataset(Dataset):
    """Dataset that extracts faces from video frames"""
    def __init__(self, video_paths: List[str], labels: List[int], transform=None, frames_per_video: int = 16):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.face_detector = FaceDetector()
        
    def __len__(self):
        return len(self.video_paths)
    
    def extract_faces_from_video(self, video_path: str) -> List[np.ndarray]:
        """Extract faces from video frames"""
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
                
                # Detect faces
                if self.face_detector.use_dlib:
                    detected_faces = self.face_detector.detect_faces_dlib(frame)
                else:
                    detected_faces = self.face_detector.detect_faces_opencv(frame)
                
                if len(detected_faces) > 0:
                    # Use first detected face
                    face_data = self.face_detector.extract_face_features(frame, detected_faces[0])
                    if face_data and face_data['face_image'] is not None:
                        face_rgb = cv2.cvtColor(face_data['face_image'], cv2.COLOR_BGR2RGB)
                        faces_list.append(face_rgb)
                
                if len(faces_list) >= self.frames_per_video:
                    break
            
            cap.release()
        
        else:
            # For images, treat as single frame video
            try:
                img = cv2.imread(video_path)
                if img is not None:
                    if self.face_detector.use_dlib:
                        detected_faces = self.face_detector.detect_faces_dlib(img)
                    else:
                        detected_faces = self.face_detector.detect_faces_opencv(img)
                    
                    if len(detected_faces) > 0:
                        face_data = self.face_detector.extract_face_features(img, detected_faces[0])
                        if face_data and face_data['face_image'] is not None:
                            face_rgb = cv2.cvtColor(face_data['face_image'], cv2.COLOR_BGR2RGB)
                            for _ in range(self.frames_per_video):
                                faces_list.append(face_rgb)
            except:
                pass
        
        # Pad with blank images if needed
        while len(faces_list) < self.frames_per_video:
            if faces_list:
                faces_list.append(faces_list[-1])
            else:
                faces_list.append(np.zeros((224, 224, 3), dtype=np.uint8))
        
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


class FaceTemporalCNN(nn.Module):
    """CNN with temporal aggregation specifically for face analysis"""
    def __init__(self, backbone='resnet18', num_classes=2, dropout=0.3):
        super().__init__()
        
        if backbone == 'resnet18':
            backbone_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            in_features = backbone_model.fc.in_features
        elif backbone == 'resnet50':
            backbone_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            in_features = backbone_model.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        self.backbone = nn.Sequential(*list(backbone_model.children())[:-1])
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
        # Specialized classifier for face structure analysis
        self.face_classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout * 0.3),
            nn.Linear(256, num_classes)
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
        logits = self.face_classifier(pooled)
        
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
    
    train_ds = VideoFaceDataset(train_paths, train_labels, transform=train_tf, frames_per_video=frames_per_video)
    val_ds = VideoFaceDataset(val_paths, val_labels, transform=eval_tf, frames_per_video=frames_per_video)
    test_ds = VideoFaceDataset(test_paths, test_labels, transform=eval_tf, frames_per_video=frames_per_video)
    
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
    print("Focus: Facial structure analysis")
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
    
    model = FaceTemporalCNN(backbone=backbone, num_classes=len(idx_to_class)).to(device)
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
    model_filename = f'video_face_{backbone}.pt'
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
        print("   - Training for more epochs")
        print("   - Using ResNet50 backbone")
        print("   - Increasing frames per video")


def main():
    parser = argparse.ArgumentParser(description='Train face-focused video deepfake classifier')
    parser.add_argument('--dataset', type=str, default=os.path.join('data', 'images'), 
                        help='Root containing Train/Validation/Test directories')
    parser.add_argument('--out', type=str, default='models', help='Output directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch', type=int, default=12, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--wd', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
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

