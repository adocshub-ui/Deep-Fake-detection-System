import argparse
import json
import os
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from collections import Counter
import numpy as np


def build_dataloaders(dataset_root: str, batch_size: int, num_workers: int, use_weighted_sampler: bool) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    train_dir = os.path.join(dataset_root, 'Train')
    val_dir = os.path.join(dataset_root, 'Validation')
    test_dir = os.path.join(dataset_root, 'Test')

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

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    idx_to_class = {v: k for k, v in train_ds.class_to_idx.items()}

    if use_weighted_sampler:
        labels = [y for _, y in train_ds.samples]
        counts = Counter(labels)
        total = sum(counts.values())
        class_weights = {cls: total / (len(counts) * cnt) for cls, cnt in counts.items()}
        sample_weights = [class_weights[y] for _, y in train_ds.samples]
        sampler = torch.utils.data.WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, idx_to_class


def build_model(num_classes: int, arch: str) -> nn.Module:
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
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if not tta:
            logits = model(images)
        else:
            # Simple TTA: original + horizontal flip
            logits1 = model(images)
            logits2 = model(torch.flip(images, dims=[3]))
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
):
    os.makedirs(output_dir, exist_ok=True)
    train_loader, val_loader, test_loader, idx_to_class = build_dataloaders(dataset_root, batch_size, num_workers, use_weighted_sampler=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(num_classes=len(idx_to_class), arch='resnet50').to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    best_val_acc = 0.0
    best_state = None
    patience_left = early_stop_patience

    for epoch in range(1, epochs + 1):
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

        val_acc, val_loss = evaluate(model, val_loader, device, tta=True)
        scheduler.step(val_acc)

        print(f"Epoch {epoch:03d}/{epochs} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            patience_left = early_stop_patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('Early stopping triggered.')
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final evaluation on test set
    test_acc, test_loss = evaluate(model, test_loader, device, tta=True)
    print(f"Test: loss={test_loss:.4f} acc={test_acc:.4f}")

    # Save artifacts
    model_path = os.path.join(output_dir, 'image_resnet18.pt')
    labels_path = os.path.join(output_dir, 'image_labels.json')
    torch.save(model.state_dict(), model_path)
    with open(labels_path, 'w') as f:
        json.dump(idx_to_class, f)
    print(f"Saved model to {model_path}")
    print(f"Saved labels to {labels_path}")


def main():
    parser = argparse.ArgumentParser(description='Train image deepfake classifier (Real vs Fake)')
    parser.add_argument('--dataset', type=str, default=os.path.join('data', 'images'), help='Root containing Train/Validation/Test directories')
    parser.add_argument('--out', type=str, default='models', help='Output directory for model artifacts')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--wd', type=float, default=1e-4)
    parser.add_argument('--workers', type=int, default=0, help='Number of data loading workers (0 recommended to avoid pickling issues)')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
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
    )


if __name__ == '__main__':
    main()


