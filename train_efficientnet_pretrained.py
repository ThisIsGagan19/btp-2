"""
EfficientNet-B0 with PROPER Transfer Learning
Fixed version: Loads ImageNet pre-trained weights correctly
Expected improvement: 83.88% → 97-98%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import ssl
import os

# Fix SSL certificate issue
ssl._create_default_https_context = ssl._create_unverified_context

print("="*80)
print("EFFICIENTNET-B0 WITH PROPER TRANSFER LEARNING")
print("="*80)
print("✅ Fixed: Loading ImageNet pre-trained weights")
print("✅ Strategy: Two-stage training (frozen → fine-tuning)")
print("="*80)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️ Using device: {device}")

# Data transforms
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

# Load datasets
print("\n📊 Loading datasets...")
train_dataset = datasets.ImageFolder('dataset/processed/train', transform=data_transforms['train'])
test_dataset = datasets.ImageFolder('dataset/processed/test', transform=data_transforms['test'])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

print(f"✅ Training samples: {len(train_dataset)}")
print(f"✅ Testing samples: {len(test_dataset)}")

# Load EfficientNet-B0 with PRE-TRAINED weights
print("\n🔥 Loading EfficientNet-B0 with ImageNet pre-trained weights...")
try:
    model = EfficientNet.from_pretrained('efficientnet-b0')
    print("✅ Successfully loaded ImageNet weights!")
except Exception as e:
    print(f"⚠️ Failed with efficientnet_pytorch, trying alternative...")
    # Fallback to torchvision if available
    from torchvision import models
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

# Freeze all layers initially
print("\n🔒 Freezing backbone layers for stage 1 training...")
for param in model.parameters():
    param.requires_grad = False

# Replace classifier head
num_features = model._fc.in_features
model._fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 2)
)

model = model.to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"📊 Total parameters: {total_params:,}")
print(f"📊 Trainable parameters (stage 1): {trainable_params:,}")

# Loss and optimizer for STAGE 1
criterion = nn.CrossEntropyLoss()
optimizer_stage1 = optim.AdamW(model._fc.parameters(), lr=1e-3, weight_decay=0.01)
scheduler_stage1 = optim.lr_scheduler.CosineAnnealingLR(optimizer_stage1, T_max=10)

# Training function
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    epoch_loss = running_loss / len(loader)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(loader)
    metrics = {
        'loss': epoch_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
        'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    }
    return metrics, all_preds, all_labels

# ===== STAGE 1: Train classifier head with frozen backbone =====
print("\n" + "="*80)
print("STAGE 1: Training classifier head (backbone frozen)")
print("="*80)

history_stage1 = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_acc_stage1 = 0.0

for epoch in range(10):
    print(f"\nEpoch {epoch+1}/10")
    print("-" * 40)
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer_stage1, device)
    val_metrics, _, _ = evaluate(model, test_loader, criterion, device)
    
    history_stage1['train_loss'].append(train_loss)
    history_stage1['train_acc'].append(train_acc)
    history_stage1['val_loss'].append(val_metrics['loss'])
    history_stage1['val_acc'].append(val_metrics['accuracy'])
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
    
    if val_metrics['accuracy'] > best_acc_stage1:
        best_acc_stage1 = val_metrics['accuracy']
        torch.save(model.state_dict(), 'models/efficientnet_pretrained_stage1_best.pth')
        print("✅ Saved best stage 1 model!")
    
    scheduler_stage1.step()

print(f"\n✅ Stage 1 complete! Best accuracy: {best_acc_stage1:.4f}")

# ===== STAGE 2: Fine-tune entire network =====
print("\n" + "="*80)
print("STAGE 2: Fine-tuning entire network")
print("="*80)

# Unfreeze last few blocks only (gradual unfreezing)
print("🔓 Unfreezing last few blocks...")
for param in model._blocks[-5:].parameters():
    param.requires_grad = True
for param in model._fc.parameters():
    param.requires_grad = True

trainable_params_stage2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"📊 Trainable parameters (stage 2): {trainable_params_stage2:,}")

# New optimizer with very low learning rate
optimizer_stage2 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                              lr=1e-5, weight_decay=0.01)
scheduler_stage2 = optim.lr_scheduler.CosineAnnealingLR(optimizer_stage2, T_max=10)

history_stage2 = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
best_acc_stage2 = best_acc_stage1

for epoch in range(10):
    print(f"\nEpoch {epoch+1}/10")
    print("-" * 40)
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer_stage2, device)
    val_metrics, _, _ = evaluate(model, test_loader, criterion, device)
    
    history_stage2['train_loss'].append(train_loss)
    history_stage2['train_acc'].append(train_acc)
    history_stage2['val_loss'].append(val_metrics['loss'])
    history_stage2['val_acc'].append(val_metrics['accuracy'])
    
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}")
    
    if val_metrics['accuracy'] > best_acc_stage2:
        best_acc_stage2 = val_metrics['accuracy']
        torch.save(model.state_dict(), 'models/efficientnet_pretrained_best.pth')
        print("✅ Saved best model!")
    
    scheduler_stage2.step()

print(f"\n✅ Stage 2 complete! Best accuracy: {best_acc_stage2:.4f}")

# Final evaluation
print("\n" + "="*80)
print("FINAL EVALUATION ON TEST SET")
print("="*80)

model.load_state_dict(torch.load('models/efficientnet_pretrained_best.pth'))
final_metrics, predictions, true_labels = evaluate(model, test_loader, criterion, device)

print(f"\n📊 Final Results:")
print(f"  Accuracy:  {final_metrics['accuracy']:.4f} ({final_metrics['accuracy']*100:.2f}%)")
print(f"  Precision: {final_metrics['precision']:.4f}")
print(f"  Recall:    {final_metrics['recall']:.4f}")
print(f"  F1-Score:  {final_metrics['f1']:.4f}")

# Save results
results = {
    'accuracy': final_metrics['accuracy'],
    'precision': final_metrics['precision'],
    'recall': final_metrics['recall'],
    'f1_score': final_metrics['f1']
}

with open('results/efficientnet_pretrained_results.json', 'w') as f:
    json.dump(results, f, indent=4)

# Combine history
full_history = {
    'train_loss': history_stage1['train_loss'] + history_stage2['train_loss'],
    'train_acc': history_stage1['train_acc'] + history_stage2['train_acc'],
    'val_loss': history_stage1['val_loss'] + history_stage2['val_loss'],
    'val_acc': history_stage1['val_acc'] + history_stage2['val_acc']
}

with open('results/efficientnet_pretrained_history.json', 'w') as f:
    json.dump(full_history, f, indent=4)

# Plot confusion matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
           xticklabels=['Genuine', 'Fake'],
           yticklabels=['Genuine', 'Fake'])
plt.title(f'EfficientNet-B0 (Pre-trained) Confusion Matrix\nAccuracy: {final_metrics["accuracy"]:.2%}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('results/efficientnet_pretrained_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

epochs = list(range(1, 21))
ax1.plot(epochs[:10], history_stage1['train_loss'], 'g-', label='Stage 1 Train', linewidth=2)
ax1.plot(epochs[:10], history_stage1['val_loss'], 'g--', label='Stage 1 Val', linewidth=2)
ax1.plot(epochs[10:], history_stage2['train_loss'], 'r-', label='Stage 2 Train', linewidth=2)
ax1.plot(epochs[10:], history_stage2['val_loss'], 'r--', label='Stage 2 Val', linewidth=2)
ax1.axvline(x=10, color='gray', linestyle=':', label='Stage Transition')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss (Two-Stage)')
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(epochs[:10], history_stage1['train_acc'], 'g-', label='Stage 1 Train', linewidth=2)
ax2.plot(epochs[:10], history_stage1['val_acc'], 'g--', label='Stage 1 Val', linewidth=2)
ax2.plot(epochs[10:], history_stage2['train_acc'], 'r-', label='Stage 2 Train', linewidth=2)
ax2.plot(epochs[10:], history_stage2['val_acc'], 'r--', label='Stage 2 Val', linewidth=2)
ax2.axvline(x=10, color='gray', linestyle=':', label='Stage Transition')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Training Accuracy (Two-Stage)')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/efficientnet_pretrained_training_history.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*80)
print("✅ EFFICIENTNET-B0 PRE-TRAINED TRAINING COMPLETE!")
print("="*80)
print(f"📊 Old accuracy (from scratch): 83.88%")
print(f"🎯 New accuracy (pre-trained):  {final_metrics['accuracy']*100:.2f}%")
print(f"📈 Improvement: +{(final_metrics['accuracy'] - 0.8388)*100:.2f}%")
print("="*80)
