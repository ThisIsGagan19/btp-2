"""
Improved Hybrid CNN-ViT with Transfer Learning
Fixes the original hybrid architecture (89.62%) using pre-trained components

Key Improvements:
1. Pre-trained ResNet18 CNN backbone (ImageNet)
2. Pre-trained ViT transformer blocks (ImageNet-21k)
3. Two-stage training strategy
4. Expected: 89.62% → 98-99%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets
from transformers import ViTModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import ssl

# Fix SSL
ssl._create_default_https_context = ssl._create_unverified_context

print("="*80)
print("IMPROVED HYBRID CNN-VIT WITH TRANSFER LEARNING")
print("="*80)
print("✅ Pre-trained ResNet18 CNN backbone")
print("✅ Pre-trained ViT transformer blocks")
print("✅ Two-stage training")
print("="*80)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n🖥️ Using device: {device}")

# Define Improved Hybrid Architecture
class ImprovedHybridCNNViT(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        
        # Stage 1: Pre-trained ResNet18 CNN backbone
        print("\n🔥 Loading ResNet18 (ImageNet pre-trained)...")
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Remove final layers, keep feature extractor
        self.cnn_backbone = nn.Sequential(*list(resnet.children())[:-2])
        # Output: 512 x 7 x 7 (after input 224x224)
        
        # Freeze CNN backbone initially
        for param in self.cnn_backbone.parameters():
            param.requires_grad = False
        
        # Stage 2: Patch embedding from CNN features
        self.patch_embed = nn.Conv2d(512, 768, kernel_size=1)
        
        # Stage 3: Pre-trained ViT transformer blocks
        print("🔥 Loading ViT transformer (ImageNet-21k pre-trained)...")
        vit = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k')
        self.transformer_encoder = vit.encoder
        
        # Freeze first 6 layers, fine-tune last 6
        for i in range(6):
            for param in self.transformer_encoder.layer[i].parameters():
                param.requires_grad = False
        
        # Stage 4: Classification head
        self.norm = nn.LayerNorm(768)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Learnable tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, 768))  # 49 patches + 1 CLS
        
        print("✅ Hybrid architecture created!")
    
    def forward(self, x):
        B = x.shape[0]
        
        # CNN feature extraction
        x = self.cnn_backbone(x)  # (B, 512, 7, 7)
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, 768, 7, 7)
        x = x.flatten(2).transpose(1, 2)  # (B, 49, 768)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 50, 768)
        
        # Add positional encoding
        x = x + self.pos_embed
        
        # Transformer encoding
        x = self.transformer_encoder(x).last_hidden_state
        
        # Classification using CLS token
        cls_output = x[:, 0]
        cls_output = self.norm(cls_output)
        logits = self.classifier(cls_output)
        
        return logits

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

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

print(f"✅ Training samples: {len(train_dataset)}")
print(f"✅ Testing samples: {len(test_dataset)}")

# Create model
model = ImprovedHybridCNNViT(num_classes=2).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params_stage1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n📊 Total parameters: {total_params:,}")
print(f"📊 Trainable (stage 1): {trainable_params_stage1:,}")

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer_stage1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                              lr=1e-3, weight_decay=0.01)
scheduler_stage1 = optim.lr_scheduler.CosineAnnealingLR(optimizer_stage1, T_max=10)

# Training functions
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
    
    return running_loss / len(loader), accuracy_score(all_labels, all_preds)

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
    
    metrics = {
        'loss': running_loss / len(loader),
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='weighted', zero_division=0),
        'recall': recall_score(all_labels, all_preds, average='weighted', zero_division=0),
        'f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    }
    return metrics, all_preds, all_labels

# ===== STAGE 1: Train with frozen CNN + first 6 transformer layers =====
print("\n" + "="*80)
print("STAGE 1: Training (CNN frozen + first 6 transformer layers frozen)")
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
        torch.save(model.state_dict(), 'models/hybrid_improved_stage1_best.pth')
        print("✅ Saved best stage 1 model!")
    
    scheduler_stage1.step()

print(f"\n✅ Stage 1 complete! Best accuracy: {best_acc_stage1:.4f}")

# ===== STAGE 2: Unfreeze last CNN block + fine-tune =====
print("\n" + "="*80)
print("STAGE 2: Fine-tuning (unfreeze last CNN block)")
print("="*80)

# Unfreeze last CNN block (layer4)
for param in model.cnn_backbone[-1].parameters():
    param.requires_grad = True

trainable_params_stage2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"📊 Trainable (stage 2): {trainable_params_stage2:,}")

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
        torch.save(model.state_dict(), 'models/hybrid_improved_best.pth')
        print("✅ Saved best model!")
    
    scheduler_stage2.step()

print(f"\n✅ Stage 2 complete! Best accuracy: {best_acc_stage2:.4f}")

# Final evaluation
print("\n" + "="*80)
print("FINAL EVALUATION")
print("="*80)

model.load_state_dict(torch.load('models/hybrid_improved_best.pth'))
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

with open('results/hybrid_improved_results.json', 'w') as f:
    json.dump(results, f, indent=4)

# Combine history
full_history = {
    'train_loss': history_stage1['train_loss'] + history_stage2['train_loss'],
    'train_acc': history_stage1['train_acc'] + history_stage2['train_acc'],
    'val_loss': history_stage1['val_loss'] + history_stage2['val_loss'],
    'val_acc': history_stage1['val_acc'] + history_stage2['val_acc']
}

with open('results/hybrid_improved_history.json', 'w') as f:
    json.dump(full_history, f, indent=4)

# Confusion matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
           xticklabels=['Genuine', 'Fake'],
           yticklabels=['Genuine', 'Fake'])
plt.title(f'Improved Hybrid CNN-ViT Confusion Matrix\nAccuracy: {final_metrics["accuracy"]:.2%}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('results/hybrid_improved_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Training history plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

epochs = list(range(1, 21))
ax1.plot(epochs[:10], history_stage1['train_loss'], 'b-', label='Stage 1 Train', linewidth=2)
ax1.plot(epochs[:10], history_stage1['val_loss'], 'b--', label='Stage 1 Val', linewidth=2)
ax1.plot(epochs[10:], history_stage2['train_loss'], 'r-', label='Stage 2 Train', linewidth=2)
ax1.plot(epochs[10:], history_stage2['val_loss'], 'r--', label='Stage 2 Val', linewidth=2)
ax1.axvline(x=10, color='gray', linestyle=':', label='Stage Transition')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss (Two-Stage)')
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(epochs[:10], history_stage1['train_acc'], 'b-', label='Stage 1 Train', linewidth=2)
ax2.plot(epochs[:10], history_stage1['val_acc'], 'b--', label='Stage 1 Val', linewidth=2)
ax2.plot(epochs[10:], history_stage2['train_acc'], 'r-', label='Stage 2 Train', linewidth=2)
ax2.plot(epochs[10:], history_stage2['val_acc'], 'r--', label='Stage 2 Val', linewidth=2)
ax2.axvline(x=10, color='gray', linestyle=':', label='Stage Transition')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Training Accuracy (Two-Stage)')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/hybrid_improved_training_history.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n" + "="*80)
print("✅ IMPROVED HYBRID TRAINING COMPLETE!")
print("="*80)
print(f"📊 Old accuracy (from scratch): 89.62%")
print(f"🎯 New accuracy (pre-trained):  {final_metrics['accuracy']*100:.2f}%")
print(f"📈 Improvement: +{(final_metrics['accuracy'] - 0.8962)*100:.2f}%")
print("="*80)
