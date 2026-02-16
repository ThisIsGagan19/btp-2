"""
QR Shield AI - Hybrid CNN-ViT Implementation
Combines CNN's local feature extraction with Transformer's global attention
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import json
from torchvision import transforms

class QRCodeDataset(Dataset):
    """Dataset for Hybrid model"""
    
    def __init__(self, image_paths, labels, transform=None, target_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.target_size = target_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = cv2.imread(str(img_path))
        
        if img is None:
            img = np.zeros((*self.target_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)
        
        if self.transform:
            img = self.transform(img)
        else:
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label

class PatchEmbedding(nn.Module):
    """Convert CNN feature maps into patch embeddings"""
    
    def __init__(self, img_size=28, patch_size=4, in_channels=256, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # Linear projection of flattened patches
        self.proj = nn.Conv2d(
            in_channels, 
            embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
    
    def forward(self, x):
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2)  # (B, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (B, n_patches, embed_dim)
        return x

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x

class TransformerBlock(nn.Module):
    """Transformer encoder block"""
    
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Self-attention with residual
        x = x + self.attn(self.norm1(x))
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x

class HybridCNNViT(nn.Module):
    """
    Hybrid CNN-Vision Transformer Architecture
    
    Architecture Flow:
    1. CNN Backbone for local feature extraction (224×224 → 28×28×256)
    2. Patch Embedding from CNN features (28×28 → 49 patches)
    3. Transformer Encoder for global attention
    4. Classification Head
    """
    
    def __init__(self, num_classes=2, img_size=224, patch_size=4, 
                 embed_dim=512, depth=6, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        
        # ===== CNN Backbone =====
        self.cnn_backbone = nn.Sequential(
            # Block 1: 224 → 112
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2: 112 → 56
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3: 56 → 28
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # ===== Patch Embedding =====
        # After CNN: 28×28 feature map with 256 channels
        # We'll use 4×4 patches from this feature map
        self.patch_embed = PatchEmbedding(
            img_size=28,
            patch_size=patch_size,
            in_channels=256,
            embed_dim=embed_dim
        )
        
        # Number of patches: (28/4)² = 49
        num_patches = (28 // patch_size) ** 2
        
        # ===== Position Embedding =====
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        
        # ===== Transformer Encoder =====
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # ===== Classification Head =====
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # 1. CNN feature extraction
        x = self.cnn_backbone(x)  # (B, 256, 28, 28)
        
        # 2. Patch embedding
        x = self.patch_embed(x)  # (B, num_patches, embed_dim)
        
        # 3. Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches+1, embed_dim)
        
        # 4. Add position embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # 5. Transformer encoder
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # 6. Classification (use CLS token)
        cls_output = x[:, 0]
        x = self.head(cls_output)
        
        return x

class HybridTrainer:
    """Training pipeline for Hybrid CNN-ViT"""
    
    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"🖥️ Using device: {self.device}")
        print(f"📊 Total parameters: {total_params:,}")
        print(f"📊 Trainable parameters: {trainable_params:,}")
    
    def get_transforms(self):
        """Data augmentation"""
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def prepare_dataloaders(self, base_path='dataset/processed', 
                           batch_size=24, num_workers=2):
        """Prepare dataloaders"""
        print("\n📊 Preparing Hybrid model dataloaders...")
        
        train_transform, val_transform = self.get_transforms()
        
        # Load data
        train_genuine = list(Path(f'{base_path}/train/genuine').glob('*.png'))
        train_fake = list(Path(f'{base_path}/train/fake').glob('*.png'))
        train_images = train_genuine + train_fake
        train_labels = [0] * len(train_genuine) + [1] * len(train_fake)
        
        test_genuine = list(Path(f'{base_path}/test/genuine').glob('*.png'))
        test_fake = list(Path(f'{base_path}/test/fake').glob('*.png'))
        test_images = test_genuine + test_fake
        test_labels = [0] * len(test_genuine) + [1] * len(test_fake)
        
        # Create datasets
        train_dataset = QRCodeDataset(train_images, train_labels, transform=train_transform)
        test_dataset = QRCodeDataset(test_images, test_labels, transform=val_transform)
        
        # Create loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers, 
            pin_memory=True if self.device == 'cuda' else False
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers, 
            pin_memory=True if self.device == 'cuda' else False
        )
        
        print(f"✅ Dataloaders created:")
        print(f"   - Training: {len(train_dataset)} samples")
        print(f"   - Testing: {len(test_dataset)} samples")
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader, criterion, optimizer):
        """Train one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
        
        return running_loss / len(train_loader), correct / total
    
    def validate(self, val_loader, criterion):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc='Validation', leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return running_loss / len(val_loader), correct / total, all_preds, all_labels
    
    def train(self, train_loader, val_loader, epochs=15, lr=1e-4):
        """Complete training loop"""
        print(f"\n🚀 Starting Hybrid CNN-ViT training for {epochs} epochs...")
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.05)
        
        # Warmup + Cosine scheduler
        warmup_epochs = 3
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=epochs - warmup_epochs,
            eta_min=1e-6
        )
        
        best_val_acc = 0.0
        patience = 7
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("=" * 60)
            
            # Warmup learning rate
            if epoch < warmup_epochs:
                lr_scale = (epoch + 1) / warmup_epochs
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr * lr_scale
            
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
            
            if epoch >= warmup_epochs:
                scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/hybrid_cnn_vit_best.pth')
                print(f"✅ Best model saved! (Val Acc: {val_acc:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⚠️ Early stopping at epoch {epoch+1}")
                break
        
        print(f"\n✅ Training complete! Best Val Acc: {best_val_acc:.4f}")
        self.save_history()
    
    def evaluate(self, test_loader):
        """Evaluate on test set"""
        print("\n📈 Evaluating Hybrid CNN-ViT...")
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc='Testing'):
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        results = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds),
            'recall': recall_score(all_labels, all_preds),
            'f1_score': f1_score(all_labels, all_preds),
            'predictions': all_preds,
            'true_labels': all_labels
        }
        
        print(f"\n✅ Hybrid CNN-ViT Test Results:")
        print(f"   - Accuracy:  {results['accuracy']:.4f}")
        print(f"   - Precision: {results['precision']:.4f}")
        print(f"   - Recall:    {results['recall']:.4f}")
        print(f"   - F1-Score:  {results['f1_score']:.4f}")
        
        return results
    
    def plot_training_history(self, save_path='results/hybrid_training_history.png'):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_title('Hybrid CNN-ViT - Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_title('Hybrid CNN-ViT - Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to: {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, results, save_path='results/hybrid_confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='YlOrRd',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title(f'Hybrid CNN-ViT Confusion Matrix\nAccuracy: {results["accuracy"]*100:.2f}%',
                 fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontweight='bold')
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to: {save_path}")
        plt.close()
    
    def print_classification_report(self, results):
        """Print classification report"""
        report = classification_report(
            results['true_labels'],
            results['predictions'],
            target_names=['Genuine', 'Fake'],
            digits=4
        )
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION REPORT")
        print("=" * 60)
        print(report)
    
    def save_history(self, filepath='results/hybrid_history.json'):
        """Save history"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"✅ History saved to: {filepath}")

def train_hybrid_pipeline():
    """Complete Hybrid training pipeline"""
    print("=" * 70)
    print("HYBRID CNN-VIT QR CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    
    # Initialize model with smaller dimensions for CPU training
    model = HybridCNNViT(
        num_classes=2,
        img_size=224,
        patch_size=4,
        embed_dim=512,  # Reduced from 768
        depth=6,
        num_heads=8,  # Reduced from 12
        mlp_ratio=4.0,
        dropout=0.1
    )
    
    trainer = HybridTrainer(model)
    
    train_loader, test_loader = trainer.prepare_dataloaders(batch_size=24, num_workers=2)
    trainer.train(train_loader, test_loader, epochs=15, lr=1e-4)
    
    # Load best model
    model.load_state_dict(torch.load('models/hybrid_cnn_vit_best.pth'))
    trainer.model = model
    
    results = trainer.evaluate(test_loader)
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(results)
    trainer.print_classification_report(results)
    
    # Save results
    with open('results/hybrid_results.json', 'w') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        }, f, indent=4)
    
    print("\n" + "=" * 70)
    print("✅ HYBRID CNN-VIT TRAINING COMPLETE!")
    print("=" * 70)
    
    return trainer, results

if __name__ == "__main__":
    hybrid_trainer, results = train_hybrid_pipeline()
