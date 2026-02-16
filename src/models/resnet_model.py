"""
QR Shield AI - ResNet50 Transfer Learning
Advanced QR code classification using ResNet50 with transfer learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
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

class QRCodeDataset(Dataset):
    """Dataset with advanced augmentation for ResNet"""
    
    def __init__(self, image_paths, labels, transform=None, target_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.target_size = target_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        img = cv2.imread(str(img_path))
        
        if img is None:
            img = np.zeros((*self.target_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
        else:
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label

class ResNet50QRClassifier(nn.Module):
    """
    ResNet50-based QR classifier with transfer learning
    
    Architecture:
    - Pre-trained ResNet50 backbone (ImageNet weights)
    - Custom classification head
    - Fine-tuning strategy
    """
    
    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=False):
        super(ResNet50QRClassifier, self).__init__()
        
        # Load pre-trained ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.resnet.parameters():
                param.requires_grad = False
        
        # Get the number of features from the last layer
        num_features = self.resnet.fc.in_features
        
        # Replace the final fully connected layer
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning"""
        for param in self.resnet.parameters():
            param.requires_grad = True
        print("✅ Backbone unfrozen for fine-tuning")

class ResNetTrainer:
    """Training pipeline for ResNet model"""
    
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
        
        print(f"🖥️ Using device: {self.device}")
        print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    def get_transforms(self):
        """
        Get data augmentation transforms
        
        Returns:
            train_transform, val_transform
        """
        # Training augmentation
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Validation transform (no augmentation)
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
                           batch_size=32, num_workers=2):
        """Prepare dataloaders with augmentation"""
        
        print("\n📊 Preparing ResNet dataloaders...")
        
        train_transform, val_transform = self.get_transforms()
        
        # Training data
        train_genuine = list(Path(f'{base_path}/train/genuine').glob('*.png'))
        train_fake = list(Path(f'{base_path}/train/fake').glob('*.png'))
        
        train_images = train_genuine + train_fake
        train_labels = [0] * len(train_genuine) + [1] * len(train_fake)
        
        # Test data
        test_genuine = list(Path(f'{base_path}/test/genuine').glob('*.png'))
        test_fake = list(Path(f'{base_path}/test/fake').glob('*.png'))
        
        test_images = test_genuine + test_fake
        test_labels = [0] * len(test_genuine) + [1] * len(test_fake)
        
        # Create datasets with transforms
        train_dataset = QRCodeDataset(train_images, train_labels, transform=train_transform)
        test_dataset = QRCodeDataset(test_images, test_labels, transform=val_transform)
        
        # Create dataloaders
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
        print(f"   - Training samples: {len(train_dataset)}")
        print(f"   - Testing samples: {len(test_dataset)}")
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader, criterion, optimizer):
        """Train for one epoch"""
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
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, criterion):
        """Validate the model"""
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
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc, all_preds, all_labels
    
    def train(self, train_loader, val_loader, epochs=20, 
              lr=0.001, use_two_stage=True):
        """
        Two-stage training:
        Stage 1: Train only classifier head (backbone frozen)
        Stage 2: Fine-tune entire network
        """
        
        print(f"\n🚀 Starting ResNet training...")
        
        criterion = nn.CrossEntropyLoss()
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        
        if use_two_stage:
            # Stage 1: Train classifier head only
            print("\n" + "="*60)
            print("STAGE 1: Training classifier head (backbone frozen)")
            print("="*60)
            
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=lr
            )
            
            for epoch in range(epochs // 2):
                print(f"\nEpoch {epoch+1}/{epochs//2}")
                print("-" * 60)
                train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
                val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
                
                self.history['train_loss'].append(train_loss)
                self.history['train_acc'].append(train_acc)
                self.history['val_loss'].append(val_loss)
                self.history['val_acc'].append(val_acc)
                
                print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
                print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
                
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(self.model.state_dict(), 'models/resnet50_best.pth')
                    print(f"✅ New best model saved! (Val Acc: {val_acc:.4f})")
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"\n⚠️ Early stopping in Stage 1")
                    break
            
            # Stage 2: Fine-tune entire network
            print("\n" + "="*60)
            print("STAGE 2: Fine-tuning entire network")
            print("="*60)
            
            self.model.unfreeze_backbone()
            optimizer = optim.Adam(self.model.parameters(), lr=lr/10)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=3
            )
            patience_counter = 0
        else:
            optimizer = optim.Adam(self.model.parameters(), lr=lr)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=0.5, patience=3
            )
        
        # Continue training
        start_epoch = epochs // 2 if use_two_stage else 0
        for epoch in range(start_epoch, epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 60)
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
            
            scheduler.step(val_loss)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/resnet50_best.pth')
                print(f"✅ New best model saved! (Val Acc: {val_acc:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⚠️ Early stopping after {epoch+1} epochs")
                break
        
        print(f"\n✅ Training completed!")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        self.save_history()
    
    def evaluate(self, test_loader):
        """Evaluate on test set"""
        print("\n📈 Evaluating ResNet model...")
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc='Testing'):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds)
        recall = recall_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': all_preds,
            'true_labels': all_labels,
            'probabilities': all_probs
        }
        
        print(f"\n✅ ResNet50 Test Results:")
        print(f"   - Accuracy:  {accuracy:.4f}")
        print(f"   - Precision: {precision:.4f}")
        print(f"   - Recall:    {recall:.4f}")
        print(f"   - F1-Score:  {f1:.4f}")
        
        return results
    
    def plot_training_history(self, save_path='results/resnet_training_history.png'):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_title('ResNet50 - Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_title('ResNet50 - Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to: {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, results, save_path='results/resnet_confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Greens',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title('ResNet50 Confusion Matrix\nTest Accuracy: {:.2f}%'.format(
            results['accuracy'] * 100
        ), fontsize=14, fontweight='bold')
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
    
    def save_history(self, filepath='results/resnet_history.json'):
        """Save training history"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"✅ History saved to: {filepath}")

def train_resnet_pipeline():
    """Complete ResNet training pipeline"""
    
    print("=" * 70)
    print("RESNET50 QR CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    print("\n⚠️  Note: Training from scratch (no pre-trained weights)")
    print("    Due to SSL certificate issues with downloading ImageNet weights\n")
    
    # Initialize model without transfer learning (training from scratch)
    model = ResNet50QRClassifier(
        num_classes=2,
        pretrained=False,  # Train from scratch due to SSL issues
        freeze_backbone=False
    )
    
    # Create trainer
    trainer = ResNetTrainer(model)
    
    # Prepare data
    train_loader, test_loader = trainer.prepare_dataloaders(
        batch_size=32,
        num_workers=2
    )
    
    # Train from scratch (no two-stage needed without pre-trained weights)
    trainer.train(
        train_loader,
        test_loader,
        epochs=10,  # Reduced from 30 for faster CPU training
        lr=0.001,
        use_two_stage=False  # No transfer learning, so no two-stage
    )
    
    # Load best model
    model.load_state_dict(torch.load('models/resnet50_best.pth'))
    trainer.model = model
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    
    # Visualizations
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(results)
    trainer.print_classification_report(results)
    
    # Save results
    with open('results/resnet_results.json', 'w') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        }, f, indent=4)
    
    print("\n" + "=" * 70)
    print("✅ RESNET50 TRAINING COMPLETE!")
    print("=" * 70)
    
    return trainer, results

if __name__ == "__main__":
    resnet_trainer, results = train_resnet_pipeline()
