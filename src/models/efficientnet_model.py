"""
QR Shield AI - EfficientNet-B0 Implementation
Advanced QR code classification using EfficientNet-B0 with transfer learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import json
import sys

# Import QRCodeDataset from resnet_model
sys.path.insert(0, str(Path(__file__).parent))
from resnet_model import QRCodeDataset

# Try to import EfficientNet
try:
    from efficientnet_pytorch import EfficientNet
    EFFICIENTNET_AVAILABLE = True
except ImportError:
    EFFICIENTNET_AVAILABLE = False
    print("⚠️  EfficientNet library not found. Install with: pip install efficientnet-pytorch")

class EfficientNetQRClassifier(nn.Module):
    """
    EfficientNet-B0 based QR classifier
    
    More efficient than ResNet with comparable accuracy
    """
    
    def __init__(self, num_classes=2, pretrained=True):
        super(EfficientNetQRClassifier, self).__init__()
        
        if not EFFICIENTNET_AVAILABLE:
            raise ImportError("efficientnet-pytorch not installed. Run: pip install efficientnet-pytorch")
        
        if pretrained:
            try:
                self.efficientnet = EfficientNet.from_pretrained('efficientnet-b0')
            except Exception as e:
                print(f"⚠️  Could not load pretrained weights: {e}")
                print("   Training from scratch instead...")
                self.efficientnet = EfficientNet.from_name('efficientnet-b0')
        else:
            self.efficientnet = EfficientNet.from_name('efficientnet-b0')
        
        # Get number of features
        num_features = self.efficientnet._fc.in_features
        
        # Replace classifier
        self.efficientnet._fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.efficientnet(x)

class EfficientNetTrainer:
    """Training pipeline for EfficientNet"""
    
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
        """Data augmentation for EfficientNet"""
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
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
                           batch_size=32, num_workers=2):
        """Prepare dataloaders"""
        from torch.utils.data import DataLoader
        
        print("\n📊 Preparing EfficientNet dataloaders...")
        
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
    
    def train(self, train_loader, val_loader, epochs=15, lr=0.0001):
        """Complete training loop"""
        print(f"\n🚀 Starting EfficientNet training for {epochs} epochs...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("=" * 60)
            
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
            
            scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/efficientnet_best.pth')
                print(f"✅ Best model saved! (Val Acc: {val_acc:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⚠️ Early stopping after {epoch+1} epochs")
                break
        
        print(f"\n✅ Training complete! Best Val Acc: {best_val_acc:.4f}")
        self.save_history()
    
    def evaluate(self, test_loader):
        """Evaluate on test set"""
        print("\n📈 Evaluating EfficientNet...")
        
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
        
        print(f"\n✅ EfficientNet Test Results:")
        print(f"   - Accuracy:  {results['accuracy']:.4f}")
        print(f"   - Precision: {results['precision']:.4f}")
        print(f"   - Recall:    {results['recall']:.4f}")
        print(f"   - F1-Score:  {results['f1_score']:.4f}")
        
        return results
    
    def plot_training_history(self, save_path='results/efficientnet_training_history.png'):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_title('EfficientNet-B0 - Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_title('EfficientNet-B0 - Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to: {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, results, save_path='results/efficientnet_confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Purples',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title(f'EfficientNet-B0 Confusion Matrix\nAccuracy: {results["accuracy"]*100:.2f}%',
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
    
    def save_history(self, filepath='results/efficientnet_history.json'):
        """Save history"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"✅ History saved to: {filepath}")

def train_efficientnet_pipeline():
    """Complete EfficientNet pipeline"""
    print("=" * 70)
    print("EFFICIENTNET-B0 QR CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    
    # Initialize model
    model = EfficientNetQRClassifier(num_classes=2, pretrained=False)  # Train from scratch
    trainer = EfficientNetTrainer(model)
    
    # Prepare data
    train_loader, test_loader = trainer.prepare_dataloaders(batch_size=32, num_workers=2)
    
    # Train (reduced epochs for CPU)
    trainer.train(train_loader, test_loader, epochs=10, lr=0.0001)
    
    # Load best model
    model.load_state_dict(torch.load('models/efficientnet_best.pth'))
    trainer.model = model
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    
    # Visualizations
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(results)
    trainer.print_classification_report(results)
    
    # Save results
    with open('results/efficientnet_results.json', 'w') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        }, f, indent=4)
    
    print("\n" + "=" * 70)
    print("✅ EFFICIENTNET TRAINING COMPLETE!")
    print("=" * 70)
    
    return trainer, results

if __name__ == "__main__":
    if not EFFICIENTNET_AVAILABLE:
        print("\n" + "=" * 70)
        print("ERROR: EfficientNet library not installed!")
        print("=" * 70)
        print("\nPlease install it with:")
        print("   pip install efficientnet-pytorch")
        print("\nThen run this script again.")
        sys.exit(1)
    
    efficientnet_trainer, results = train_efficientnet_pipeline()
