"""
QR Shield AI - Basic CNN Baseline
Convolutional Neural Network baseline for QR code classification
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

class QRCodeDataset(Dataset):
    """PyTorch Dataset for QR codes"""
    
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
            img = np.zeros((*self.target_size, 3), dtype=np.float32)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)
            img = img.astype(np.float32) / 255.0
        
        # Convert to tensor [C, H, W]
        img = torch.from_numpy(img).permute(2, 0, 1)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label

class BasicCNN(nn.Module):
    """
    Basic CNN architecture for QR code classification
    
    Architecture:
    - 3 Convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPool)
    - Global Average Pooling
    - Fully connected layers
    - Binary classification output
    """
    
    def __init__(self, num_classes=2, dropout_rate=0.5):
        super(BasicCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, num_classes)
    
    def forward(self, x):
        # Block 1
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        
        # Block 2
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        
        # Block 3
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        
        # Global pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        
        return x

class CNNTrainer:
    """CNN training and evaluation pipeline"""
    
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
    
    def prepare_dataloaders(self, base_path='dataset/processed', 
                           batch_size=32, num_workers=2):
        """
        Prepare training and validation dataloaders
        """
        print("\n📊 Preparing dataloaders...")
        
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
        
        # Create datasets
        train_dataset = QRCodeDataset(train_images, train_labels)
        test_dataset = QRCodeDataset(test_images, test_labels)
        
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
        print(f"   - Batch size: {batch_size}")
        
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
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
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
    
    def train(self, train_loader, val_loader, epochs=50, lr=0.001):
        """Complete training loop"""
        print(f"\n🚀 Starting training for {epochs} epochs...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        best_val_acc = 0.0
        patience = 10
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            
            # Validate
            val_loss, val_acc, val_preds, val_labels = self.validate(val_loader, criterion)
            
            # Update scheduler
            scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'models/cnn_baseline_best.pth')
                print(f"✅ New best model saved! (Val Acc: {val_acc:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⚠️ Early stopping triggered after {epoch+1} epochs")
                break
        
        print(f"\n✅ Training completed!")
        print(f"   Best validation accuracy: {best_val_acc:.4f}")
        
        # Save final history
        self.save_history()
    
    def evaluate(self, test_loader):
        """Evaluate model on test set"""
        print("\n📈 Evaluating model on test set...")
        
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
        
        print(f"\n✅ Test Results:")
        print(f"   - Accuracy:  {accuracy:.4f}")
        print(f"   - Precision: {precision:.4f}")
        print(f"   - Recall:    {recall:.4f}")
        print(f"   - F1-Score:  {f1:.4f}")
        
        return results
    
    def plot_training_history(self, save_path='results/cnn_training_history.png'):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to: {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, results, save_path='results/cnn_confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Reds',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title('CNN Confusion Matrix\nTest Accuracy: {:.2f}%'.format(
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
    
    def save_history(self, filepath='results/cnn_history.json'):
        """Save training history to JSON"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"✅ History saved to: {filepath}")

# Main training pipeline
def train_cnn_pipeline():
    """Complete CNN training pipeline"""
    print("=" * 70)
    print("BASIC CNN QR CODE CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    
    # Initialize model
    model = BasicCNN(num_classes=2, dropout_rate=0.5)
    
    # Create trainer
    trainer = CNNTrainer(model)
    
    # Prepare data
    train_loader, test_loader = trainer.prepare_dataloaders(
        batch_size=32,
        num_workers=2
    )
    
    # Train model
    trainer.train(
        train_loader,
        test_loader,
        epochs=50,
        lr=0.001
    )
    
    # Load best model
    model.load_state_dict(torch.load('models/cnn_baseline_best.pth'))
    trainer.model = model
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    
    # Generate visualizations
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(results)
    trainer.print_classification_report(results)
    
    print("\n" + "=" * 70)
    print("✅ CNN TRAINING COMPLETE!")
    print("=" * 70)
    
    return trainer, results

# Run if executed directly
if __name__ == "__main__":
    cnn_trainer, results = train_cnn_pipeline()
