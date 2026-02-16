"""
QR Shield AI - Vision Transformer (ViT) Implementation
State-of-the-art QR code classification using Vision Transformer
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import json
import numpy as np
import cv2
from torch.utils.data import Dataset, DataLoader

# Try to import transformers
try:
    from transformers import ViTForImageClassification, ViTImageProcessor
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️  Transformers library not found. Install with: pip install transformers accelerate")

class QRCodeDatasetViT(Dataset):
    """Dataset for Vision Transformer with HuggingFace processor"""
    
    def __init__(self, image_paths, labels, processor, target_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.processor = processor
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
        
        # Process with ViT processor
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs['pixel_values'].squeeze(0)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return pixel_values, label

class ViTQRClassifier:
    """Vision Transformer for QR classification"""
    
    def __init__(self, model_name='google/vit-base-patch16-224', num_classes=2, device='cuda'):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library not installed. Run: pip install transformers accelerate")
        
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        print(f"🔄 Loading Vision Transformer model: {model_name}...")
        
        try:
            # Load pre-trained ViT
            self.model = ViTForImageClassification.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
            self.model.to(self.device)
            
            # Load processor
            self.processor = ViTImageProcessor.from_pretrained(model_name)
            
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"⚠️  Could not load pretrained model: {e}")
            print("   Training may fail without pre-trained weights")
            raise
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        print(f"🖥️ Using device: {self.device}")
        print(f"📊 Model: {model_name}")
        print(f"📊 Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def prepare_dataloaders(self, base_path='dataset/processed', batch_size=16, num_workers=2):
        """Prepare ViT dataloaders"""
        print("\n📊 Preparing Vision Transformer dataloaders...")
        
        # Load data paths
        train_genuine = list(Path(f'{base_path}/train/genuine').glob('*.png'))
        train_fake = list(Path(f'{base_path}/train/fake').glob('*.png'))
        
        train_images = train_genuine + train_fake
        train_labels = [0] * len(train_genuine) + [1] * len(train_fake)
        
        test_genuine = list(Path(f'{base_path}/test/genuine').glob('*.png'))
        test_fake = list(Path(f'{base_path}/test/fake').glob('*.png'))
        
        test_images = test_genuine + test_fake
        test_labels = [0] * len(test_genuine) + [1] * len(test_fake)
        
        # Create datasets
        train_dataset = QRCodeDatasetViT(train_images, train_labels, self.processor)
        test_dataset = QRCodeDatasetViT(test_images, test_labels, self.processor)
        
        # Create loaders (smaller batch size for transformers)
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
        print(f"   - Batch size: {batch_size}")
        
        return train_loader, test_loader
    
    def train_epoch(self, train_loader, optimizer):
        """Train one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for pixel_values, labels in pbar:
            pixel_values = pixel_values.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            logits = outputs.logits
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.2f}%'})
        
        return running_loss / len(train_loader), correct / total
    
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for pixel_values, labels in tqdm(val_loader, desc='Validation', leave=False):
                pixel_values = pixel_values.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss
                logits = outputs.logits
                
                running_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return running_loss / len(val_loader), correct / total, all_preds, all_labels
    
    def train(self, train_loader, val_loader, epochs=10, lr=2e-5):
        """Complete training loop"""
        print(f"\n🚀 Starting Vision Transformer training for {epochs} epochs...")
        
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        best_val_acc = 0.0
        patience = 5
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("=" * 60)
            
            train_loss, train_acc = self.train_epoch(train_loader, optimizer)
            val_loss, val_acc, _, _ = self.validate(val_loader)
            
            scheduler.step()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.model.save_pretrained('models/vit_best')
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
        print("\n📈 Evaluating Vision Transformer...")
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for pixel_values, labels in tqdm(test_loader, desc='Testing'):
                pixel_values = pixel_values.to(self.device)
                
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs.logits
                _, predicted = torch.max(logits, 1)
                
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
        
        print(f"\n✅ Vision Transformer Test Results:")
        print(f"   - Accuracy:  {results['accuracy']:.4f}")
        print(f"   - Precision: {results['precision']:.4f}")
        print(f"   - Recall:    {results['recall']:.4f}")
        print(f"   - F1-Score:  {results['f1_score']:.4f}")
        
        return results
    
    def plot_training_history(self, save_path='results/vit_training_history.png'):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        axes[0].plot(self.history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(self.history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_title('Vision Transformer - Model Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        axes[1].plot(self.history['train_acc'], label='Train Accuracy', marker='o')
        axes[1].plot(self.history['val_acc'], label='Val Accuracy', marker='s')
        axes[1].set_title('Vision Transformer - Model Accuracy', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Training history saved to: {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, results, save_path='results/vit_confusion_matrix.png'):
        """Plot confusion matrix"""
        cm = confusion_matrix(results['true_labels'], results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Oranges',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title(f'Vision Transformer Confusion Matrix\nAccuracy: {results["accuracy"]*100:.2f}%',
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
    
    def save_history(self, filepath='results/vit_history.json'):
        """Save history"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"✅ History saved to: {filepath}")

def train_vit_pipeline():
    """Complete ViT training pipeline"""
    print("=" * 70)
    print("VISION TRANSFORMER (ViT) QR CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    
    classifier = ViTQRClassifier(
        model_name='google/vit-base-patch16-224',
        num_classes=2
    )
    
    train_loader, test_loader = classifier.prepare_dataloaders(batch_size=16, num_workers=2)
    
    # Train with reduced epochs for CPU
    classifier.train(train_loader, test_loader, epochs=10, lr=2e-5)
    
    # Load best model
    print("\n🔄 Loading best model for evaluation...")
    classifier.model = ViTForImageClassification.from_pretrained('models/vit_best')
    classifier.model.to(classifier.device)
    
    results = classifier.evaluate(test_loader)
    classifier.plot_training_history()
    classifier.plot_confusion_matrix(results)
    classifier.print_classification_report(results)
    
    # Save results
    with open('results/vit_results.json', 'w') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'precision': results['precision'],
            'recall': results['recall'],
            'f1_score': results['f1_score']
        }, f, indent=4)
    
    print("\n" + "=" * 70)
    print("✅ VISION TRANSFORMER TRAINING COMPLETE!")
    print("=" * 70)
    
    return classifier, results

if __name__ == "__main__":
    if not TRANSFORMERS_AVAILABLE:
        print("\n" + "=" * 70)
        print("ERROR: Transformers library not installed!")
        print("=" * 70)
        print("\nPlease install it with:")
        print("   pip install transformers accelerate")
        print("\nThen run this script again.")
        import sys
        sys.exit(1)
    
    vit_classifier, results = train_vit_pipeline()
