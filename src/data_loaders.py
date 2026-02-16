"""
QR Shield AI - Data Loaders
Create efficient data loaders for training
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import cv2
from sklearn.model_selection import train_test_split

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
            # Return a zero tensor if image fails to load
            img = np.zeros((*self.target_size, 3), dtype=np.float32)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
        
        # Apply transforms if any
        if self.transform:
            img = self.transform(img)
        
        # Convert to tensor [C, H, W]
        img = torch.from_numpy(img).permute(2, 0, 1)
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return img, label

def create_dataloaders(data_dir='dataset/processed/train', 
                       batch_size=32, 
                       val_split=0.2,
                       num_workers=4):
    """
    Create PyTorch DataLoaders for training and validation
    """
    
    genuine_path = Path(data_dir) / 'genuine'
    fake_path = Path(data_dir) / 'fake'
    
    # Get all image paths
    genuine_images = list(genuine_path.glob('*.png'))
    fake_images = list(fake_path.glob('*.png'))
    
    print(f"Found {len(genuine_images)} genuine images")
    print(f"Found {len(fake_images)} fake images")
    
    # Create labels (0 = genuine, 1 = fake)
    genuine_labels = [0] * len(genuine_images)
    fake_labels = [1] * len(fake_images)
    
    # Combine
    all_images = genuine_images + fake_images
    all_labels = genuine_labels + fake_labels
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(
        all_images, all_labels, 
        test_size=val_split, 
        random_state=42,
        stratify=all_labels
    )
    
    # Create datasets
    train_dataset = QRCodeDataset(X_train, y_train)
    val_dataset = QRCodeDataset(X_val, y_val)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"\n✅ DataLoaders created:")
    print(f"   - Training samples: {len(train_dataset)}")
    print(f"   - Validation samples: {len(val_dataset)}")
    print(f"   - Batch size: {batch_size}")
    print(f"   - Training batches: {len(train_loader)}")
    print(f"   - Validation batches: {len(val_loader)}")
    
    return train_loader, val_loader

# Test the dataloaders
if __name__ == "__main__":
    print("=" * 70)
    print("🔄 CREATING DATA LOADERS")
    print("=" * 70)
    print()
    
    try:
        train_loader, val_loader = create_dataloaders(
            data_dir='dataset/processed/train',
            batch_size=32,
            val_split=0.2,
            num_workers=2  # Use fewer workers for testing
        )
        
        # Test by loading one batch
        print("\n📦 Testing data loading...")
        images, labels = next(iter(train_loader))
        
        print(f"\nSample batch:")
        print(f"   - Images shape: {images.shape}")
        print(f"   - Labels shape: {labels.shape}")
        print(f"   - Image range: [{images.min():.3f}, {images.max():.3f}]")
        print(f"   - Unique labels: {torch.unique(labels).tolist()}")
        
        print("\n" + "=" * 70)
        print("✅ Data loaders working correctly!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error creating data loaders: {e}")
        print("\nMake sure the dataset has been generated and split correctly.")
