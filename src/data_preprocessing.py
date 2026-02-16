"""
QR Shield AI - Data Preprocessing
Preprocess QR code images for model training
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

class QRPreprocessor:
    """Preprocess QR code images for model training"""
    
    def __init__(self, target_size=(224, 224), color_mode='rgb'):
        """
        Args:
            target_size: Tuple (height, width) for resizing
            color_mode: 'rgb' or 'grayscale'
        """
        self.target_size = target_size
        self.color_mode = color_mode
    
    def preprocess_single_image(self, img_path):
        """
        Preprocess a single image
        
        Steps:
        1. Load image
        2. Convert color space
        3. Resize to target size
        4. Normalize pixel values [0, 1]
        """
        # Load image
        img = cv2.imread(str(img_path))
        
        if img is None:
            return None
        
        # Convert color space
        if self.color_mode == 'grayscale':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:  # RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        return img
    
    def preprocess_directory(self, input_dir, output_dir):
        """Preprocess all images in a directory"""
        
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_files = list(input_path.glob('*.png'))
        
        if len(image_files) == 0:
            print(f"⚠️ No images found in {input_dir}")
            return 0
        
        print(f"  Processing {len(image_files)} images from {input_dir}...")
        
        processed_count = 0
        
        for img_file in tqdm(image_files, desc="  Preprocessing", leave=False):
            img = self.preprocess_single_image(img_file)
            
            if img is not None:
                # Save as .npy for faster loading during training
                output_file = output_path / f"{img_file.stem}.npy"
                np.save(output_file, img)
                processed_count += 1
        
        print(f"  ✅ Processed {processed_count}/{len(image_files)} images")
        return processed_count
    
    def preprocess_full_dataset(self, base_path='dataset/processed'):
        """Preprocess entire dataset (train/test/validation)"""
        
        print("=" * 70)
        print("🔄 PREPROCESSING DATASET")
        print("=" * 70)
        print(f"Target size: {self.target_size}")
        print(f"Color mode: {self.color_mode}")
        print()
        
        splits = ['train', 'test', 'validation']
        classes = ['genuine', 'fake']
        
        total_processed = 0
        
        for split in splits:
            for cls in classes:
                input_dir = Path(base_path) / split / cls
                output_dir = Path(base_path) / f"{split}_preprocessed" / cls
                
                if input_dir.exists():
                    print(f"📁 Processing: {split}/{cls}")
                    count = self.preprocess_directory(input_dir, output_dir)
                    total_processed += count
                    print()
        
        print("=" * 70)
        print(f"✅ Total preprocessed images: {total_processed}")
        print("=" * 70)
        return total_processed

# Run preprocessing
if __name__ == "__main__":
    print("Starting preprocessing pipeline...")
    print()
    
    # NumPy preprocessing (compatible with both PyTorch and TensorFlow)
    preprocessor = QRPreprocessor(target_size=(224, 224), color_mode='rgb')
    preprocessor.preprocess_full_dataset()
    
    print("\n✅ Preprocessing complete!")
    print("📁 Preprocessed files saved as .npy format for fast loading")
