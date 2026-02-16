"""
QR Shield AI - Data Augmentation
Advanced data augmentation for QR codes using Albumentations
"""

import albumentations as A
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

class QRAugmenter:
    """Advanced data augmentation for QR codes"""
    
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
        # Define augmentation pipeline
        self.transform = A.Compose([
            # Geometric transformations
            A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT, value=255),
            A.ShiftScaleRotate(
                shift_limit=0.1, 
                scale_limit=0.1, 
                rotate_limit=10, 
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT,
                value=255
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            
            # Optical distortions
            A.OpticalDistortion(distort_limit=0.2, shift_limit=0.2, p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
            
            # Image quality augmentations
            A.GaussianBlur(blur_limit=(3, 5), p=0.3),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.2),
            
            # Brightness/Contrast
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.CLAHE(clip_limit=4.0, p=0.3),
            
            # Compression artifacts
            A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
            
            # Resize to target
            A.Resize(height=self.target_size[0], width=self.target_size[1]),
        ])
    
    def augment_single_image(self, img_path, num_augmented=5):
        """
        Create multiple augmented versions of a single image
        
        Args:
            img_path: Path to original image
            num_augmented: Number of augmented versions to create
        
        Returns:
            List of augmented images
        """
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        augmented_images = []
        
        for _ in range(num_augmented):
            augmented = self.transform(image=img)
            augmented_images.append(augmented['image'])
        
        return augmented_images
    
    def augment_dataset(self, input_dir, output_dir, augmentations_per_image=5):
        """
        Augment entire dataset
        
        Args:
            input_dir: Directory with original images
            output_dir: Directory to save augmented images
            augmentations_per_image: How many augmented versions per image
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        image_files = list(input_path.glob('*.png'))
        
        print(f"  Augmenting {len(image_files)} images...")
        print(f"  Creating {augmentations_per_image} augmented versions per image")
        
        total_created = 0
        
        for img_file in tqdm(image_files, desc="  Augmenting", leave=False):
            augmented_imgs = self.augment_single_image(img_file, augmentations_per_image)
            
            for idx, aug_img in enumerate(augmented_imgs):
                output_file = output_path / f"{img_file.stem}_aug{idx}.png"
                aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_file), aug_img_bgr)
                total_created += 1
        
        print(f"  ✅ Created {total_created} augmented images")
        return total_created
    
    def balance_dataset_with_augmentation(self, base_path='dataset/processed/train'):
        """
        Balance dataset by augmenting the minority class
        """
        print("=" * 70)
        print("⚖️ BALANCING DATASET WITH AUGMENTATION")
        print("=" * 70)
        
        genuine_path = Path(base_path) / 'genuine'
        fake_path = Path(base_path) / 'fake'
        
        num_genuine = len(list(genuine_path.glob('*.png')))
        num_fake = len(list(fake_path.glob('*.png')))
        
        print(f"\nCurrent distribution:")
        print(f"  - Genuine: {num_genuine}")
        print(f"  - Fake: {num_fake}")
        print(f"  - Ratio: 1:{num_fake/num_genuine:.1f}")
        print()
        
        if num_genuine < num_fake:
            print("⚖️ Augmenting 'genuine' class to balance dataset...")
            print()
            augmentations_needed = (num_fake - num_genuine) // num_genuine + 1
            augmentations_needed = min(augmentations_needed, 5)  # Cap at 5 to avoid too many
            self.augment_dataset(genuine_path, genuine_path, augmentations_needed)
        elif num_fake < num_genuine:
            print("⚖️ Augmenting 'fake' class to balance dataset...")
            print()
            augmentations_needed = (num_genuine - num_fake) // num_fake + 1
            augmentations_needed = min(augmentations_needed, 5)
            self.augment_dataset(fake_path, fake_path, augmentations_needed)
        else:
            print("✅ Dataset already balanced!")
            return
        
        # Recount
        num_genuine_after = len(list(genuine_path.glob('*.png')))
        num_fake_after = len(list(fake_path.glob('*.png')))
        
        print()
        print("=" * 70)
        print("Final distribution:")
        print(f"  - Genuine: {num_genuine_after} (+{num_genuine_after - num_genuine})")
        print(f"  - Fake: {num_fake_after} (+{num_fake_after - num_fake})")
        print(f"  - Ratio: 1:{num_fake_after/num_genuine_after:.1f}")
        print("=" * 70)

# Run augmentation
if __name__ == "__main__":
    print("Starting data augmentation pipeline...")
    print()
    
    augmenter = QRAugmenter()
    
    # Balance the training dataset
    augmenter.balance_dataset_with_augmentation('dataset/processed/train')
    
    print("\n✅ Augmentation complete!")
