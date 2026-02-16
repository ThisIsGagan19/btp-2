"""
Dataset Balancing Script - Priority 3 Upgrade
Creates balanced dataset by oversampling genuine QR codes with augmentation

Current: 500 genuine (12.5%) vs 3,500 fake (87.5%)  
Target:  3,000 genuine (46%) vs 3,500 fake (54%) - nearly balanced!

Strategy:
1. Keep all 500 original genuine QR codes
2. Generate 2,500 augmented versions (5× augmentation per original)
3. Keep all 3,500 fake QR codes
4. Result: 6,500 total images with 46%/54% split
"""

import cv2
import numpy as np
from pathlib import Path
import albumentations as A
from tqdm import tqdm
import shutil
import random

print("="*80)
print("DATASET BALANCING - OVERSAMPLING GENUINE QR CODES")
print("="*80)

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

# Define augmentation pipeline (stronger than training augmentation)
augmentor = A.Compose([
    # Geometric transformations
    A.Rotate(limit=15, p=0.7, border_mode=cv2.BORDER_CONSTANT, value=255),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5, 
                       border_mode=cv2.BORDER_CONSTANT, value=255),
    
    # Noise and blur
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.4),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.MotionBlur(blur_limit=5, p=0.2),
    
    # Brightness and contrast
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    
    # Quality degradation
    A.ImageCompression(quality_lower=60, quality_upper=90, p=0.3),
    
    # Perspective and distortion
    A.Perspective(scale=(0.02, 0.05), p=0.3),
])

# Paths
raw_genuine_dir = Path('dataset/raw/genuine')
raw_fake_dir = Path('dataset/raw/tampered')
balanced_dir = Path('dataset/balanced')

# Create balanced dataset directories
(balanced_dir / 'genuine').mkdir(parents=True, exist_ok=True)
(balanced_dir / 'fake').mkdir(parents=True, exist_ok=True)

# Get all genuine QR codes
genuine_images = sorted(list(raw_genuine_dir.glob('*.png')))
print(f"\n📊 Original Dataset:")
print(f"  Genuine: {len(genuine_images)} (12.5%)")
print(f"  Fake: 3,500 (87.5%)")
print(f"  Total: 4,000")

# Copy original genuine images
print(f"\n1️⃣ Copying {len(genuine_images)} original genuine QR codes...")
for img_path in tqdm(genuine_images, desc="Copying originals"):
    shutil.copy(img_path, balanced_dir / 'genuine' / img_path.name)

# Generate augmented genuine samples
num_augmented_per_image = 5  # 5 augmented versions per original
total_to_generate = len(genuine_images) * num_augmented_per_image

print(f"\n2️⃣ Generating {total_to_generate} augmented genuine QR codes...")
print(f"   Strategy: {num_augmented_per_image} augmented versions per original image")

generated_count = 0
for img_path in tqdm(genuine_images, desc="Augmenting"):
    # Read original image
    image = cv2.imread(str(img_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Generate multiple augmented versions
    for aug_idx in range(num_augmented_per_image):
        # Apply augmentation
        augmented = augmentor(image=image)['image']
        
        # Save augmented image
        aug_filename = f"{img_path.stem}_aug{aug_idx+1}.png"
        aug_path = balanced_dir / 'genuine' / aug_filename
        
        # Convert back to BGR for saving
        augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(aug_path), augmented_bgr)
        generated_count += 1

print(f"✅ Generated {generated_count} augmented images")

# Copy all fake images
print(f"\n3️⃣ Copying all fake QR codes...")
fake_images = list(raw_fake_dir.glob('*.png'))
for img_path in tqdm(fake_images, desc="Copying fakes"):
    shutil.copy(img_path, balanced_dir / 'fake' / img_path.name)

# Final statistics
total_genuine = len(list((balanced_dir / 'genuine').glob('*.png')))
total_fake = len(list((balanced_dir / 'fake').glob('*.png')))
total = total_genuine + total_fake

genuine_pct = (total_genuine / total) * 100
fake_pct = (total_fake / total) * 100

print("\n" + "="*80)
print("✅ BALANCED DATASET CREATED!")
print("="*80)
print(f"\n📊 New Balanced Dataset:")
print(f"  Genuine: {total_genuine:,} ({genuine_pct:.1f}%)")
print(f"  Fake:    {total_fake:,} ({fake_pct:.1f}%)")
print(f"  Total:   {total:,}")
print(f"\n📈 Improvement:")
print(f"  Genuine: 500 → {total_genuine} (+{total_genuine - 500:,} samples)")
print(f"  Balance: 12.5% → {genuine_pct:.1f}% genuine")
print(f"  Ratio:   1:7 → 1:{total_fake/total_genuine:.2f}")
print("="*80)
print(f"\n💾 Saved to: {balanced_dir}/")
print("\nNext Steps:")
print("1. Split balanced dataset (train/test/val)")
print("2. Train models with balanced data + class weights")
print("3. Compare with original results")
