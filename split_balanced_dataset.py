"""
Split Balanced Dataset into Train/Test/Val
70% train, 20% test, 10% validation
"""

import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

print("="*80)
print("SPLITTING BALANCED DATASET")
print("="*80)

# Set random seed
random.seed(42)

# Paths
balanced_dir = Path('dataset/balanced')
split_dir = Path('dataset/balanced_split')

# Create split directories
for split in ['train', 'test', 'validation']:
    (split_dir / split / 'genuine').mkdir(parents=True, exist_ok=True)
    (split_dir / split / 'fake').mkdir(parents=True, exist_ok=True)

# Get all images
genuine_images = list((balanced_dir / 'genuine').glob('*.png'))
fake_images = list((balanced_dir / 'fake').glob('*.png'))

print(f"\n📊 Total Images:")
print(f"  Genuine: {len(genuine_images):,}")
print(f"  Fake:    {len(fake_images):,}")
print(f"  Total:   {len(genuine_images) + len(fake_images):,}")

# Split genuine images
genuine_train, genuine_temp = train_test_split(genuine_images, test_size=0.3, random_state=42)
genuine_test, genuine_val = train_test_split(genuine_temp, test_size=0.33, random_state=42)  # 0.33 * 0.3 ≈ 0.1

# Split fake images
fake_train, fake_temp = train_test_split(fake_images, test_size=0.3, random_state=42)
fake_test, fake_val = train_test_split(fake_temp, test_size=0.33, random_state=42)

splits = {
    'train': (genuine_train, fake_train),
    'test': (genuine_test, fake_test),
    'validation': (genuine_val, fake_val)
}

# Copy files to splits
for split_name, (gen_imgs, fake_imgs) in splits.items():
    print(f"\n{split_name.upper()}:")
    print(f"  Genuine: {len(gen_imgs):,}")
    print(f"  Fake:    {len(fake_imgs):,}")
    print(f"  Total:   {len(gen_imgs) + len(fake_imgs):,}")
    print(f"  Balance: {len(gen_imgs)/(len(gen_imgs)+len(fake_imgs))*100:.1f}% genuine")
    
    # Copy genuine
    for img in gen_imgs:
        shutil.copy(img, split_dir / split_name / 'genuine' / img.name)
    
    # Copy fake
    for img in fake_imgs:
        shutil.copy(img, split_dir / split_name / 'fake' / img.name)

print("\n" + "="*80)
print("✅ BALANCED DATASET SPLIT COMPLETE!")
print("="*80)
print(f"\n💾 Saved to: {split_dir}/")
print("\nDirectory structure:")
print(f"  {split_dir}/train/genuine/")
print(f"  {split_dir}/train/fake/")
print(f"  {split_dir}/test/genuine/")
print(f"  {split_dir}/test/fake/")
print(f"  {split_dir}/validation/genuine/")
print(f"  {split_dir}/validation/fake/")
