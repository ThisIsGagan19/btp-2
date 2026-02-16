"""
QR Shield AI - Dataset Splitter
Splits the dataset into train/test/validation sets
"""

import shutil
import random
from pathlib import Path

def split_dataset(source_genuine='dataset/raw/genuine', 
                  source_tampered='dataset/raw/tampered',
                  train_ratio=0.7,
                  test_ratio=0.2,
                  val_ratio=0.1):
    """
    Split dataset into train/test/validation sets
    
    Args:
        source_genuine: Path to genuine QR codes
        source_tampered: Path to tampered QR codes
        train_ratio: Ratio for training set (default: 0.7)
        test_ratio: Ratio for testing set (default: 0.2)
        val_ratio: Ratio for validation set (default: 0.1)
    """
    
    print("=" * 60)
    print("QR Shield AI - Dataset Splitter")
    print("=" * 60)
    
    # Get all images
    genuine_images = sorted(list(Path(source_genuine).glob('*.png')))
    tampered_images = sorted(list(Path(source_tampered).glob('*.png')))
    
    if len(genuine_images) == 0:
        print(f"❌ No genuine images found in {source_genuine}")
        return
    
    if len(tampered_images) == 0:
        print(f"❌ No tampered images found in {source_tampered}")
        return
    
    print(f"Found {len(genuine_images)} genuine QR codes")
    print(f"Found {len(tampered_images)} tampered QR codes")
    print()
    print(f"Split ratios: Train={train_ratio}, Test={test_ratio}, Val={val_ratio}")
    print()
    
    # Shuffle for randomization
    random.seed(42)  # For reproducibility
    random.shuffle(genuine_images)
    random.shuffle(tampered_images)
    
    # Calculate split indices
    def get_splits(total):
        train_end = int(total * train_ratio)
        test_end = train_end + int(total * test_ratio)
        return train_end, test_end
    
    gen_train, gen_test = get_splits(len(genuine_images))
    tam_train, tam_test = get_splits(len(tampered_images))
    
    # Copy files to appropriate folders
    def copy_files(files, start_idx, end_idx, dest_folder, label):
        Path(dest_folder).mkdir(parents=True, exist_ok=True)
        count = 0
        for idx in range(start_idx, min(end_idx, len(files))):
            shutil.copy(files[idx], dest_folder)
            count += 1
        print(f"✅ Copied {count} {label} images to {dest_folder}")
        return count
    
    # Split genuine images
    print("Splitting genuine QR codes...")
    gen_train_count = copy_files(genuine_images, 0, gen_train, 
                                 'dataset/processed/train/genuine', 'genuine')
    gen_test_count = copy_files(genuine_images, gen_train, gen_test, 
                                'dataset/processed/test/genuine', 'genuine')
    gen_val_count = copy_files(genuine_images, gen_test, len(genuine_images), 
                               'dataset/processed/validation/genuine', 'genuine')
    
    print()
    
    # Split tampered images
    print("Splitting tampered QR codes...")
    tam_train_count = copy_files(tampered_images, 0, tam_train, 
                                 'dataset/processed/train/fake', 'tampered')
    tam_test_count = copy_files(tampered_images, tam_train, tam_test, 
                                'dataset/processed/test/fake', 'tampered')
    tam_val_count = copy_files(tampered_images, tam_test, len(tampered_images), 
                               'dataset/processed/validation/fake', 'tampered')
    
    # Summary
    print("\n" + "=" * 60)
    print("Dataset Split Complete!")
    print("=" * 60)
    print(f"Training Set:   {gen_train_count + tam_train_count} images")
    print(f"  - Genuine:    {gen_train_count}")
    print(f"  - Fake:       {tam_train_count}")
    print()
    print(f"Testing Set:    {gen_test_count + tam_test_count} images")
    print(f"  - Genuine:    {gen_test_count}")
    print(f"  - Fake:       {tam_test_count}")
    print()
    print(f"Validation Set: {gen_val_count + tam_val_count} images")
    print(f"  - Genuine:    {gen_val_count}")
    print(f"  - Fake:       {tam_val_count}")
    print()
    print(f"Total Images:   {len(genuine_images) + len(tampered_images)}")
    print("=" * 60)
    
    # Class balance check
    total_genuine = gen_train_count + gen_test_count + gen_val_count
    total_fake = tam_train_count + tam_test_count + tam_val_count
    ratio = total_fake / total_genuine if total_genuine > 0 else 0
    
    print(f"\nClass Balance: 1:{ratio:.1f} (Genuine:Fake)")
    if ratio > 2:
        print("⚠️  Warning: Dataset is imbalanced. Consider balancing classes.")
    print()

def main():
    """Main execution function"""
    split_dataset()

if __name__ == "__main__":
    main()
