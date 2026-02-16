"""
QR Shield AI - Dataset Statistics
Generates comprehensive statistics about the dataset
"""

import os
from pathlib import Path
import json

def count_images(directory):
    """Count PNG images in a directory"""
    return len(list(Path(directory).glob('*.png')))

def generate_statistics():
    """Generate comprehensive dataset statistics"""
    
    print("=" * 70)
    print("QR Shield AI - Dataset Statistics Report")
    print("=" * 70)
    print()
    
    stats = {}
    
    # Raw dataset
    print("📁 RAW DATASET")
    print("-" * 70)
    genuine_raw = count_images('dataset/raw/genuine')
    tampered_raw = count_images('dataset/raw/tampered')
    print(f"  Genuine QR codes:  {genuine_raw:>5}")
    print(f"  Tampered QR codes: {tampered_raw:>5}")
    print(f"  Total raw images:  {genuine_raw + tampered_raw:>5}")
    print()
    
    stats['raw'] = {
        'genuine': genuine_raw,
        'tampered': tampered_raw,
        'total': genuine_raw + tampered_raw
    }
    
    # Processed dataset
    print("📊 PROCESSED DATASET")
    print("-" * 70)
    
    # Training set
    train_genuine = count_images('dataset/processed/train/genuine')
    train_fake = count_images('dataset/processed/train/fake')
    train_total = train_genuine + train_fake
    
    print(f"  Training Set:      {train_total:>5} images")
    print(f"    - Genuine:       {train_genuine:>5}")
    print(f"    - Fake:          {train_fake:>5}")
    print()
    
    # Testing set
    test_genuine = count_images('dataset/processed/test/genuine')
    test_fake = count_images('dataset/processed/test/fake')
    test_total = test_genuine + test_fake
    
    print(f"  Testing Set:       {test_total:>5} images")
    print(f"    - Genuine:       {test_genuine:>5}")
    print(f"    - Fake:          {test_fake:>5}")
    print()
    
    # Validation set
    val_genuine = count_images('dataset/processed/validation/genuine')
    val_fake = count_images('dataset/processed/validation/fake')
    val_total = val_genuine + val_fake
    
    print(f"  Validation Set:    {val_total:>5} images")
    print(f"    - Genuine:       {val_genuine:>5}")
    print(f"    - Fake:          {val_fake:>5}")
    print()
    
    total_processed = train_total + test_total + val_total
    print(f"  Total processed:   {total_processed:>5} images")
    print()
    
    stats['processed'] = {
        'train': {'genuine': train_genuine, 'fake': train_fake, 'total': train_total},
        'test': {'genuine': test_genuine, 'fake': test_fake, 'total': test_total},
        'validation': {'genuine': val_genuine, 'fake': val_fake, 'total': val_total},
        'total': total_processed
    }
    
    # Split ratios
    print("📈 DATASET SPLIT RATIOS")
    print("-" * 70)
    if total_processed > 0:
        train_pct = (train_total / total_processed) * 100
        test_pct = (test_total / total_processed) * 100
        val_pct = (val_total / total_processed) * 100
        
        print(f"  Training:   {train_pct:>5.1f}%")
        print(f"  Testing:    {test_pct:>5.1f}%")
        print(f"  Validation: {val_pct:>5.1f}%")
        print()
        
        stats['ratios'] = {
            'train': round(train_pct, 1),
            'test': round(test_pct, 1),
            'validation': round(val_pct, 1)
        }
    
    # Class balance
    print("⚖️  CLASS BALANCE")
    print("-" * 70)
    total_genuine = train_genuine + test_genuine + val_genuine
    total_fake = train_fake + test_fake + val_fake
    
    if total_genuine > 0:
        ratio = total_fake / total_genuine
        print(f"  Genuine:  {total_genuine:>5} ({(total_genuine/(total_genuine+total_fake)*100):.1f}%)")
        print(f"  Fake:     {total_fake:>5} ({(total_fake/(total_genuine+total_fake)*100):.1f}%)")
        print(f"  Ratio:    1:{ratio:.1f} (Genuine:Fake)")
        
        stats['balance'] = {
            'genuine': total_genuine,
            'fake': total_fake,
            'ratio': round(ratio, 1)
        }
        
        if ratio > 2:
            print("\n  ⚠️  Warning: Dataset is imbalanced!")
            print("  Consider using class weights or data augmentation for genuine class.")
        else:
            print("\n  ✅ Dataset balance is acceptable.")
    
    print()
    
    # Tampering techniques
    print("🔧 TAMPERING TECHNIQUES APPLIED")
    print("-" * 70)
    techniques = [
        "1. Blur - Low-quality printing simulation",
        "2. Noise - Salt-and-pepper noise addition",
        "3. Rotation - Camera angle simulation",
        "4. Contrast - Poor lighting simulation",
        "5. Overlay - Sticker overlay attack",
        "6. Compression - JPEG compression artifacts",
        "7. Warp - Perspective transformation"
    ]
    for technique in techniques:
        print(f"  {technique}")
    print()
    
    # Expected vs Actual
    expected_tampered = genuine_raw * 7
    print("📋 GENERATION SUMMARY")
    print("-" * 70)
    print(f"  Expected tampered images: {expected_tampered}")
    print(f"  Actual tampered images:   {tampered_raw}")
    if expected_tampered == tampered_raw:
        print("  ✅ All tampering techniques applied successfully!")
    else:
        print(f"  ⚠️  Missing: {expected_tampered - tampered_raw} images")
    print()
    
    print("=" * 70)
    print("✅ Dataset statistics generated successfully!")
    print("=" * 70)
    
    # Save stats to JSON
    with open('results/dataset_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\n📝 Statistics saved to: results/dataset_stats.json")

if __name__ == "__main__":
    generate_statistics()
