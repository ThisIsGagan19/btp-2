"""
QR Shield AI - Sample Image Generator
Creates a visual comparison grid showing genuine vs tampered QR codes
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

def create_sample_grid():
    """Create a grid showing sample QR codes"""
    
    # Get sample images
    genuine_dir = Path('dataset/raw/genuine')
    tampered_dir = Path('dataset/raw/tampered')
    
    genuine_samples = sorted(list(genuine_dir.glob('*.png')))[:3]
    
    if len(genuine_samples) == 0:
        print("❌ No genuine images found!")
        return
    
    # Create output image
    cell_size = 300
    cols = 4  # 1 genuine + 3 tampered versions
    rows = 3  # 3 different QR codes
    
    output = Image.new('RGB', (cell_size * cols, cell_size * rows), 'white')
    draw = ImageDraw.Draw(output)
    
    # Try to use a font
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc', 20)
    except:
        font = ImageFont.load_default()
    
    labels = ['Original', 'Blurred', 'Noisy', 'Rotated']
    
    for row, genuine_path in enumerate(genuine_samples):
        # Get the corresponding tampered versions
        base_idx = int(genuine_path.stem.split('_')[-1])
        tampered_variants = [
            f'tampered_{base_idx:04d}_blur.png',
            f'tampered_{base_idx:04d}_noise.png',
            f'tampered_{base_idx:04d}_rotated.png'
        ]
        
        # Add original
        img = Image.open(genuine_path).convert('RGB')
        img = img.resize((cell_size, cell_size), Image.Resampling.LANCZOS)
        output.paste(img, (0, row * cell_size))
        
        # Add label
        if row == 0:
            draw.text((10, 10), labels[0], fill='red', font=font)
        
        # Add tampered versions
        for col, tampered_name in enumerate(tampered_variants, 1):
            tampered_path = tampered_dir / tampered_name
            if tampered_path.exists():
                img = Image.open(tampered_path).convert('RGB')
                img = img.resize((cell_size, cell_size), Image.Resampling.LANCZOS)
                output.paste(img, (col * cell_size, row * cell_size))
                
                # Add label
                if row == 0:
                    draw.text((col * cell_size + 10, 10), labels[col], fill='red', font=font)
    
    # Save the grid
    output_path = 'results/sample_comparison.png'
    output.save(output_path)
    print(f"✅ Sample comparison grid saved to: {output_path}")
    print(f"   Grid size: {cols}x{rows} = {cols*rows} images")
    print(f"   Shows: Original vs Blur vs Noise vs Rotation")

if __name__ == "__main__":
    create_sample_grid()
