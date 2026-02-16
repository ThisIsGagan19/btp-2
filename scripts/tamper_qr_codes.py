"""
QR Shield AI - QR Code Tampering Script
Applies various tampering techniques to genuine QR codes to create fake dataset
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import os
from pathlib import Path

class QRTamperer:
    """Apply various tampering techniques to QR codes"""
    
    def __init__(self, input_dir='dataset/raw/genuine', output_dir='dataset/raw/tampered'):
        self.input_dir = input_dir
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def apply_blur(self, img_path, output_name):
        """Blur attack - simulates low-quality printing"""
        try:
            img = Image.open(img_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            blurred = img.filter(ImageFilter.GaussianBlur(radius=2))
            blurred.save(f'{self.output_dir}/{output_name}_blur.png')
            return True
        except Exception as e:
            print(f"❌ Blur failed for {output_name}: {e}")
            return False
    
    def apply_noise(self, img_path, output_name):
        """Add salt-and-pepper noise"""
        try:
            img = cv2.imread(img_path)
            noise = np.random.randint(0, 50, img.shape, dtype='uint8')
            noisy = cv2.add(img, noise)
            cv2.imwrite(f'{self.output_dir}/{output_name}_noise.png', noisy)
            return True
        except Exception as e:
            print(f"❌ Noise failed for {output_name}: {e}")
            return False
    
    def apply_rotation(self, img_path, output_name):
        """Slight rotation - simulates camera angle"""
        try:
            img = Image.open(img_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            rotated = img.rotate(5, expand=False, fillcolor='white')
            rotated.save(f'{self.output_dir}/{output_name}_rotated.png')
            return True
        except Exception as e:
            print(f"❌ Rotation failed for {output_name}: {e}")
            return False
    
    def apply_contrast_change(self, img_path, output_name):
        """Modify contrast - simulates poor lighting"""
        try:
            img = Image.open(img_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            enhancer = ImageEnhance.Contrast(img)
            contrasted = enhancer.enhance(0.5)  # Reduce contrast
            contrasted.save(f'{self.output_dir}/{output_name}_contrast.png')
            return True
        except Exception as e:
            print(f"❌ Contrast change failed for {output_name}: {e}")
            return False
    
    def apply_partial_overlay(self, img_path, output_name):
        """Simulate sticker overlay attack"""
        try:
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            
            # Create a white rectangle overlay
            overlay = img.copy()
            cv2.rectangle(overlay, (w//4, h//4), (3*w//4, 3*h//4), 
                         (255, 255, 255), -1)
            
            # Blend
            tampered = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
            cv2.imwrite(f'{self.output_dir}/{output_name}_overlay.png', tampered)
            return True
        except Exception as e:
            print(f"❌ Overlay failed for {output_name}: {e}")
            return False
    
    def apply_compression(self, img_path, output_name):
        """Heavy JPEG compression - degrades quality"""
        try:
            img = Image.open(img_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            # Save as JPEG with low quality, then convert back to PNG
            temp_path = f'{self.output_dir}/{output_name}_compressed_temp.jpg'
            img.save(temp_path, quality=20, optimize=True)
            compressed = Image.open(temp_path)
            compressed.save(f'{self.output_dir}/{output_name}_compressed.png')
            os.remove(temp_path)  # Clean up temp file
            return True
        except Exception as e:
            print(f"❌ Compression failed for {output_name}: {e}")
            return False
    
    def apply_perspective_warp(self, img_path, output_name):
        """Perspective transformation - simulates angled photo"""
        try:
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            
            # Define perspective transformation
            pts1 = np.float32([[0,0], [w,0], [0,h], [w,h]])
            pts2 = np.float32([[10,10], [w-10,5], [5,h-10], [w-5,h-5]])
            
            matrix = cv2.getPerspectiveTransform(pts1, pts2)
            warped = cv2.warpPerspective(img, matrix, (w, h), 
                                         borderValue=(255,255,255))
            cv2.imwrite(f'{self.output_dir}/{output_name}_warped.png', warped)
            return True
        except Exception as e:
            print(f"❌ Warp failed for {output_name}: {e}")
            return False
    
    def process_all(self):
        """Apply all tampering techniques to all genuine QR codes"""
        genuine_images = sorted(list(Path(self.input_dir).glob('*.png')))
        
        if len(genuine_images) == 0:
            print(f"❌ No images found in {self.input_dir}")
            print("Please run generate_genuine_qr.py first!")
            return
        
        print("=" * 60)
        print("QR Code Tampering Process")
        print("=" * 60)
        print(f"Input: {self.input_dir}/")
        print(f"Output: {self.output_dir}/")
        print(f"Found: {len(genuine_images)} genuine QR codes")
        print("\nApplying 7 tampering techniques per image...")
        print()
        
        total_success = 0
        total_failed = 0
        
        for idx, img_path in enumerate(genuine_images):
            base_name = f"tampered_{idx:04d}"
            
            # Apply all techniques
            techniques = [
                ('Blur', self.apply_blur),
                ('Noise', self.apply_noise),
                ('Rotation', self.apply_rotation),
                ('Contrast', self.apply_contrast_change),
                ('Overlay', self.apply_partial_overlay),
                ('Compression', self.apply_compression),
                ('Warp', self.apply_perspective_warp)
            ]
            
            success_count = 0
            for technique_name, technique_func in techniques:
                if technique_func(str(img_path), base_name):
                    success_count += 1
                    total_success += 1
                else:
                    total_failed += 1
            
            if (idx + 1) % 50 == 0:
                print(f"✅ Processed {idx + 1}/{len(genuine_images)} images")
        
        expected_total = len(genuine_images) * 7
        print("\n" + "=" * 60)
        print("Tampering Complete!")
        print("=" * 60)
        print(f"Original images: {len(genuine_images)}")
        print(f"Tampered images created: {total_success}/{expected_total}")
        if total_failed > 0:
            print(f"⚠️  Failed: {total_failed}")
        print(f"📁 Location: {self.output_dir}/")
        print("=" * 60)

def main():
    """Main execution function"""
    # Check if required libraries are installed
    try:
        import cv2
        from PIL import Image
    except ImportError as e:
        print("❌ Error: Required libraries not found!")
        print("Please install them using: pip install opencv-python pillow numpy")
        return
    
    # Run tampering process
    tamperer = QRTamperer()
    tamperer.process_all()

if __name__ == "__main__":
    main()
