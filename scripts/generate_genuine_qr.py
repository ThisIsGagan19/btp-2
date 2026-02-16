"""
QR Shield AI - Genuine QR Code Generator
Generates authentic UPI QR codes for dataset
"""

import qrcode
import os
from pathlib import Path
import random

class GenuineQRGenerator:
    """Generate genuine UPI QR codes"""
    
    def __init__(self, output_dir='dataset/raw/genuine'):
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # UPI provider suffixes
        self.providers = ['@paytm', '@ybl', '@oksbi', '@axisbank', '@icici', '@hdfcbank']
        
        # Merchant name variations
        self.merchant_names = [
            'Shop', 'Store', 'Market', 'Mart', 'Outlet', 'Bazaar',
            'Restaurant', 'Cafe', 'Hotel', 'Parlour', 'Services',
            'Electronics', 'Pharmacy', 'Grocery', 'Fashion', 'Books'
        ]
        
        # Transaction note variations
        self.transaction_notes = [
            'Payment', 'Purchase', 'Transaction', 'Bill Payment',
            'Service Charge', 'Order Payment', 'Invoice Payment'
        ]
    
    def generate_upi_string(self, index):
        """Generate a realistic UPI payment string"""
        # Random merchant ID
        merchant_id = f"merchant{index:04d}"
        provider = random.choice(self.providers)
        upi_id = f"{merchant_id}{provider}"
        
        # Random merchant name
        merchant_name = f"{random.choice(self.merchant_names)}{random.randint(1, 999)}"
        
        # Random transaction note
        transaction_note = random.choice(self.transaction_notes)
        
        # Construct UPI string
        upi_string = f"upi://pay?pa={upi_id}&pn={merchant_name}&tn={transaction_note}"
        
        # Sometimes add amount (optional in real UPI QR codes)
        if random.random() > 0.7:
            amount = random.randint(10, 5000)
            upi_string += f"&am={amount}"
        
        return upi_string
    
    def generate_qr_code(self, data, filename):
        """Generate a QR code image from data"""
        qr = qrcode.QRCode(
            version=1,  # Auto-adjust size
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=10,
            border=4,
        )
        qr.add_data(data)
        qr.make(fit=True)
        
        img = qr.make_image(fill_color="black", back_color="white")
        img.save(filename)
    
    def generate_batch(self, num_codes=500):
        """Generate a batch of genuine QR codes"""
        print("=" * 60)
        print("Generating Genuine UPI QR Codes")
        print("=" * 60)
        print(f"Target: {num_codes} QR codes")
        print(f"Output: {self.output_dir}/")
        print()
        
        for i in range(num_codes):
            # Generate UPI string
            upi_string = self.generate_upi_string(i)
            
            # Create filename
            filename = f"{self.output_dir}/genuine_qr_{i:04d}.png"
            
            # Generate QR code
            self.generate_qr_code(upi_string, filename)
            
            # Progress indicator
            if (i + 1) % 50 == 0:
                print(f"✅ Generated: {i + 1}/{num_codes} QR codes")
        
        print("\n" + "=" * 60)
        print(f"✅ Successfully generated {num_codes} genuine QR codes!")
        print(f"📁 Location: {self.output_dir}/")
        print("=" * 60)

def main():
    """Main execution function"""
    # Check if qrcode is installed
    try:
        import qrcode
    except ImportError:
        print("❌ Error: qrcode library not found!")
        print("Please install it using: pip install qrcode[pil]")
        return
    
    # Generate QR codes
    generator = GenuineQRGenerator()
    generator.generate_batch(num_codes=500)

if __name__ == "__main__":
    main()
