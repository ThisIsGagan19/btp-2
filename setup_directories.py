"""
QR Shield AI - Directory Structure Setup
Creates the complete directory structure for the project
"""

import os
from pathlib import Path

def create_project_structure():
    """Create the complete directory structure for QR Shield AI"""
    
    # Define all directories
    directories = [
        'dataset/raw/genuine',
        'dataset/raw/tampered',
        'dataset/processed/train/genuine',
        'dataset/processed/train/fake',
        'dataset/processed/test/genuine',
        'dataset/processed/test/fake',
        'dataset/processed/validation/genuine',
        'dataset/processed/validation/fake',
        'models',
        'notebooks',
        'src',
        'results',
        'scripts'
    ]
    
    print("=" * 60)
    print("QR Shield AI - Directory Structure Setup")
    print("=" * 60)
    
    created_count = 0
    existing_count = 0
    
    for directory in directories:
        dir_path = Path(directory)
        if dir_path.exists():
            print(f"✓ Already exists: {directory}")
            existing_count += 1
        else:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✅ Created: {directory}")
            created_count += 1
    
    print("\n" + "=" * 60)
    print(f"Summary:")
    print(f"  - Created: {created_count} directories")
    print(f"  - Already existed: {existing_count} directories")
    print(f"  - Total: {len(directories)} directories")
    print("=" * 60)
    print("\n✅ Directory structure setup complete!")

if __name__ == "__main__":
    create_project_structure()
