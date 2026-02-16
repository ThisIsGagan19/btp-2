"""
QR Shield AI - Data Analysis
Analyze the QR code dataset and generate visualizations
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import pandas as pd

# Set style for better looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class DatasetAnalyzer:
    """Analyze the QR code dataset"""
    
    def __init__(self, dataset_path='dataset/processed'):
        self.dataset_path = dataset_path
        self.stats = {}
    
    def count_images(self):
        """Count images in each category"""
        splits = ['train', 'test', 'validation']
        classes = ['genuine', 'fake']
        
        counts = {}
        for split in splits:
            counts[split] = {}
            for cls in classes:
                path = Path(self.dataset_path) / split / cls
                if path.exists():
                    count = len(list(path.glob('*.png')))
                    counts[split][cls] = count
                else:
                    counts[split][cls] = 0
        
        self.stats['counts'] = counts
        return counts
    
    def analyze_image_properties(self):
        """Analyze image dimensions, sizes, and formats"""
        properties = {
            'widths': [],
            'heights': [],
            'channels': [],
            'file_sizes': []
        }
        
        # Analyze train/genuine as sample
        sample_path = Path(self.dataset_path) / 'train' / 'genuine'
        
        if not sample_path.exists():
            print(f"⚠️ Warning: {sample_path} does not exist")
            return properties
        
        sample_files = list(sample_path.glob('*.png'))[:100]  # Sample 100
        
        for img_path in sample_files:
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w = img.shape[:2]
                channels = img.shape[2] if len(img.shape) > 2 else 1
                
                properties['widths'].append(w)
                properties['heights'].append(h)
                properties['channels'].append(channels)
                properties['file_sizes'].append(os.path.getsize(img_path) / 1024)  # KB
        
        self.stats['properties'] = properties
        return properties
    
    def visualize_distribution(self):
        """Create visualization of dataset distribution"""
        counts = self.count_images()
        
        # Create DataFrame for plotting
        data = []
        for split, classes in counts.items():
            for cls, count in classes.items():
                data.append({'Split': split, 'Class': cls, 'Count': count})
        
        df = pd.DataFrame(data)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Subplot 1: Bar chart
        df_pivot = df.pivot(index='Split', columns='Class', values='Count')
        df_pivot.plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
        axes[0].set_title('Dataset Distribution Across Splits', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Split')
        axes[0].set_ylabel('Number of Images')
        axes[0].legend(title='Class')
        axes[0].grid(axis='y', alpha=0.3)
        axes[0].tick_params(axis='x', rotation=0)
        
        # Subplot 2: Pie chart (total distribution)
        total_genuine = df[df['Class'] == 'genuine']['Count'].sum()
        total_fake = df[df['Class'] == 'fake']['Count'].sum()
        
        axes[1].pie([total_genuine, total_fake], 
                   labels=['Genuine', 'Fake'],
                   autopct='%1.1f%%',
                   colors=['#2ecc71', '#e74c3c'],
                   startangle=90,
                   textprops={'fontsize': 12, 'fontweight': 'bold'})
        axes[1].set_title('Overall Class Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('results/dataset_distribution.png', dpi=300, bbox_inches='tight')
        print(f"✅ Saved: results/dataset_distribution.png")
        
        print("\n📊 Dataset Distribution:")
        print(df_pivot)
    
    def visualize_image_properties(self):
        """Visualize image dimensions and file sizes"""
        props = self.analyze_image_properties()
        
        if not props['widths']:
            print("⚠️ No image properties to visualize")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Width distribution
        axes[0, 0].hist(props['widths'], bins=20, color='#3498db', edgecolor='black')
        axes[0, 0].set_title('Image Width Distribution', fontweight='bold')
        axes[0, 0].set_xlabel('Width (pixels)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(np.mean(props['widths']), color='red', 
                          linestyle='--', label=f"Mean: {np.mean(props['widths']):.0f}", linewidth=2)
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)
        
        # Height distribution
        axes[0, 1].hist(props['heights'], bins=20, color='#9b59b6', edgecolor='black')
        axes[0, 1].set_title('Image Height Distribution', fontweight='bold')
        axes[0, 1].set_xlabel('Height (pixels)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(np.mean(props['heights']), color='red', 
                          linestyle='--', label=f"Mean: {np.mean(props['heights']):.0f}", linewidth=2)
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)
        
        # File size distribution
        axes[1, 0].hist(props['file_sizes'], bins=20, color='#e67e22', edgecolor='black')
        axes[1, 0].set_title('File Size Distribution', fontweight='bold')
        axes[1, 0].set_xlabel('File Size (KB)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(np.mean(props['file_sizes']), color='red', 
                          linestyle='--', label=f"Mean: {np.mean(props['file_sizes']):.1f} KB", linewidth=2)
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        
        # Channels distribution
        channel_counts = Counter(props['channels'])
        axes[1, 1].bar(channel_counts.keys(), channel_counts.values(), 
                      color='#1abc9c', edgecolor='black')
        axes[1, 1].set_title('Image Channels Distribution', fontweight='bold')
        axes[1, 1].set_xlabel('Number of Channels')
        axes[1, 1].set_ylabel('Count')
        axes[1, 1].set_xticks(list(channel_counts.keys()))
        axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/image_properties.png', dpi=300, bbox_inches='tight')
        print(f"✅ Saved: results/image_properties.png")
        
        print("\n📊 Image Properties Summary:")
        print(f"  Width: {np.min(props['widths'])} - {np.max(props['widths'])} px (avg: {np.mean(props['widths']):.0f})")
        print(f"  Height: {np.min(props['heights'])} - {np.max(props['heights'])} px (avg: {np.mean(props['heights']):.0f})")
        print(f"  File Size: {np.min(props['file_sizes']):.1f} - {np.max(props['file_sizes']):.1f} KB (avg: {np.mean(props['file_sizes']):.1f})")
    
    def sample_images(self, num_samples=6):
        """Display sample images from dataset"""
        fig, axes = plt.subplots(2, num_samples, figsize=(18, 6))
        
        genuine_path = Path(self.dataset_path) / 'train' / 'genuine'
        fake_path = Path(self.dataset_path) / 'train' / 'fake'
        
        genuine_samples = list(genuine_path.glob('*.png'))[:num_samples]
        fake_samples = list(fake_path.glob('*.png'))[:num_samples]
        
        # Display genuine
        for i, img_path in enumerate(genuine_samples):
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[0, i].imshow(img)
            axes[0, i].set_title('Genuine', fontweight='bold', color='green', fontsize=12)
            axes[0, i].axis('off')
        
        # Display fake
        for i, img_path in enumerate(fake_samples):
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[1, i].imshow(img)
            axes[1, i].set_title('Tampered', fontweight='bold', color='red', fontsize=12)
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('results/sample_images.png', dpi=300, bbox_inches='tight')
        print(f"✅ Saved: results/sample_images.png")
    
    def run_complete_analysis(self):
        """Run all analysis functions"""
        print("=" * 70)
        print("🔍 DATASET ANALYSIS REPORT")
        print("=" * 70)
        
        self.visualize_distribution()
        self.visualize_image_properties()
        self.sample_images()
        
        print("\n" + "=" * 70)
        print("✅ Analysis Complete!")
        print("=" * 70)

# Run the analysis
if __name__ == "__main__":
    analyzer = DatasetAnalyzer()
    analyzer.run_complete_analysis()
