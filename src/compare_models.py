"""
QR Shield AI - Model Comparison
Compare SVM and CNN baseline models
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
from pathlib import Path

def compare_baseline_models(svm_metrics, cnn_metrics, save_path='results/model_comparison.png'):
    """
    Compare SVM and CNN baseline models
    
    Args:
        svm_metrics: Dictionary with SVM results
        cnn_metrics: Dictionary with CNN results
        save_path: Path to save comparison chart
    """
    
    # Create comparison DataFrame
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    data = {
        'Metric': metrics * 2,
        'Score': [svm_metrics[m] for m in metrics] + [cnn_metrics[m] for m in metrics],
        'Model': ['SVM'] * 4 + ['CNN'] * 4
    }
    
    df = pd.DataFrame(data)
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart comparison
    df_pivot = df.pivot(index='Metric', columns='Model', values='Score')
    df_pivot.plot(kind='bar', ax=axes[0], color=['#3498db', '#e74c3c'], width=0.7)
    axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Metrics', fontweight='bold')
    axes[0].set_ylabel('Score', fontweight='bold')
    axes[0].set_ylim([0.85, 1.0])
    axes[0].legend(title='Model', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'], rotation=45, ha='right')
    
    # Add value labels on bars
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt='%.4f', padding=3, fontsize=9)
    
    # Radar chart
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    svm_values = [svm_metrics[m] for m in metrics]
    cnn_values = [cnn_metrics[m] for m in metrics]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    svm_values += svm_values[:1]
    cnn_values += cnn_values[:1]
    angles += angles[:1]
    
    ax = plt.subplot(122, projection='polar')
    ax.plot(angles, svm_values, 'o-', linewidth=2, label='SVM', color='#3498db', markersize=8)
    ax.fill(angles, svm_values, alpha=0.25, color='#3498db')
    ax.plot(angles, cnn_values, 'o-', linewidth=2, label='CNN', color='#e74c3c', markersize=8)
    ax.fill(angles, cnn_values, alpha=0.25, color='#e74c3c')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0.85, 1.0)
    ax.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Comparison chart saved to: {save_path}")
    plt.close()
    
    # Print comparison table
    print("\n" + "=" * 70)
    print("📊 MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(df_pivot.to_string())
    print()
    
    # Calculate improvements
    print("\n📈 CNN Improvement over SVM:")
    for metric in metrics:
        improvement = ((cnn_metrics[metric] - svm_metrics[metric]) / svm_metrics[metric]) * 100
        print(f"   {metric.capitalize():12s}: {improvement:+.2f}%")
    
    return df_pivot

def load_and_compare():
    """
    Load results from saved JSON files and compare
    """
    # Try to load SVM results
    svm_path = Path('results/svm_results.json')
    cnn_path = Path('results/cnn_results.json')
    
    if svm_path.exists() and cnn_path.exists():
        with open(svm_path, 'r') as f:
            svm_metrics = json.load(f)
        with open(cnn_path, 'r') as f:
            cnn_metrics = json.load(f)
        
        compare_baseline_models(svm_metrics, cnn_metrics)
    else:
        print("⚠️ Results files not found. Please run the models first.")
        print(f"   Expected: {svm_path}")
        print(f"   Expected: {cnn_path}")

# Example usage
if __name__ == "__main__":
    print("=" * 70)
    print("BASELINE MODEL COMPARISON")
    print("=" * 70)
    
    # Try to load and compare saved results
    load_and_compare()
