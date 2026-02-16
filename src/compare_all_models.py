"""
QR Shield AI - Comprehensive Model Comparison
Compare all 6 trained models with detailed visualizations
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import json
from pathlib import Path

def load_model_results():
    """Load results from all trained models"""
    
    models_data = {}
    
    # Define model files and their result paths
    model_files = {
        'SVM': 'results/svm_results.json',
        'Basic CNN': 'results/cnn_results.json',
        'ResNet50': 'results/resnet_results.json',
        'EfficientNet-B0': 'results/efficientnet_results.json',
        'Vision Transformer': 'results/vit_results.json',
        'Hybrid CNN-ViT': 'results/hybrid_results.json'
    }
    
    print("📂 Loading model results...")
    
    for model_name, filepath in model_files.items():
        if Path(filepath).exists():
            with open(filepath, 'r') as f:
                data = json.load(f)
                models_data[model_name] = data
                print(f"   ✅ {model_name}: {data['accuracy']:.4f}")
        else:
            print(f"   ⚠️  {model_name}: File not found")
    
    return models_data

def create_comprehensive_comparison():
    """Create comprehensive comparison of all models"""
    
    models_data = load_model_results()
    
    if not models_data:
        print("❌ No model results found!")
        return
    
    # Set style
    sns.set_palette("husl")
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(20, 12))
    
    # Color scheme
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    
    # ===== Subplot 1: Bar Chart Comparison =====
    ax1 = plt.subplot(2, 3, 1)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    x = np.arange(len(metrics))
    width = 0.13
    
    for i, (model_name, data) in enumerate(models_data.items()):
        values = [data[m] for m in metrics]
        ax1.bar(x + i * width, values, width, label=model_name, color=colors[i])
    
    ax1.set_xlabel('Metrics', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Score', fontweight='bold', fontsize=11)
    ax1.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x + width * 2.5)
    ax1.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0.80, 1.01])
    
    # ===== Subplot 2: Radar Chart =====
    ax2 = plt.subplot(2, 3, 2, projection='polar')
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    
    for i, (model_name, data) in enumerate(models_data.items()):
        values = [data[m] for m in metrics]
        values += values[:1]
        ax2.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i])
        ax2.fill(angles, values, alpha=0.15, color=colors[i])
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=10)
    ax2.set_ylim(0.80, 1.0)
    ax2.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
    ax2.grid(True)
    
    # ===== Subplot 3: Accuracy Ranking =====
    ax3 = plt.subplot(2, 3, 3)
    
    # Sort by accuracy
    sorted_models = sorted(models_data.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    model_names = [m[0] for m in sorted_models]
    accuracies = [m[1]['accuracy'] for m in sorted_models]
    
    # Get colors in sorted order
    model_order = list(models_data.keys())
    sorted_colors = [colors[model_order.index(name)] for name in model_names]
    
    bars = ax3.barh(model_names, accuracies, color=sorted_colors)
    ax3.set_xlabel('Accuracy', fontweight='bold', fontsize=11)
    ax3.set_title('Model Ranking by Accuracy', fontsize=14, fontweight='bold')
    ax3.set_xlim([0.80, 1.01])
    
    # Add value labels
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        ax3.text(acc - 0.01, i, f'{acc:.4f}', va='center', ha='right', 
                fontweight='bold', color='white', fontsize=10)
    
    ax3.grid(axis='x', alpha=0.3)
    
    # ===== Subplot 4: Detailed Metrics Table =====
    ax4 = plt.subplot(2, 3, 4)
    ax4.axis('tight')
    ax4.axis('off')
    
    # Create table data
    table_data = []
    for i, (model_name, data) in enumerate(sorted_models):
        row = [
            f"{i+1}. {model_name}",
            f"{data['accuracy']:.4f}",
            f"{data['precision']:.4f}",
            f"{data['recall']:.4f}",
            f"{data['f1_score']:.4f}"
        ]
        table_data.append(row)
    
    table = ax4.table(
        cellText=table_data,
        colLabels=['Rank & Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
        cellLoc='center',
        loc='center',
        colWidths=[0.30, 0.15, 0.15, 0.15, 0.15]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color rows by rank
    rank_colors = ['#f39c12', '#95a5a6', '#cd7f32', '#ecf0f1', '#ecf0f1', '#ecf0f1']
    for i in range(1, len(table_data) + 1):
        color = rank_colors[i-1] if i <= 3 else '#ecf0f1'
        for j in range(5):
            table[(i, j)].set_facecolor(color)
            if i <= 3:
                table[(i, j)].set_text_props(weight='bold')
    
    ax4.set_title('Detailed Performance Rankings', fontsize=14, fontweight='bold', pad=20)
    
    # ===== Subplot 5: Recall Analysis (Security Critical) =====
    ax5 = plt.subplot(2, 3, 5)
    
    recall_values = [(name, data['recall']) for name, data in sorted_models]
    model_names = [m[0] for m in recall_values]
    recalls = [m[1] for m in recall_values]
    
    model_order_full = list(models_data.keys())
    sorted_colors_recall = [colors[model_order_full.index(name)] for name in model_names]
    
    bars = ax5.barh(model_names, recalls, color=sorted_colors_recall)
    ax5.set_xlabel('Recall (Fake Detection Rate)', fontweight='bold', fontsize=11)
    ax5.set_title('Security: Fake QR Detection Rate', fontsize=14, fontweight='bold')
    ax5.set_xlim([0.90, 1.01])
    ax5.axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Perfect (100%)')
    
    # Add value labels
    for i, (bar, recall) in enumerate(zip(bars, recalls)):
        label = f'{recall:.4f}'
        if recall == 1.0:
            label += ' ✓'
        ax5.text(recall - 0.005, i, label, va='center', ha='right',
                fontweight='bold', color='white', fontsize=10)
    
    ax5.legend(loc='lower right')
    ax5.grid(axis='x', alpha=0.3)
    
    # ===== Subplot 6: Model Complexity vs Performance =====
    ax6 = plt.subplot(2, 3, 6)
    
    # Model complexity (parameter counts in millions) and sizes
    model_info = {
        'SVM': {'params': 0, 'size': 155},
        'Basic CNN': {'params': 0.3, 'size': 0.4},
        'ResNet50': {'params': 24.7, 'size': 94},
        'EfficientNet-B0': {'params': 4.7, 'size': 18},
        'Vision Transformer': {'params': 85.8, 'size': 327},
        'Hybrid CNN-ViT': {'params': 22.3, 'size': 85}
    }
    
    x_params = []
    y_acc = []
    sizes = []
    labels = []
    
    for model_name in models_data.keys():
        if model_name in model_info:
            x_params.append(model_info[model_name]['params'])
            y_acc.append(models_data[model_name]['accuracy'])
            sizes.append(model_info[model_name]['size'] * 5)  # Scale for visibility
            labels.append(model_name)
    
    scatter = ax6.scatter(x_params, y_acc, s=sizes, c=colors[:len(x_params)], 
                         alpha=0.6, edgecolors='black', linewidth=1.5)
    
    # Add labels
    for i, label in enumerate(labels):
        ax6.annotate(label, (x_params[i], y_acc[i]),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
    
    ax6.set_xlabel('Model Parameters (Millions)', fontweight='bold', fontsize=11)
    ax6.set_ylabel('Accuracy', fontweight='bold', fontsize=11)
    ax6.set_title('Model Complexity vs Performance\n(Bubble size = Model file size)', 
                 fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim([0.82, 1.01])
    
    plt.tight_layout()
    plt.savefig('results/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✅ Comprehensive comparison chart saved!")
    plt.close()
    
    # ===== Print Summary =====
    print("\n" + "=" * 80)
    print("📊 COMPREHENSIVE MODEL COMPARISON - FINAL RESULTS")
    print("=" * 80)
    
    # Create DataFrame
    df_data = []
    for model_name, data in sorted_models:
        df_data.append({
            'Model': model_name,
            'Accuracy': f"{data['accuracy']:.4f}",
            'Precision': f"{data['precision']:.4f}",
            'Recall': f"{data['recall']:.4f}",
            'F1-Score': f"{data['f1_score']:.4f}"
        })
    
    df = pd.DataFrame(df_data)
    print("\n", df.to_string(index=False))
    
    # Best model
    best_model = sorted_models[0]
    print(f"\n{'='*80}")
    print(f"🏆 CHAMPION: {best_model[0]}")
    print(f"   Accuracy:  {best_model[1]['accuracy']:.4f}")
    print(f"   Precision: {best_model[1]['precision']:.4f}")
    print(f"   Recall:    {best_model[1]['recall']:.4f}")
    print(f"   F1-Score:  {best_model[1]['f1_score']:.4f}")
    
    # Perfect recall models
    perfect_recall = [name for name, data in models_data.items() if data['recall'] == 1.0]
    if perfect_recall:
        print(f"\n✅ PERFECT FAKE DETECTION (100% Recall):")
        for model in perfect_recall:
            print(f"   - {model}")
    
    # Model sizes
    print(f"\n📦 MODEL SIZES:")
    size_info = [
        ("Basic CNN", "409 KB", "⭐ Best for mobile"),
        ("EfficientNet-B0", "18 MB", "Compact"),
        ("Hybrid CNN-ViT", "85 MB", "Moderate"),
        ("ResNet50", "94 MB", "Large"),
        ("SVM", "155 MB", "Large"),
        ("Vision Transformer", "327 MB", "Very Large")
    ]
    for name, size, note in size_info:
        print(f"   - {name}: {size} ({note})")
    
    print("\n" + "=" * 80)
    print("📊 Visualization saved to: results/comprehensive_model_comparison.png")
    print("=" * 80)

    # Save summary to JSON
    summary = {
        'rankings': [
            {
                'rank': i+1,
                'model': name,
                'metrics': data
            }
            for i, (name, data) in enumerate(sorted_models)
        ],
        'champion': best_model[0],
        'perfect_recall_models': perfect_recall
    }
    
    with open('results/final_comparison_summary.json', 'w') as f:
        json.dump(summary, f, indent=4)
    
    print("📄 Summary saved to: results/final_comparison_summary.json")

if __name__ == "__main__":
    print("=" * 80)
    print("QR SHIELD AI - COMPREHENSIVE MODEL COMPARISON")
    print("=" * 80)
    create_comprehensive_comparison()
