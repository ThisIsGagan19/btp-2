"""
QR Shield AI - Re-Run All Results
Regenerates all individual model result visualizations from saved JSON data.
Output goes to: results/reRunTheResults/
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import numpy as np
import json
import os
from pathlib import Path

# ─── Configuration ──────────────────────────────────────────────────────────────

OUTPUT_DIR = 'results/reRunTheResults'

# All models with their saved result/history JSON paths
MODELS = {
    'SVM': {
        'results': 'results/svm_results.json',
        'history': None,  # SVM has no epoch-based training history
    },
    'Basic CNN': {
        'results': 'results/cnn_results.json',
        'history': 'results/cnn_history.json',
    },
    'ResNet50': {
        'results': 'results/resnet_results.json',
        'history': 'results/resnet_history.json',
    },
    'EfficientNet-B0': {
        'results': 'results/efficientnet_results.json',
        'history': 'results/efficientnet_history.json',
    },
    'Vision Transformer': {
        'results': 'results/vit_results.json',
        'history': 'results/vit_history.json',
    },
    'Hybrid CNN-ViT': {
        'results': 'results/hybrid_results.json',
        'history': 'results/hybrid_history.json',
    },
    'ResNet50 (Pretrained)': {
        'results': 'results/resnet50_pretrained_results.json',
        'history': 'results/resnet50_pretrained_history.json',
    },
    'EfficientNet (Pretrained)': {
        'results': 'results/efficientnet_pretrained_results.json',
        'history': None,  # no history JSON saved
    },
}

# Color palette for models
MODEL_COLORS = {
    'SVM': '#3498db',
    'Basic CNN': '#2ecc71',
    'ResNet50': '#e74c3c',
    'EfficientNet-B0': '#f39c12',
    'Vision Transformer': '#9b59b6',
    'Hybrid CNN-ViT': '#1abc9c',
    'ResNet50 (Pretrained)': '#e67e22',
    'EfficientNet (Pretrained)': '#2980b9',
}


# ─── Helpers ────────────────────────────────────────────────────────────────────

def safe_name(model_name):
    """Convert model name to a safe filename."""
    return model_name.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')


def load_json(filepath):
    """Load a JSON file if it exists, else return None."""
    if filepath and Path(filepath).exists():
        with open(filepath, 'r') as f:
            return json.load(f)
    return None


# ─── Individual Model Plots ────────────────────────────────────────────────────

def plot_training_history(model_name, history, output_dir):
    """Plot training & validation loss/accuracy curves for a single model."""
    if history is None:
        return

    epochs = range(1, len(history['train_loss']) + 1)
    color = MODEL_COLORS.get(model_name, '#555555')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{model_name} — Training History', fontsize=16, fontweight='bold', y=1.02)

    # Loss
    axes[0].plot(epochs, history['train_loss'], 'o-', color=color, label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 's--', color=color, alpha=0.6, label='Val Loss', linewidth=2)
    axes[0].set_title('Loss', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'o-', color=color, label='Train Acc', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 's--', color=color, alpha=0.6, label='Val Acc', linewidth=2)
    axes[1].set_title('Accuracy', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{safe_name(model_name)}_training_history.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {save_path}")


def plot_individual_performance(model_name, metrics, output_dir):
    """Plot a bar chart of accuracy/precision/recall/f1 for a single model."""
    color = MODEL_COLORS.get(model_name, '#555555')

    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metric_keys = ['accuracy', 'precision', 'recall', 'f1_score']
    values = [metrics[k] for k in metric_keys]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metric_names, values, color=color, edgecolor='white', linewidth=1.5, width=0.6)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

    ax.set_ylim([0, 1.12])
    ax.set_title(f'{model_name} — Performance Metrics', fontsize=15, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'{safe_name(model_name)}_performance.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {save_path}")


# ─── Combined Comparison Plots ─────────────────────────────────────────────────

def plot_all_models_comparison(all_results, output_dir):
    """Create a comprehensive comparison chart of all models."""

    # Sort by accuracy descending
    sorted_models = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    model_names = [m[0] for m in sorted_models]
    colors = [MODEL_COLORS.get(m, '#555555') for m in model_names]

    fig = plt.figure(figsize=(22, 14))
    fig.suptitle('QR Shield AI — Comprehensive Model Comparison', fontsize=20, fontweight='bold', y=0.98)

    # ── 1. Grouped bar chart ──
    ax1 = plt.subplot(2, 3, 1)
    metric_keys = ['accuracy', 'precision', 'recall', 'f1_score']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metric_labels))
    width = 0.8 / len(sorted_models)

    for i, (name, data) in enumerate(sorted_models):
        vals = [data[k] for k in metric_keys]
        ax1.bar(x + i * width, vals, width, label=name, color=MODEL_COLORS.get(name, '#555'))

    ax1.set_xticks(x + width * len(sorted_models) / 2)
    ax1.set_xticklabels(metric_labels, fontsize=10)
    ax1.set_ylabel('Score', fontweight='bold')
    ax1.set_title('All Metrics Comparison', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=7, loc='lower right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0.75, 1.02])

    # ── 2. Radar chart ──
    ax2 = plt.subplot(2, 3, 2, projection='polar')
    angles = np.linspace(0, 2 * np.pi, len(metric_labels), endpoint=False).tolist()
    angles += angles[:1]

    for name, data in sorted_models:
        vals = [data[k] for k in metric_keys] + [data[metric_keys[0]]]
        ax2.plot(angles, vals, 'o-', linewidth=2, label=name, color=MODEL_COLORS.get(name, '#555'))
        ax2.fill(angles, vals, alpha=0.08, color=MODEL_COLORS.get(name, '#555'))

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(metric_labels, fontsize=9)
    ax2.set_ylim(0.75, 1.0)
    ax2.set_title('Radar Chart', fontsize=13, fontweight='bold', pad=20)
    ax2.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.35, 1.1))

    # ── 3. Accuracy ranking (horizontal bar) ──
    ax3 = plt.subplot(2, 3, 3)
    accs = [m[1]['accuracy'] for m in sorted_models]
    bars = ax3.barh(model_names[::-1], accs[::-1], color=colors[::-1])
    for bar, acc in zip(bars, accs[::-1]):
        ax3.text(acc - 0.015, bar.get_y() + bar.get_height() / 2,
                 f'{acc:.4f}', va='center', ha='right', fontweight='bold', color='white', fontsize=10)
    ax3.set_xlabel('Accuracy', fontweight='bold')
    ax3.set_title('Accuracy Ranking', fontsize=13, fontweight='bold')
    ax3.set_xlim([0.75, 1.02])
    ax3.grid(axis='x', alpha=0.3)

    # ── 4. Performance table ──
    ax4 = plt.subplot(2, 3, 4)
    ax4.axis('off')
    table_data = []
    for i, (name, data) in enumerate(sorted_models):
        table_data.append([
            f"{i+1}. {name}",
            f"{data['accuracy']:.4f}",
            f"{data['precision']:.4f}",
            f"{data['recall']:.4f}",
            f"{data['f1_score']:.4f}",
        ])
    table = ax4.table(
        cellText=table_data,
        colLabels=['Rank & Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
        cellLoc='center', loc='center',
        colWidths=[0.30, 0.15, 0.15, 0.15, 0.15]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2.2)
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    medal_colors = ['#f39c12', '#95a5a6', '#cd7f32']
    for row in range(1, len(table_data) + 1):
        bg = medal_colors[row - 1] if row <= 3 else '#ecf0f1'
        for col in range(5):
            table[(row, col)].set_facecolor(bg)
            if row <= 3:
                table[(row, col)].set_text_props(weight='bold')
    ax4.set_title('Performance Rankings', fontsize=13, fontweight='bold', pad=20)

    # ── 5. Recall analysis (security critical) ──
    ax5 = plt.subplot(2, 3, 5)
    recalls = [m[1]['recall'] for m in sorted_models]
    bars = ax5.barh(model_names[::-1], recalls[::-1], color=colors[::-1])
    for bar, rec in zip(bars, recalls[::-1]):
        label = f'{rec:.4f}' + (' ✓' if rec == 1.0 else '')
        ax5.text(rec - 0.008, bar.get_y() + bar.get_height() / 2,
                 label, va='center', ha='right', fontweight='bold', color='white', fontsize=9)
    ax5.axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Perfect (100%)')
    ax5.set_xlabel('Recall (Fake Detection Rate)', fontweight='bold')
    ax5.set_title('Security: Fake QR Detection', fontsize=13, fontweight='bold')
    ax5.set_xlim([0.85, 1.02])
    ax5.legend(loc='lower right')
    ax5.grid(axis='x', alpha=0.3)

    # ── 6. F1-Score comparison ──
    ax6 = plt.subplot(2, 3, 6)
    f1s = [m[1]['f1_score'] for m in sorted_models]
    bars = ax6.barh(model_names[::-1], f1s[::-1], color=colors[::-1])
    for bar, f1 in zip(bars, f1s[::-1]):
        ax6.text(f1 - 0.012, bar.get_y() + bar.get_height() / 2,
                 f'{f1:.4f}', va='center', ha='right', fontweight='bold', color='white', fontsize=10)
    ax6.set_xlabel('F1-Score', fontweight='bold')
    ax6.set_title('F1-Score Ranking', fontsize=13, fontweight='bold')
    ax6.set_xlim([0.85, 1.02])
    ax6.grid(axis='x', alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.path.join(output_dir, 'comprehensive_model_comparison.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {save_path}")


def plot_all_training_histories(all_histories, output_dir):
    """Overlay all models' training histories on one chart."""

    models_with_history = {k: v for k, v in all_histories.items() if v is not None}
    if not models_with_history:
        print("   ⚠️  No training histories to overlay.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('All Models — Training History Overlay', fontsize=16, fontweight='bold', y=1.02)

    for name, hist in models_with_history.items():
        color = MODEL_COLORS.get(name, '#555555')
        epochs = range(1, len(hist['train_loss']) + 1)

        axes[0].plot(epochs, hist['val_loss'], '-', color=color, label=name, linewidth=2, alpha=0.85)
        axes[1].plot(epochs, hist['val_acc'], '-', color=color, label=name, linewidth=2, alpha=0.85)

    axes[0].set_title('Validation Loss', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('Validation Accuracy', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'all_models_training_overlay.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Saved: {save_path}")


# ─── Summary JSON ──────────────────────────────────────────────────────────────

def save_summary_json(all_results, output_dir):
    """Save a combined summary JSON with rankings."""
    sorted_models = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    perfect_recall = [name for name, data in all_results.items() if data.get('recall', 0) == 1.0]

    summary = {
        'rankings': [
            {'rank': i + 1, 'model': name, 'metrics': data}
            for i, (name, data) in enumerate(sorted_models)
        ],
        'champion': sorted_models[0][0],
        'perfect_recall_models': perfect_recall,
    }

    save_path = os.path.join(output_dir, 'final_comparison_summary.json')
    with open(save_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"   ✅ Saved: {save_path}")


# ─── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("QR SHIELD AI — RE-RUN ALL RESULTS".center(80))
    print("=" * 80)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n📁 Output directory: {OUTPUT_DIR}/\n")

    # Load all data
    all_results = {}
    all_histories = {}

    print("📂 Loading saved model data...")
    for model_name, paths in MODELS.items():
        results = load_json(paths['results'])
        history = load_json(paths['history'])

        if results:
            all_results[model_name] = results
            print(f"   ✅ {model_name}: accuracy={results['accuracy']:.4f}")
        else:
            print(f"   ⚠️  {model_name}: results JSON not found — skipping")

        all_histories[model_name] = history

    if not all_results:
        print("\n❌ No model results found! Cannot generate anything.")
        return

    # ── Step 1: Individual model performance bar charts ──
    print(f"\n{'─'*80}")
    print("📊 Generating individual model performance charts...")
    for model_name, metrics in all_results.items():
        plot_individual_performance(model_name, metrics, OUTPUT_DIR)

    # ── Step 2: Individual training history plots ──
    print(f"\n{'─'*80}")
    print("📈 Generating individual training history plots...")
    for model_name in all_results:
        history = all_histories.get(model_name)
        if history:
            plot_training_history(model_name, history, OUTPUT_DIR)
        else:
            print(f"   ⏭️  {model_name}: no training history — skipped")

    # ── Step 3: Combined comparison chart ──
    print(f"\n{'─'*80}")
    print("🏆 Generating comprehensive comparison chart...")
    plot_all_models_comparison(all_results, OUTPUT_DIR)

    # ── Step 4: Overlay all training histories ──
    print(f"\n{'─'*80}")
    print("📉 Generating training history overlay...")
    plot_all_training_histories(all_histories, OUTPUT_DIR)

    # ── Step 5: Save summary JSON ──
    print(f"\n{'─'*80}")
    print("📄 Saving summary JSON...")
    save_summary_json(all_results, OUTPUT_DIR)

    # ── Final summary ──
    print(f"\n{'='*80}")
    print("✅ ALL RESULTS REGENERATED SUCCESSFULLY!")
    print(f"{'='*80}")
    print(f"\n📁 All output files are in: {OUTPUT_DIR}/")

    files = sorted(os.listdir(OUTPUT_DIR))
    print(f"\n📋 Generated {len(files)} files:")
    for f in files:
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        if size > 1024 * 1024:
            size_str = f"{size / (1024*1024):.1f} MB"
        elif size > 1024:
            size_str = f"{size / 1024:.1f} KB"
        else:
            size_str = f"{size} B"
        print(f"   • {f} ({size_str})")

    # Print champion
    sorted_models = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    best = sorted_models[0]
    print(f"\n🏆 Champion: {best[0]} (Accuracy: {best[1]['accuracy']:.4f})")
    print()


if __name__ == '__main__':
    main()
