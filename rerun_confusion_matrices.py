"""
QR Shield AI — Re-Run Confusion Matrices & Accuracy Results
============================================================
Loads each saved model, evaluates on the test set, and generates:
  • Confusion matrix plots
  • Classification reports
  • Accuracy / Precision / Recall / F1 results JSON
  • Combined comparison chart

All outputs go to: results/reRunTheResults/

Usage:
    python3 rerun_confusion_matrices.py
"""

import sys
import os
import json
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ─── Config ─────────────────────────────────────────────────────────────────────

OUTPUT_DIR = 'results/reRunTheResults'
DATASET_PATH = 'dataset/processed'
BATCH_SIZE = 32
NUM_WORKERS = 2

# ─── Dataset classes ────────────────────────────────────────────────────────────

class QRCodeDataset(Dataset):
    """Standard PyTorch dataset for CNN/ResNet/EfficientNet/Hybrid models."""
    def __init__(self, image_paths, labels, transform=None, target_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.target_size = target_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            img = np.zeros((*self.target_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)

        if self.transform:
            img = self.transform(img)
        else:
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


class QRCodeDatasetViT(Dataset):
    """Dataset for ViT using HuggingFace processor."""
    def __init__(self, image_paths, labels, processor, target_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.processor = processor
        self.target_size = target_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            img = np.zeros((*self.target_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.target_size)

        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs['pixel_values'].squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return pixel_values, label


# ─── Data loading helpers ───────────────────────────────────────────────────────

def get_test_paths():
    """Return (image_paths, labels) for the test split."""
    genuine = sorted(Path(f'{DATASET_PATH}/test/genuine').glob('*.png'))
    fake    = sorted(Path(f'{DATASET_PATH}/test/fake').glob('*.png'))
    paths  = list(genuine) + list(fake)
    labels = [0] * len(genuine) + [1] * len(fake)
    return paths, labels


def get_val_transform():
    """Standard validation transform (used by ResNet, EfficientNet, Hybrid)."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# ─── Plot helpers ───────────────────────────────────────────────────────────────

CMAP_MAP = {
    'SVM':                'Blues',
    'Basic CNN':          'Reds',
    'ResNet50':           'Greens',
    'EfficientNet-B0':    'Purples',
    'Vision Transformer': 'Oranges',
    'Hybrid CNN-ViT':     'YlOrRd',
}

def plot_confusion_matrix(model_name, y_true, y_pred, accuracy, output_dir):
    """Plot and save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cmap = CMAP_MAP.get(model_name, 'Blues')

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap=cmap,
        xticklabels=['Genuine', 'Fake'],
        yticklabels=['Genuine', 'Fake'],
        cbar_kws={'label': 'Count'}
    )
    plt.title(f'{model_name} Confusion Matrix\nTest Accuracy: {accuracy*100:.2f}%',
              fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontweight='bold')
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.tight_layout()

    safe = model_name.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')
    path = os.path.join(output_dir, f'{safe}_confusion_matrix.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    return path


def save_classification_report(model_name, y_true, y_pred, output_dir):
    """Save classification report to a text file."""
    report = classification_report(
        y_true, y_pred,
        target_names=['Genuine', 'Fake'],
        digits=4
    )
    safe = model_name.lower().replace(' ', '_').replace('-', '_').replace('(', '').replace(')', '')
    path = os.path.join(output_dir, f'{safe}_classification_report.txt')
    with open(path, 'w') as f:
        f.write(f"{'='*60}\n")
        f.write(f"{model_name} — Classification Report\n")
        f.write(f"{'='*60}\n\n")
        f.write(report)
    return path


# ─── Evaluate functions per model type ──────────────────────────────────────────

def evaluate_svm():
    """Load saved SVM model and evaluate."""
    import joblib

    model_path = 'models/svm_baseline.pkl'
    if not Path(model_path).exists():
        return None

    print(f"   🔄 Loading SVM from {model_path}...")
    model = joblib.load(model_path)

    # Load test images (SVM uses grayscale 128×128 flattened)
    test_genuine = sorted(Path(f'{DATASET_PATH}/test/genuine').glob('*.png'))
    test_fake    = sorted(Path(f'{DATASET_PATH}/test/fake').glob('*.png'))

    images = []
    for img_path in list(test_genuine) + list(test_fake):
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (128, 128)).flatten() / 255.0
            images.append(img)

    X_test = np.array(images)
    y_test = np.array([0] * len(test_genuine) + [1] * len(test_fake))

    y_pred = model.predict(X_test)

    return {
        'y_true': y_test,
        'y_pred': y_pred,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
    }


def evaluate_pytorch_model(model, test_loader, device):
    """Generic PyTorch model evaluation."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    return {
        'y_true': y_true,
        'y_pred': y_pred,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
    }


def evaluate_basic_cnn():
    """Load and evaluate Basic CNN."""
    model_path = 'models/cnn_baseline_best.pth'
    if not Path(model_path).exists():
        return None

    sys.path.insert(0, 'src')
    from models.cnn_baseline import BasicCNN

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = BasicCNN(num_classes=2, dropout_rate=0.5)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)

    # CNN uses raw pixel normalization (no ImageNet normalize)
    paths, labels = get_test_paths()
    dataset = QRCodeDataset(paths, labels, transform=None, target_size=(224, 224))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    return evaluate_pytorch_model(model, loader, device)


def evaluate_resnet50():
    """Load and evaluate ResNet50."""
    model_path = 'models/resnet50_best.pth'
    if not Path(model_path).exists():
        return None

    sys.path.insert(0, 'src')
    from models.resnet_model import ResNet50QRClassifier

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ResNet50QRClassifier(num_classes=2, pretrained=False, freeze_backbone=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)

    paths, labels = get_test_paths()
    dataset = QRCodeDataset(paths, labels, transform=get_val_transform(), target_size=(224, 224))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    return evaluate_pytorch_model(model, loader, device)


def evaluate_efficientnet():
    """Load and evaluate EfficientNet-B0."""
    model_path = 'models/efficientnet_best.pth'
    if not Path(model_path).exists():
        return None

    sys.path.insert(0, 'src')
    from models.efficientnet_model import EfficientNetQRClassifier

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = EfficientNetQRClassifier(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)

    paths, labels = get_test_paths()
    dataset = QRCodeDataset(paths, labels, transform=get_val_transform(), target_size=(224, 224))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    return evaluate_pytorch_model(model, loader, device)


def evaluate_vit():
    """Load and evaluate Vision Transformer."""
    model_dir = 'models/vit_best'
    if not Path(model_dir).exists():
        return None

    try:
        from transformers import ViTForImageClassification, ViTImageProcessor
    except ImportError:
        print("   ⚠️  transformers not installed — skipping ViT")
        return None

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ViTForImageClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')

    paths, labels = get_test_paths()
    dataset = QRCodeDatasetViT(paths, labels, processor)
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=NUM_WORKERS)

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for pixel_values, lbls in loader:
            pixel_values = pixel_values.to(device)
            outputs = model(pixel_values=pixel_values)
            _, predicted = torch.max(outputs.logits, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    return {
        'y_true': y_true,
        'y_pred': y_pred,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
    }


def evaluate_hybrid():
    """Load and evaluate Hybrid CNN-ViT."""
    model_path = 'models/hybrid_cnn_vit_best.pth'
    if not Path(model_path).exists():
        return None

    sys.path.insert(0, 'src')
    from models.hybrid_cnn_vit import HybridCNNViT

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = HybridCNNViT(
        num_classes=2, img_size=224, patch_size=4,
        embed_dim=512, depth=6, num_heads=8,
        mlp_ratio=4.0, dropout=0.1
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)

    paths, labels = get_test_paths()
    dataset = QRCodeDataset(paths, labels, transform=get_val_transform(), target_size=(224, 224))
    loader = DataLoader(dataset, batch_size=24, shuffle=False, num_workers=NUM_WORKERS)

    return evaluate_pytorch_model(model, loader, device)


# ─── Combined comparison chart ──────────────────────────────────────────────────

def plot_combined_comparison(all_results, output_dir):
    """Create a combined comparison chart for all evaluated models."""
    sorted_models = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    model_colors = {name: colors[i % len(colors)] for i, (name, _) in enumerate(sorted_models)}

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('QR Shield AI — Model Comparison (Re-Evaluated)', fontsize=16, fontweight='bold', y=1.02)

    names = [m[0] for m in sorted_models]
    accs  = [m[1]['accuracy'] for m in sorted_models]
    f1s   = [m[1]['f1_score'] for m in sorted_models]
    recs  = [m[1]['recall'] for m in sorted_models]
    clrs  = [model_colors[n] for n in names]

    # Accuracy
    bars = axes[0].barh(names[::-1], accs[::-1], color=clrs[::-1])
    for bar, acc in zip(bars, accs[::-1]):
        axes[0].text(acc - 0.015, bar.get_y() + bar.get_height()/2,
                     f'{acc:.4f}', va='center', ha='right', fontweight='bold', color='white', fontsize=10)
    axes[0].set_xlabel('Accuracy', fontweight='bold')
    axes[0].set_title('Accuracy Ranking', fontsize=13, fontweight='bold')
    axes[0].set_xlim([0.75, 1.02])
    axes[0].grid(axis='x', alpha=0.3)

    # F1-Score
    bars = axes[1].barh(names[::-1], f1s[::-1], color=clrs[::-1])
    for bar, f1 in zip(bars, f1s[::-1]):
        axes[1].text(f1 - 0.015, bar.get_y() + bar.get_height()/2,
                     f'{f1:.4f}', va='center', ha='right', fontweight='bold', color='white', fontsize=10)
    axes[1].set_xlabel('F1-Score', fontweight='bold')
    axes[1].set_title('F1-Score Ranking', fontsize=13, fontweight='bold')
    axes[1].set_xlim([0.85, 1.02])
    axes[1].grid(axis='x', alpha=0.3)

    # Recall (security)
    bars = axes[2].barh(names[::-1], recs[::-1], color=clrs[::-1])
    for bar, rec in zip(bars, recs[::-1]):
        label = f'{rec:.4f}' + (' ✓' if rec == 1.0 else '')
        axes[2].text(rec - 0.008, bar.get_y() + bar.get_height()/2,
                     label, va='center', ha='right', fontweight='bold', color='white', fontsize=9)
    axes[2].axvline(x=1.0, color='green', linestyle='--', linewidth=2, label='Perfect')
    axes[2].set_xlabel('Recall (Fake Detection Rate)', fontweight='bold')
    axes[2].set_title('Fake Detection Rate', fontsize=13, fontweight='bold')
    axes[2].set_xlim([0.85, 1.02])
    axes[2].legend(loc='lower right')
    axes[2].grid(axis='x', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'combined_comparison.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    return path


# ─── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("QR SHIELD AI — RE-RUN CONFUSION MATRICES & ACCURACY".center(80))
    print("=" * 80)
    print(f"\n🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"📁 Output directory: {OUTPUT_DIR}/\n")

    # Verify test data exists
    paths, labels = get_test_paths()
    print(f"📊 Test set: {len(paths)} images ({labels.count(0)} genuine, {labels.count(1)} fake)\n")

    # ── Evaluate each model ──
    evaluators = {
        'SVM':                evaluate_svm,
        'Basic CNN':          evaluate_basic_cnn,
        'ResNet50':           evaluate_resnet50,
        'EfficientNet-B0':    evaluate_efficientnet,
        'Vision Transformer': evaluate_vit,
        'Hybrid CNN-ViT':     evaluate_hybrid,
    }

    all_results = {}

    for model_name, eval_fn in evaluators.items():
        print(f"{'─'*80}")
        print(f"🔍 Evaluating: {model_name}")

        try:
            result = eval_fn()
            if result is None:
                print(f"   ⚠️  Saved model not found — skipping {model_name}")
                continue

            all_results[model_name] = result

            # Print metrics
            print(f"   ✅ Accuracy:  {result['accuracy']:.4f}")
            print(f"      Precision: {result['precision']:.4f}")
            print(f"      Recall:    {result['recall']:.4f}")
            print(f"      F1-Score:  {result['f1_score']:.4f}")

            # Generate confusion matrix
            cm_path = plot_confusion_matrix(
                model_name, result['y_true'], result['y_pred'],
                result['accuracy'], OUTPUT_DIR
            )
            print(f"   📊 Confusion matrix: {cm_path}")

            # Save classification report
            rpt_path = save_classification_report(
                model_name, result['y_true'], result['y_pred'], OUTPUT_DIR
            )
            print(f"   📄 Classification report: {rpt_path}")

            # Save individual results JSON
            safe = model_name.lower().replace(' ', '_').replace('-', '_')
            json_path = os.path.join(OUTPUT_DIR, f'{safe}_results.json')
            with open(json_path, 'w') as f:
                json.dump({
                    'accuracy': result['accuracy'],
                    'precision': result['precision'],
                    'recall': result['recall'],
                    'f1_score': result['f1_score'],
                }, f, indent=4)
            print(f"   💾 Results JSON: {json_path}")

        except Exception as e:
            print(f"   ❌ Error evaluating {model_name}: {e}")
            import traceback
            traceback.print_exc()

    if not all_results:
        print("\n❌ No models could be evaluated!")
        return

    # ── Combined comparison ──
    print(f"\n{'─'*80}")
    print("🏆 Generating combined comparison chart...")
    cmp_path = plot_combined_comparison(
        {k: v for k, v in all_results.items()}, OUTPUT_DIR
    )
    print(f"   ✅ Saved: {cmp_path}")

    # ── Save combined summary ──
    sorted_models = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    summary = {
        'generated_at': datetime.now().isoformat(),
        'test_set_size': len(paths),
        'rankings': [
            {
                'rank': i + 1,
                'model': name,
                'metrics': {
                    'accuracy': r['accuracy'],
                    'precision': r['precision'],
                    'recall': r['recall'],
                    'f1_score': r['f1_score'],
                }
            }
            for i, (name, r) in enumerate(sorted_models)
        ],
        'champion': sorted_models[0][0],
    }
    summary_path = os.path.join(OUTPUT_DIR, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"   ✅ Summary: {summary_path}")

    # ── Final report ──
    print(f"\n{'='*80}")
    print("✅ ALL MODELS RE-EVALUATED SUCCESSFULLY!")
    print(f"{'='*80}")

    print(f"\n📋 Results:")
    for i, (name, r) in enumerate(sorted_models, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
        print(f"   {medal} {name}: Acc={r['accuracy']:.4f}  F1={r['f1_score']:.4f}  Recall={r['recall']:.4f}")

    perfect = [n for n, r in all_results.items() if r['recall'] == 1.0]
    if perfect:
        print(f"\n   ✅ Perfect Fake Detection (100% Recall): {', '.join(perfect)}")

    print(f"\n📁 All files saved to: {OUTPUT_DIR}/")
    files = sorted(os.listdir(OUTPUT_DIR))
    for f in files:
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        size_str = f"{size/1024:.1f} KB" if size > 1024 else f"{size} B"
        print(f"   • {f} ({size_str})")

    print(f"\n🕐 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


if __name__ == '__main__':
    main()
