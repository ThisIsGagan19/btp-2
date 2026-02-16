"""
QR Shield AI - Complete Training Pipeline
Trains all 6 models: SVM, CNN, ResNet50, EfficientNet, ViT, Hybrid CNN-ViT
"""

import sys
sys.path.append('src')

from models.svm_classifier import train_svm_pipeline
from models.cnn_baseline import train_cnn_pipeline
from models.resnet_model import train_resnet_pipeline
from models.efficientnet_model import train_efficientnet_pipeline
from models.vit_model import train_vit_pipeline
from models.hybrid_cnn_vit import train_hybrid_pipeline
from compare_all_models import create_comprehensive_comparison
import time
from datetime import datetime

def print_header(title):
    """Print formatted header"""
    print("\n" + "="*90)
    print(title.center(90))
    print("="*90)

def main():
    """Train all models sequentially"""
    
    print_header("QR-SHIELD AI: COMPLETE MODEL TRAINING PIPELINE")
    print(f"\n🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    results_summary = {}
    training_times = {}
    
    # ========== Model 1: SVM Baseline ==========
    print_header("MODEL 1/6: SVM CLASSIFIER")
    model_start = time.time()
    try:
        svm_model, svm_metrics = train_svm_pipeline()
        results_summary['SVM'] = svm_metrics
        training_times['SVM'] = time.time() - model_start
        print(f"\n✅ SVM training completed! ({training_times['SVM']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ SVM training failed: {e}")
        results_summary['SVM'] = None
    
    # ========== Model 2: Basic CNN ==========
    print_header("MODEL 2/6: BASIC CNN")
    model_start = time.time()
    try:
        cnn_trainer, cnn_metrics = train_cnn_pipeline()
        results_summary['Basic CNN'] = cnn_metrics
        training_times['Basic CNN'] = time.time() - model_start
        print(f"\n✅ CNN training completed! ({training_times['Basic CNN']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ CNN training failed: {e}")
        results_summary['Basic CNN'] = None
    
    # ========== Model 3: ResNet50 ==========
    print_header("MODEL 3/6: RESNET50")
    model_start = time.time()
    try:
        resnet_trainer, resnet_metrics = train_resnet_pipeline()
        results_summary['ResNet50'] = resnet_metrics
        training_times['ResNet50'] = time.time() - model_start
        print(f"\n✅ ResNet50 training completed! ({training_times['ResNet50']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ ResNet50 training failed: {e}")
        results_summary['ResNet50'] = None
    
    # ========== Model 4: EfficientNet-B0 ==========
    print_header("MODEL 4/6: EFFICIENTNET-B0")
    model_start = time.time()
    try:
        eff_trainer, eff_metrics = train_efficientnet_pipeline()
        results_summary['EfficientNet-B0'] = eff_metrics
        training_times['EfficientNet-B0'] = time.time() - model_start
        print(f"\n✅ EfficientNet training completed! ({training_times['EfficientNet-B0']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ EfficientNet training failed: {e}")
        results_summary['EfficientNet-B0'] = None
    
    # ========== Model 5: Vision Transformer ==========
    print_header("MODEL 5/6: VISION TRANSFORMER")
    model_start = time.time()
    try:
        vit_classifier, vit_metrics = train_vit_pipeline()
        results_summary['Vision Transformer'] = vit_metrics
        training_times['Vision Transformer'] = time.time() - model_start
        print(f"\n✅ ViT training completed! ({training_times['Vision Transformer']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ ViT training failed: {e}")
        results_summary['Vision Transformer'] = None
    
    # ========== Model 6: Hybrid CNN-ViT ==========
    print_header("MODEL 6/6: HYBRID CNN-VIT")
    model_start = time.time()
    try:
        hybrid_trainer, hybrid_metrics = train_hybrid_pipeline()
        results_summary['Hybrid CNN-ViT'] = hybrid_metrics
        training_times['Hybrid CNN-ViT'] = time.time() - model_start
        print(f"\n✅ Hybrid CNN-ViT training completed! ({training_times['Hybrid CNN-ViT']/60:.1f} minutes)")
    except Exception as e:
        print(f"\n❌ Hybrid CNN-ViT training failed: {e}")
        results_summary['Hybrid CNN-ViT'] = None
    
    # ========== Final Comparison ==========
    print_header("GENERATING COMPREHENSIVE COMPARISON")
    try:
        create_comprehensive_comparison()
        print("\n✅ Comparison visualization generated!")
    except Exception as e:
        print(f"\n❌ Comparison generation failed: {e}")
    
    # ========== Training Summary ==========
    end_time = time.time()
    total_time = end_time - start_time
    
    print_header("TRAINING SUMMARY")
    
    print(f"\n⏱️  Total Training Time: {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)")
    print(f"🕐 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Count successful models
    successful_models = sum(1 for v in results_summary.values() if v is not None)
    print(f"\n📊 Models Successfully Trained: {successful_models}/6")
    
    # Individual training times
    if training_times:
        print("\n⏱️  Individual Training Times:")
        for model_name, train_time in training_times.items():
            print(f"   • {model_name}: {train_time/60:.1f} minutes")
    
    # Results
    print("\n📈 Final Results:")
    sorted_results = sorted(
        [(name, metrics) for name, metrics in results_summary.items() if metrics is not None],
        key=lambda x: x[1]['accuracy'],
        reverse=True
    )
    
    for i, (model_name, metrics) in enumerate(sorted_results, 1):
        medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}️⃣"
        print(f"\n{medal} {model_name}:")
        print(f"   Accuracy:  {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall:    {metrics['recall']:.4f}")
        print(f"   F1-Score:  {metrics['f1_score']:.4f}")
    
    # Perfect recall models
    perfect_recall = [name for name, metrics in results_summary.items() 
                     if metrics and metrics['recall'] == 1.0]
    if perfect_recall:
        print("\n✅ Perfect Fake Detection (100% Recall):")
        for model in perfect_recall:
            print(f"   • {model}")
    
    print("\n📁 Saved Models:")
    print("   • models/svm_baseline.pkl")
    print("   • models/cnn_baseline_best.pth")
    print("   • models/resnet50_best.pth")
    print("   • models/efficientnet_best.pth")
    print("   • models/vit_best/")
    print("   • models/hybrid_cnn_vit_best.pth")
    
    print("\n📊 Visualization Files:")
    print("   • results/comprehensive_model_comparison.png")
    print("   • results/svm_confusion_matrix.png")
    print("   • results/cnn_confusion_matrix.png")
    print("   • results/resnet_confusion_matrix.png")
    print("   • results/efficientnet_confusion_matrix.png")
    print("   • results/vit_confusion_matrix.png")
    print("   • results/hybrid_confusion_matrix.png")
    print("   • results/*_training_history.png")
    
    print("\n📄 Results Files:")
    print("   • results/final_comparison_summary.json")
    print("   • results/*_results.json")
    print("   • results/*_history.json")
    
    print_header("✅ TRAINING PIPELINE COMPLETE!")
    
    if successful_models == 6:
        print("\n🎉 All 6 models trained successfully!")
        print("🚀 Ready for deployment!")
    else:
        print(f"\n⚠️  {6 - successful_models} model(s) failed. Check logs above.")
    
    print()

if __name__ == "__main__":
    print("\n" + "="*90)
    print("QR Shield AI - Comprehensive Model Training".center(90))
    print("Train all 6 models: SVM → CNN → ResNet50 → EfficientNet → ViT → Hybrid".center(90))
    print("="*90)
    print("\n⚠️  WARNING: This will take several hours to complete!")
    print("   Estimated time: 8-12 hours on CPU")
    print("\n💡 TIP: Run with 'nohup python train_all_models.py > training.log 2>&1 &'")
    print("   to continue training in background\n")
    
    try:
        user_input = input("Do you want to proceed? (yes/no): ").strip().lower()
        if user_input in ['yes', 'y']:
            print("\n🚀 Starting training pipeline...\n")
            main()
        else:
            print("\n❌ Training cancelled by user.")
    except KeyboardInterrupt:
        print("\n\n❌ Training interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
