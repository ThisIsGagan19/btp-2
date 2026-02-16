"""
QR Shield AI - Baseline Training Runner
Train both SVM and CNN baselines with optimized settings
"""

import sys
import json
from pathlib import Path

# Import model training functions
sys.path.insert(0, str(Path(__file__).parent))
from models.svm_classifier import SVMQRClassifier
from models.cnn_baseline import BasicCNN, CNNTrainer
from compare_models import compare_baseline_models

def train_all_baselines():
    """
    Train both SVM and CNN baseline models
    """
    print("=" * 70)  
    print("BASELINE MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    # Check if SVM already trained
    svm_model_path = Path('models/svm_baseline.pkl')
    svm_results_path = Path('results/svm_results.json')
    
    if svm_model_path.exists() and svm_results_path.exists():
        print("\n✅ SVM model already trained. Loading results...")
        with open(svm_results_path, 'r') as f:
            svm_metrics = json.load(f)
        print(f"   SVM Test Accuracy: {svm_metrics['accuracy']:.4f}")
    else:
        print("\n🔹 Training SVM Classifier...")
        print("-" * 70)
        
        svm_clf = SVMQRClassifier(kernel='rbf', C=10, gamma='scale')
        X_train, X_test, y_train, y_test = svm_clf.prepare_data()
        svm_clf.train(X_train, y_train)
        svm_metrics = svm_clf.evaluate(X_test, y_test)
        svm_clf.plot_confusion_matrix()
        svm_clf.print_classification_report()
        svm_clf.save_model()
        
        # Save results
        with open('results/svm_results.json', 'w') as f:
            json.dump(svm_metrics, f, indent=4)
    
    # Check if CNN already trained
    cnn_model_path = Path('models/cnn_baseline_best.pth')
    cnn_results_path = Path('results/cnn_results.json')
    
    if cnn_model_path.exists() and cnn_results_path.exists():
        print("\n✅ CNN model already trained. Loading results...")
        with open(cnn_results_path, 'r') as f:
            cnn_metrics = json.load(f)
        print(f"   CNN Test Accuracy: {cnn_metrics['accuracy']:.4f}")
    else:
        print("\n🔹 Training CNN Baseline...")
        print("-" * 70)
        
        model = BasicCNN(num_classes=2, dropout_rate=0.5)
        trainer = CNNTrainer(model)
        train_loader, test_loader = trainer.prepare_dataloaders(batch_size=32, num_workers=2)
        
        # Train with fewer epochs for CPU (10 instead of 50)
        print("📝 Note: Using 10 epochs for faster CPU training")
        trainer.train(train_loader, test_loader, epochs=10, lr=0.001)
        
        # Load best model and evaluate
        import torch
        model.load_state_dict(torch.load('models/cnn_baseline_best.pth'))
        trainer.model = model
        
        cnn_metrics = trainer.evaluate(test_loader)
        trainer.plot_training_history()
        trainer.plot_confusion_matrix(cnn_metrics)
        trainer.print_classification_report(cnn_metrics)
        
        # Save results
        with open('results/cnn_results.json', 'w') as f:
            json.dump({
                'accuracy': cnn_metrics['accuracy'],
                'precision': cnn_metrics['precision'],
                'recall': cnn_metrics['recall'],
                'f1_score': cnn_metrics['f1_score']
            }, f, indent=4)
    
    # Compare models
    print("\n🔹 Comparing Models...")
    print("-" * 70)
    compare_baseline_models(svm_metrics, cnn_metrics)
    
    print("\n" + "=" * 70)
    print("✅ BASELINE TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\n📊 Final Results:")
    print(f"   SVM  - Accuracy: {svm_metrics['accuracy']:.4f}")
    print(f"   CNN  - Accuracy: {cnn_metrics['accuracy']:.4f}")
    print(f"\n📁 Saved Models:")
    print(f"   - models/svm_baseline.pkl")
    print(f"   - models/cnn_baseline_best.pth")
    print(f"\n📊 Saved Results:")
    print(f"   - results/svm_confusion_matrix.png")
    print(f"   - results/cnn_confusion_matrix.png")
    print(f"   - results/cnn_training_history.png")
    print(f"   - results/model_comparison.png")

if __name__ == "__main__":
    train_all_baselines()
