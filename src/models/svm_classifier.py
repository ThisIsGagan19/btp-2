"""
QR Shield AI - SVM Classifier
Support Vector Machine baseline for QR code classification
"""

import numpy as np
import cv2
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from tqdm import tqdm
import joblib

class SVMQRClassifier:
    """SVM-based QR Code classifier"""
    
    def __init__(self, kernel='rbf', C=1.0, gamma='scale'):
        """
        Initialize SVM classifier
        
        Args:
            kernel: 'linear', 'rbf', 'poly', or 'sigmoid'
            C: Regularization parameter
            gamma: Kernel coefficient
        """
        self.model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            probability=True,  # Enable probability estimates
            random_state=42
        )
        self.history = {}
    
    def load_images_from_directory(self, directory, target_size=(128, 128)):
        """
        Load and flatten images from directory
        
        Args:
            directory: Path to image directory
            target_size: Resize dimensions
        
        Returns:
            Flattened image array
        """
        images = []
        image_files = list(Path(directory).glob('*.png'))
        
        for img_path in tqdm(image_files, desc=f"  Loading {Path(directory).name}", leave=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, target_size)
                img = img.flatten()  # Flatten to 1D array
                img = img / 255.0  # Normalize
                images.append(img)
        
        return np.array(images)
    
    def prepare_data(self, base_path='dataset/processed'):
        """
        Prepare training and testing data
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n📊 Preparing data for SVM...")
        
        # Load training data
        print("\n1️⃣ Loading training data...")
        train_genuine = self.load_images_from_directory(
            f'{base_path}/train/genuine'
        )
        train_fake = self.load_images_from_directory(
            f'{base_path}/train/fake'
        )
        
        # Load testing data
        print("\n2️⃣ Loading testing data...")
        test_genuine = self.load_images_from_directory(
            f'{base_path}/test/genuine'
        )
        test_fake = self.load_images_from_directory(
            f'{base_path}/test/fake'
        )
        
        # Combine and create labels
        X_train = np.vstack([train_genuine, train_fake])
        y_train = np.array([0] * len(train_genuine) + [1] * len(train_fake))
        
        X_test = np.vstack([test_genuine, test_fake])
        y_test = np.array([0] * len(test_genuine) + [1] * len(test_fake))
        
        print(f"\n✅ Data prepared:")
        print(f"   - Training samples: {len(X_train)}")
        print(f"   - Testing samples: {len(X_test)}")
        print(f"   - Feature dimensions: {X_train.shape[1]}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train):
        """
        Train the SVM model
        """
        print("\n🚀 Training SVM classifier...")
        self.model.fit(X_train, y_train)
        
        # Training accuracy
        train_pred = self.model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)
        
        print(f"✅ Training completed!")
        print(f"   - Training Accuracy: {train_acc:.4f}")
        
        self.history['train_accuracy'] = train_acc
    
    def hyperparameter_tuning(self, X_train, y_train):
        """
        Perform hyperparameter tuning using GridSearchCV
        """
        print("\n🔧 Performing hyperparameter tuning...")
        
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf', 'linear', 'poly']
        }
        
        grid_search = GridSearchCV(
            SVC(probability=True, random_state=42),
            param_grid,
            cv=3,
            scoring='accuracy',
            verbose=2,
            n_jobs=-1
        )
        
        # Use subset for faster tuning
        subset_size = min(1000, len(X_train))
        indices = np.random.choice(len(X_train), subset_size, replace=False)
        
        grid_search.fit(X_train[indices], y_train[indices])
        
        print(f"\n✅ Best parameters found:")
        print(f"   {grid_search.best_params_}")
        print(f"   Best CV accuracy: {grid_search.best_score_:.4f}")
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        return grid_search.best_params_
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        """
        print("\n📈 Evaluating SVM model...")
        
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Store results
        self.history.update({
            'test_accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': y_pred,
            'true_labels': y_test,
            'probabilities': y_pred_proba
        })
        
        print(f"\n✅ Evaluation Results:")
        print(f"   - Accuracy:  {accuracy:.4f}")
        print(f"   - Precision: {precision:.4f}")
        print(f"   - Recall:    {recall:.4f}")
        print(f"   - F1-Score:  {f1:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def plot_confusion_matrix(self, save_path='results/svm_confusion_matrix.png'):
        """
        Plot confusion matrix
        """
        cm = confusion_matrix(
            self.history['true_labels'],
            self.history['predictions']
        )
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=['Genuine', 'Fake'],
            yticklabels=['Genuine', 'Fake'],
            cbar_kws={'label': 'Count'}
        )
        plt.title('SVM Confusion Matrix\nTest Accuracy: {:.2f}%'.format(
            self.history['test_accuracy'] * 100
        ), fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontweight='bold')
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to: {save_path}")
        plt.close()
    
    def print_classification_report(self):
        """
        Print detailed classification report
        """
        report = classification_report(
            self.history['true_labels'],
            self.history['predictions'],
            target_names=['Genuine', 'Fake'],
            digits=4
        )
        
        print("\n" + "=" * 60)
        print("CLASSIFICATION REPORT")
        print("=" * 60)
        print(report)
    
    def save_model(self, filepath='models/svm_baseline.pkl'):
        """
        Save trained model to disk
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"✅ Model saved to: {filepath}")
    
    def load_model(self, filepath='models/svm_baseline.pkl'):
        """
        Load trained model from disk
        """
        self.model = joblib.load(filepath)
        print(f"✅ Model loaded from: {filepath}")

# Main training pipeline
def train_svm_pipeline():
    """
    Complete SVM training pipeline
    """
    print("=" * 70)
    print("SVM QR CODE CLASSIFIER - TRAINING PIPELINE")
    print("=" * 70)
    
    # Initialize classifier
    svm_clf = SVMQRClassifier(kernel='rbf', C=10, gamma='scale')
    
    # Prepare data
    X_train, X_test, y_train, y_test = svm_clf.prepare_data()
    
    # Optional: Hyperparameter tuning (comment out if you want to skip)
    # best_params = svm_clf.hyperparameter_tuning(X_train, y_train)
    
    # Train model
    svm_clf.train(X_train, y_train)
    
    # Evaluate
    metrics = svm_clf.evaluate(X_test, y_test)
    
    # Generate visualizations
    svm_clf.plot_confusion_matrix()
    svm_clf.print_classification_report()
    
    # Save model
    svm_clf.save_model('models/svm_baseline.pkl')
    
    print("\n" + "=" * 70)
    print("✅ SVM TRAINING COMPLETE!")
    print("=" * 70)
    
    return svm_clf, metrics

# Run if executed directly
if __name__ == "__main__":
    svm_model, results = train_svm_pipeline()
