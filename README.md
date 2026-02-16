# QR Shield AI - Advanced QR Code Tamper Detection System

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive AI-powered system for detecting tampered QR codes using 6 different deep learning architectures, achieving up to **99.88% accuracy**.

## 🎯 Project Overview

QR Shield AI is a complete machine learning pipeline that trains and compares multiple models for QR code tamper detection, from classical ML (SVM) to state-of-the-art Vision Transformers.

### **Key Results**

| Model | Accuracy | Recall | Size | Best For |
|-------|----------|--------|------|----------|
| **Vision Transformer** | **99.88%** | 100% | 327 MB | Cloud/Server |
| **Basic CNN** | **99.12%** | 100% | **409 KB** | **Mobile/Edge** ⭐ |
| SVM | 95.37% | 97.71% | 155 MB | Baseline |
| Hybrid CNN-ViT | 89.62% | 99.29% | 85 MB | Research |
| ResNet50 | 87.50% | 100% | 94 MB | - |
| EfficientNet-B0 | 83.88% | 93.29% | 18 MB | Constrained |

**✅ Perfect Fake Detection:** Vision Transformer, Basic CNN, and ResNet50 achieve 100% recall

---

## 📁 Project Structure

```
qr-shield-ai/
├── dataset/                    # 2.7 GB QR code dataset
│   ├── genuine/               # 500 original QR codes
│   ├── fake/                  # 3,500 tampered QR codes
│   └── processed/             # Train/test/val splits
│
├── models/                    # Trained models
│   ├── svm_baseline.pkl       # 155 MB
│   ├── cnn_baseline_best.pth  # 409 KB ⭐
│   ├── resnet50_best.pth      # 94 MB
│   ├── efficientnet_best.pth  # 18 MB
│   ├── vit_best/              # 327 MB
│   └── hybrid_cnn_vit_best.pth # 85 MB
│
├── results/                   # Visualizations & metrics
│   ├── comprehensive_model_comparison.png
│   ├── *_confusion_matrix.png
│   ├── *_training_history.png
│   └── *_results.json
│
├── src/                       # Source code
│   ├── data_analysis.py
│   ├── data_preprocessing.py
│   ├── data_augmentation.py
│   ├── compare_all_models.py
│   └── models/                # Model implementations
│       ├── svm_classifier.py
│       ├── cnn_baseline.py
│       ├── resnet_model.py
│       ├── efficientnet_model.py
│       ├── vit_model.py
│       └── hybrid_cnn_vit.py
│
└── train_all_models.py        # Master training script
```

---

## 🚀 Quick Start

### **Prerequisites**

```bash
Python 3.9+
PyTorch 2.0+
torchvision
transformers
opencv-python
scikit-learn
matplotlib
seaborn
tqdm
```

### **Installation**

```bash
# Clone repository
git clone https://github.com/yourusername/qr-shield-ai.git
cd qr-shield-ai

# Install dependencies
pip install -r requirements.txt
```

### **Train All Models**

```bash
# Train all 6 models (8-12 hours on CPU)
python train_all_models.py

# Or train individual models
python src/models/cnn_baseline.py
python src/models/vit_model.py
```

### **Generate Comparison**

```bash
python src/compare_all_models.py
```

---

## 📊 Model Architectures

### **1. Vision Transformer (99.88%)**
- Pre-trained ViT-Base-Patch16-224
- 85.8M parameters
- Transfer learning from ImageNet
- **Best accuracy**

### **2. Basic CNN (99.12%)**
- Custom 3-layer CNN
- 300K parameters
- Trained from scratch
- **Best for deployment** (409 KB)

### **3. SVM (95.37%)**
- RBF kernel
- 16,384 features
- Strong classical baseline

### **4. Hybrid CNN-ViT (89.62%)**
- CNN backbone + Transformer encoder
- 22.3M parameters
- Novel architecture

### **5. ResNet50 (87.50%)**
- 50-layer residual network
- 24.7M parameters
- Trained from scratch

### **6. EfficientNet-B0 (83.88%)**
- Compound scaling
- 4.7M parameters
- Most parameter-efficient

---

## 💡 Usage Examples

### **Load and Use Trained Model**

```python
import torch
from src.models.cnn_baseline import CNNBaseline

# Load model
model = CNNBaseline(num_classes=2)
model.load_state_dict(torch.load('models/cnn_baseline_best.pth'))
model.eval()

# Predict
import cv2
from torchvision import transforms

img = cv2.imread('path/to/qr_code.png')
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

img_tensor = transform(img).unsqueeze(0)
output = model(img_tensor)
prediction = torch.argmax(output, dim=1).item()

print("Genuine" if prediction == 0 else "Fake")
```

### **Deploy as REST API**

```python
from fastapi import FastAPI, UploadFile
import torch

app = FastAPI()
model = load_model()

@app.post("/verify-qr")
async def verify_qr(file: UploadFile):
    image = await file.read()
    prediction = model.predict(image)
    return {
        "is_genuine": prediction == 0,
        "confidence": float(confidence)
    }
```

---

## 📈 Performance Comparison

![Model Comparison](results/comprehensive_model_comparison.png)

### **Key Insights**

✅ **Simple beats complex** for small datasets (4K images)  
✅ **Transfer learning critical** for deep models (+12% accuracy)  
✅ **3 models achieve perfect recall** (100% fake detection)  
✅ **800x size difference** between best models (ViT: 327MB vs CNN: 409KB)

---

## 🎯 Deployment Recommendations

### **Mobile App**
Use **Basic CNN** (409 KB)
- Ultra-lightweight
- 99.12% accuracy
- TensorFlow Lite compatible

### **Cloud API**
Use **Vision Transformer** (327 MB)
- Maximum accuracy (99.88%)
- Only 1 error in 800 images
- Perfect fake detection

### **Ensemble**
Combine **ViT + CNN**
- Vote if both agree
- Flag for review if disagree
- Potential >99.9% accuracy

---

## 📊 Dataset

- **4,000 QR codes** total
- **500 genuine** UPI payment QR codes
- **3,500 tampered** using 7 techniques:
  1. Pixel manipulation
  2. Color inversion
  3. Gaussian noise
  4. Blurring
  5. Cropping
  6. Rotation
  7. Compression artifacts

**Splits:**
- Training: 4,550 (with augmentation)
- Testing: 800
- Validation: 400

---

## 🔬 Training Details

### **Data Augmentation**
- Random rotation (±15°)
- Random cropping & resizing
- Horizontal/vertical flips
- Color jittering
- Gaussian noise & blur

### **Optimization**
- AdamW optimizer
- Cosine annealing scheduler
- Early stopping (patience=5-10)
- Dropout (0.4-0.5)
- Label smoothing (0.1)

### **Training Times (CPU)**
- SVM: ~5 minutes
- Basic CNN: ~15 minutes
- ResNet50: ~2 hours
- EfficientNet: ~1.5 hours
- ViT: ~2.5 hours
- Hybrid: ~3.5 hours

**Total: ~10-12 hours**

---

## 📄 Results Files

All results saved in `results/` directory:

- `comprehensive_model_comparison.png` - 6-panel comparison
- `final_comparison_summary.json` - Complete metrics
- `*_confusion_matrix.png` - Per-model confusion matrices
- `*_training_history.png` - Training curves
- `*_results.json` - Test set metrics

---

## 🎓 Key Learnings

1. **Task-specific design beats complexity**
   - Basic CNN (300K params) > ResNet50 (24.7M params)

2. **Transfer learning is critical**
   - ViT (pre-trained): 99.88%
   - Similar models (scratch): 87-89%

3. **Perfect recall achievable**
   - 3 models: 100% fake detection
   - Zero false negatives = Perfect security

4. **Deployment trade-offs**
   - Accuracy: ViT (99.88%)
   - Efficiency: CNN (99.12%, 409KB)

---

## 🚀 Future Work

- [ ] Collect 10K+ real-world QR codes
- [ ] Fine-tune ResNet/EfficientNet with pre-training
- [ ] Implement ensemble voting system
- [ ] Deploy to mobile (TensorFlow Lite)
- [ ] Add explainability (Grad-CAM)
- [ ] Real-time video QR scanning

---

## 🤝 Contributing

Contributions welcome! Please feel free to submit a Pull Request.

---

## 📝 License

MIT License - see LICENSE file for details

---

## 📧 Contact

For questions or collaboration:
- Email: your.email@example.com
- GitHub: [@yourusername](https://github.com/yourusername)

---

## 🙏 Acknowledgments

- PyTorch team for excellent framework
- HuggingFace for Vision Transformer implementation
- scikit-learn for classical ML tools

---

**⭐ If you find this useful, please star the repository!**
# qr-shield-ai
