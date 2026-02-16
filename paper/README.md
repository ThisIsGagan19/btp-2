# QR Shield AI - IEEE Research Paper

This directory contains the IEEE-format research paper documenting the QR Shield AI project.

## 📄 Files

- **QR_ShieldAI_IEEE_Paper.tex** - Main LaTeX source file
- **figures/** - Paper figures and visualizations
  - `comprehensive_model_comparison.png` - 6-panel comparison
  - `hybrid_confusion_matrix.png` - Hybrid model confusion matrix
  - `vit_confusion_matrix.png` - ViT confusion matrix

## 📊 Paper Summary

**Title:** QR-ShieldAI: A Comparative Study of Deep Learning Architectures for QR Code Tamper Detection in UPI Payment Systems

**Authors:** Gagan, Dhruv Garg, Kartik Lakra (DTU)

**Key Results:**
- Vision Transformer: **99.875% accuracy** (with ImageNet pre-training)
- Basic CNN: **99.12% accuracy** with only **409 KB** model size
- Transfer learning provides **10-12% accuracy boost** for deep models
- Three models achieve **perfect recall (100%)** for fake detection

## 🔧 Compilation Instructions

### Prerequisites

Install LaTeX distribution:

**macOS:**
```bash
brew install mactex
# Or download from: https://www.tug.org/mactex/
```

**Ubuntu/Debian:**
```bash
sudo apt-get install texlive-full
```

**Windows:**
Download MiKTeX from: https://miktex.org/download

### Compile Paper

```bash
cd paper

# Method 1: Using pdflatex (recommended)
pdflatex QR_ShieldAI_IEEE_Paper.tex
bibtex QR_ShieldAI_IEEE_Paper
pdflatex QR_ShieldAI_IEEE_Paper.tex
pdflatex QR_ShieldAI_IEEE_Paper.tex

# Method 2: Using latexmk (automated)
latexmk -pdf QR_ShieldAI_IEEE_Paper.tex

# Method 3: Online (Overleaf)
# Upload .tex file and figures/ folder to Overleaf
# Compile automatically
```

Output: **QR_ShieldAI_IEEE_Paper.pdf**

## 📝 Paper Structure

### Sections

1. **Abstract** - Overview of problem, approach, and key results
2. **Introduction** - Background, motivation, and contributions
3. **Related Work** - QR security, deep learning, Vision Transformers
4. **Methodology**
   - Dataset construction (4,000 images, 7 tampering techniques)
   - Model architectures (SVM, CNN, ResNet50, EfficientNet, ViT, Hybrid)
   - Training configuration
5. **Experimental Results**
   - Comparative performance (Table I)
   - Transfer learning impact (Table II)
   - Confusion matrices
   - Model size vs. accuracy trade-offs
6. **Discussion**
   - Interpretation of results
   - Practical deployment implications
   - Limitations
7. **Conclusion** - Summary and future work

### Key Contributions

✅ **Comprehensive Comparison** - First systematic evaluation of 6 architectures for QR tamper detection  
✅ **Transfer Learning Analysis** - Demonstrated 10-12% accuracy gap  
✅ **Novel Hybrid Architecture** - Combined CNN + ViT (trained from scratch)  
✅ **Deployment-Ready Models** - ViT for cloud (99.88%), CNN for mobile (99.12%, 409KB)  
✅ **Public Dataset** - 4,000+ QR codes with 7 tampering techniques (to be released)

## 🎯 Key Findings

### 1. Transfer Learning is Critical
- **ViT (pre-trained):** 99.875%
- **ResNet50 (from scratch):** 87.50%
- **Gap:** 12.38%

### 2. Simple Can Beat Complex
- **CNN (300K params):** 99.12%
- **ResNet50 (24.7M params):** 87.50%
- **Hybrid (22.3M params):** 89.62%

For limited datasets, simpler architectures avoid overfitting.

### 3. Perfect Fake Detection
Three models achieved **100% recall**:
- Vision Transformer (99.88% accuracy)
- Basic CNN (99.12% accuracy)
- ResNet50 (87.50% accuracy)

Zero false negatives = Perfect security!

### 4. Deployment Trade-offs

| Scenario | Model | Accuracy | Size | Reason |
|----------|-------|----------|------|--------|
| **Cloud API** | ViT | 99.875% | 327 MB | Maximum accuracy |
| **Mobile App** | CNN | 99.12% | 409 KB | Tiny size, fast |
| **Edge Device** | EfficientNet | 83.88% | 18 MB | Constrained |

## 🔬 Experimental Details

**Dataset:**
- 500 genuine UPI QR codes
- 3,500 tampered (7 techniques × 500)
- 70/20/10 train/test/val split
- 1,750 augmented samples

**Training:**
- PyTorch 2.0.1
- AdamW optimizer
- Cosine annealing LR
- Label smoothing, dropout
- Early stopping

**Hardware:**
- Consumer CPU (Mac M1)
- Training: 5 min (SVM) to 3.5 hours (Hybrid)

## 📚 Citations

The paper properly cites:
- Vision Transformer (Dosovitskiy et al., ICLR 2021)
- ResNet (He et al., CVPR 2016)
- EfficientNet (Tan & Le, ICML 2019)
- Swin Transformer (Liu et al., ICCV 2021)
- UPI specifications (NPCI 2021)
- Related QR security work

## 🌟 Unique Aspects

1. **Honest Reporting** - Paper accurately reports actual results, not expected/idealized
2. **Transfer Learning Focus** - Emphasizes critical importance of pre-training
3. **Practical Insights** - Deployment recommendations for real-world systems
4. **Comprehensive Comparison** - All 6 models evaluated on same dataset
5. **Reproducibility** - Complete methodology, code/models to be released

## 📖 Citation Format

```bibtex
@inproceedings{gagan2025qrshield,
  title={QR-ShieldAI: A Comparative Study of Deep Learning Architectures for QR Code Tamper Detection in UPI Payment Systems},
  author={Gagan and Garg, Dhruv and Lakra, Kartik},
  booktitle={IEEE Conference on [Conference Name]},
  year={2025},
  organization={IEEE}
}
```

## 🎓 Submission Guidelines

For IEEE conference submission:
1. Ensure figures are high-resolution (300+ DPI)
2. Check page limit (typically 6-8 pages for IEEE conferences)
3. Verify all citations have complete information
4. Run spell-check and grammar review
5. Get feedback from advisor before submission
6. Use IEEE PDF eXpress for final PDF generation

## 📧 Contact

For questions about the paper:
- Gagan: 2k22co179@dtu.ac.in
- Dhruv Garg: 2k22co165@dtu.ac.in
- Kartik Lakra: 2k22co233@dtu.ac.in

---

**Note:** This paper presents actual experimental results. The Hybrid CNN-ViT achieved 89.62% accuracy (trained from scratch), not the initially expected 99.7%. This demonstrates the importance of transfer learning for deep architectures with limited data—a valuable research finding in itself!
