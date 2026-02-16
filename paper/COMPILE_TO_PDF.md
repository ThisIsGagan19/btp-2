# How to Compile QR-ShieldAI IEEE Paper to PDF

## ⚠️ LaTeX Not Installed Locally

Your system doesn't have LaTeX/pdflatex installed. Here are 3 ways to compile the paper to PDF:

---

## ✅ **OPTION 1: Overleaf (RECOMMENDED - Easiest)**

**This is the BEST option - no installation needed!**

### Steps:

1. **Go to Overleaf** (free account):
   - Visit: https://www.overleaf.com

2. **Create New Project:**
   - Click "New Project" → "Upload Project"
   - Upload the `paper/` folder as a ZIP

3. **Or manually upload files:**
   - Create new project → "Blank Paper"
   - Upload these files:
     - `QR_ShieldAI_IEEE_Paper_FINAL.tex`
     - All files from `figures/` folder:
       - `confusion_comparison.png`
       - `model_complexity.png`
       - `hybrid_architecture.png`
       - `transfer_learning_impact.png`
       - `vit_confusion_matrix.png`
       - `comprehensive_model_comparison.png`

4. **Compile:**
   - Overleaf will automatically compile
   - Click "Recompile" if needed
   - Download PDF from "Download PDF" button

---

## 📦 **OPTION 2: Create ZIP for Overleaf Upload**

I can create a ZIP file with all necessary files:

```bash
cd /Users/gagan/qr-shield-ai/paper
zip -r QR_ShieldAI_Paper.zip QR_ShieldAI_IEEE_Paper_FINAL.tex figures/
```

Then upload `QR_ShieldAI_Paper.zip` to Overleaf!

---

## 💻 **OPTION 3: Install LaTeX Locally**

### For macOS (your system):

**Install MacTeX (large, ~4 GB):**
```bash
brew install --cask mactex
```

**OR install BasicTeX (smaller, ~100 MB):**
```bash
brew install --cask basictex
# Then install required packages:
sudo tlmgr install collection-fontsrecommended
sudo tlmgr install collection-latexextra
sudo tlmgr install ieeetran
```

**After installation, compile:**
```bash
cd /Users/gagan/qr-shield-ai/paper
pdflatex QR_ShieldAI_IEEE_Paper_FINAL.tex
bibtex QR_ShieldAI_IEEE_Paper_FINAL
pdflatex QR_ShieldAI_IEEE_Paper_FINAL.tex
pdflatex QR_ShieldAI_IEEE_Paper_FINAL.tex
```

---

## 🌐 **OPTION 4: Online LaTeX Compilers**

Use free online services (no account needed):

1. **LaTeX Base**: https://latexbase.com
2. **Papeeria**: https://papeeria.com  
3. **CoCalc**: https://cocalc.com

Upload `.tex` file and figures, then compile online.

---

## 🎯 **MY RECOMMENDATION**

**Use Overleaf** - it's:
- ✅ Free
- ✅ No installation
- ✅ Cloud-based (access anywhere)
- ✅ Real-time preview
- ✅ Handles all LaTeX packages automatically
- ✅ Can share with co-authors

---

## 📁 **Files You Need**

All files are ready in: `/Users/gagan/qr-shield-ai/paper/`

**Main file:**
- `QR_ShieldAI_IEEE_Paper_FINAL.tex` (16 pages, comprehensive)

**Figures (7 total):**
- `figures/confusion_comparison.png`
- `figures/model_complexity.png`
- `figures/hybrid_architecture.png`
- `figures/transfer_learning_impact.png`
- `figures/vit_confusion_matrix.png`
- `figures/comprehensive_model_comparison.png`
- `figures/hybrid_confusion_matrix.png`

---

## 🚀 **Quick Start - Overleaf Method**

1. Create account at https://www.overleaf.com (free)
2. Click "New Project" → "Blank Project"
3. Delete the default file
4. Upload `QR_ShieldAI_IEEE_Paper_FINAL.tex`
5. Create `figures/` folder in Overleaf
6. Upload all PNG files to `figures/` folder
7. Click "Recompile"
8. Download PDF!

**Time: ~5 minutes**

Would you like me to create a ZIP file for easy Overleaf upload?
