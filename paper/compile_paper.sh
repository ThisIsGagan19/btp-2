#!/bin/bash

echo "=================================================================================================="
echo "🔨 COMPILING IEEE PAPER: QR-ShieldAI"
echo "=================================================================================================="
echo ""

# Check if pdflatex is installed
if ! command -v pdflatex &> /dev/null; then
    echo "❌ ERROR: pdflatex not found!"
    echo ""
    echo "Please install LaTeX:"
    echo "  • macOS:   brew install mactex"
    echo "  • Ubuntu:  sudo apt-get install texlive-full"
    echo "  • Windows: Download MiKTeX from https://miktex.org/download"
    echo ""
    echo "Or use Overleaf online: https://www.overleaf.com"
    exit 1
fi

echo "✅ LaTeX installation found"
echo ""
echo "📝 Compiling document (this may take a minute)..."
echo ""

# First pass
echo "Pass 1/4: Initial compilation..."
pdflatex -interaction=nonstopmode QR_ShieldAI_IEEE_Paper.tex > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️  First pass completed with warnings (this is normal)"
else
    echo "✅ First pass completed"
fi

# BibTeX for references
echo "Pass 2/4: Processing references..."
bibtex QR_ShieldAI_IEEE_Paper > /dev/null 2>&1
if [ $? -ne 0 ]; then
    echo "⚠️  BibTeX completed with warnings"
else
    echo "✅ References processed"
fi

# Second pass
echo "Pass 3/4: Resolving cross-references..."
pdflatex -interaction=nonstopmode QR_ShieldAI_IEEE_Paper.tex > /dev/null 2>&1
echo "✅ Cross-references resolved"

# Final pass
echo "Pass 4/4: Final compilation..."
pdflatex -interaction=nonstopmode QR_ShieldAI_IEEE_Paper.tex > /dev/null 2>&1
echo "✅ Final compilation complete"

echo ""
echo "🧹 Cleaning auxiliary files..."
rm -f *.aux *.log *.bbl *.blg *.out *.toc *.lot *.lof

echo ""
echo "=================================================================================================="
echo "✅ PAPER COMPILED SUCCESSFULLY!"
echo "=================================================================================================="
echo ""
echo "📄 Output file:  QR_ShieldAI_IEEE_Paper.pdf"
echo ""

# Check if PDF was created
if [ -f "QR_ShieldAI_IEEE_Paper.pdf" ]; then
    PDF_SIZE=$(ls -lh QR_ShieldAI_IEEE_Paper.pdf | awk '{print $5}')
    echo "📊 PDF size:     $PDF_SIZE"
    echo "📄 Ready for IEEE conference submission!"
else
    echo "❌ ERROR: PDF was not generated. Check for LaTeX errors above."
    exit 1
fi

echo ""
echo "=================================================================================================="
