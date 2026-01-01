#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED NEUROSURG PIPELINE - SETUP SCRIPT
# ═══════════════════════════════════════════════════════════════════════════════
#
# One-command setup for the integrated NeurosurgGuide + Image Pipeline
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# ═══════════════════════════════════════════════════════════════════════════════

set -e  # Exit on error

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                                                           ║"
echo "║     UNIFIED NEUROSURG PIPELINE - SETUP                    ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
echo ""

# ─────────────────────────────────────────────────────────────────────────────
# CHECK PREREQUISITES
# ─────────────────────────────────────────────────────────────────────────────

echo "Checking prerequisites..."

# Node.js
if ! command -v node &> /dev/null; then
    echo "❌ Node.js not found. Please install Node.js 18+"
    echo "   https://nodejs.org/"
    exit 1
fi

NODE_VERSION=$(node -v | cut -d'v' -f2 | cut -d'.' -f1)
if [ "$NODE_VERSION" -lt 18 ]; then
    echo "❌ Node.js version must be 18+. Found: $(node -v)"
    exit 1
fi
echo "✓ Node.js $(node -v)"

# Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.10+"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(sys.version_info.minor)')
if [ "$PYTHON_VERSION" -lt 10 ]; then
    echo "❌ Python version must be 3.10+. Found: $(python3 --version)"
    exit 1
fi
echo "✓ Python $(python3 --version)"

# pip
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 not found"
    exit 1
fi
echo "✓ pip3 available"

echo ""

# ─────────────────────────────────────────────────────────────────────────────
# INSTALL NODE.JS DEPENDENCIES
# ─────────────────────────────────────────────────────────────────────────────

echo "Installing Node.js dependencies..."
npm install

echo "Installing Playwright browser..."
npx playwright install chromium

echo "✓ Node.js dependencies installed"
echo ""

# ─────────────────────────────────────────────────────────────────────────────
# INSTALL PYTHON DEPENDENCIES
# ─────────────────────────────────────────────────────────────────────────────

echo "Installing Python dependencies..."

# Check if we need --break-system-packages (Python 3.11+)
if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>/dev/null; then
    pip3 install -r requirements.txt --break-system-packages
else
    pip3 install -r requirements.txt
fi

echo "✓ Python dependencies installed"
echo ""

# ─────────────────────────────────────────────────────────────────────────────
# CREATE DIRECTORIES
# ─────────────────────────────────────────────────────────────────────────────

echo "Creating directories..."
mkdir -p image_library/{atlas,rhoton,sketchfab,pmc}
mkdir -p output
mkdir -p temp
mkdir -p src/js

echo "✓ Directories created"
echo ""

# ─────────────────────────────────────────────────────────────────────────────
# CHECK API KEYS
# ─────────────────────────────────────────────────────────────────────────────

echo "Checking API keys..."

MISSING_KEYS=""

if [ -z "$ANTHROPIC_API_KEY" ]; then
    MISSING_KEYS="${MISSING_KEYS}ANTHROPIC_API_KEY "
fi

if [ -n "$MISSING_KEYS" ]; then
    echo ""
    echo "⚠  Missing API keys: $MISSING_KEYS"
    echo ""
    echo "   Set them before running the pipeline:"
    echo ""
    if [[ "$MISSING_KEYS" == *"ANTHROPIC_API_KEY"* ]]; then
        echo "   export ANTHROPIC_API_KEY='your-key-here'"
    fi
    echo ""
    echo "   Or add to ~/.bashrc or ~/.zshrc for persistence"
else
    echo "✓ All required API keys found"
fi

echo ""

# ─────────────────────────────────────────────────────────────────────────────
# DONE
# ─────────────────────────────────────────────────────────────────────────────

echo "╔═══════════════════════════════════════════════════════════╗"
echo "║                   SETUP COMPLETE                          ║"
echo "╠═══════════════════════════════════════════════════════════╣"
echo "║                                                           ║"
echo "║  Next steps:                                              ║"
echo "║                                                           ║"
echo "║  1. Build image library (run once, ~30-60 min):          ║"
echo "║     node scripts/01_build_library.js                      ║"
echo "║                                                           ║"
echo "║  2. Index with BiomedCLIP (run once, ~10-15 min):        ║"
echo "║     python scripts/02_index_library.py                    ║"
echo "║                                                           ║"
echo "║  3. Generate chapters (per procedure, ~3-5 min):         ║"
echo "║     python scripts/03_generate_chapter.py \\              ║"
echo "║       --topic \"Pterional Craniotomy\"                      ║"
echo "║                                                           ║"
echo "║  Quick test (skip library build):                         ║"
echo "║     python scripts/03_generate_chapter.py \\              ║"
echo "║       --topic \"ACDF C5-C6\" --no-scraping                  ║"
echo "║                                                           ║"
echo "╚═══════════════════════════════════════════════════════════╝"
