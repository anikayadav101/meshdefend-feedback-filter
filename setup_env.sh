#!/usr/bin/env bash
# setup_env.sh — bootstrap the feedback-filter pipeline on macOS / Linux
set -euo pipefail

# ── 1. Virtual environment ───────────────────────────────────────────────────
echo "→ Creating virtual environment (.venv)..."
python3 -m venv .venv

echo "→ Activating virtual environment..."
# shellcheck disable=SC1091
source .venv/bin/activate

# ── 2. Dependencies ──────────────────────────────────────────────────────────
echo "→ Upgrading pip..."
pip install --upgrade pip --quiet

echo "→ Installing requirements.txt..."
pip install -r requirements.txt --quiet
echo "  ✓ Dependencies installed"

# ── 3. Environment file ──────────────────────────────────────────────────────
if [ ! -f .env ]; then
    cp .env.template .env
    echo "  ✓ .env created from template — add your ANTHROPIC_API_KEY before running"
else
    echo "  ✓ .env already exists — skipping"
fi

# ── 4. Project directories ───────────────────────────────────────────────────
echo "→ Creating project directories..."
mkdir -p input src tests
touch input/.gitkeep src/__init__.py tests/__init__.py
echo "  ✓ /input, /src, /tests ready"

# ── 5. Done ──────────────────────────────────────────────────────────────────
echo ""
echo "Setup complete. Next steps:"
echo "  1. Edit .env and set ANTHROPIC_API_KEY"
echo "  2. Drop feedback files into /input"
echo "  3. Run tests:  pytest tests/ -v"
echo ""
echo "To activate the environment in a new shell:"
echo "  source .venv/bin/activate"
