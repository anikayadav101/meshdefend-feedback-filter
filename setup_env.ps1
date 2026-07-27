# setup_env.ps1 — bootstrap the feedback-filter pipeline on Windows (PowerShell)
# Run with:  .\setup_env.ps1
# If blocked by execution policy:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
$ErrorActionPreference = "Stop"

# ── 1. Virtual environment ───────────────────────────────────────────────────
Write-Host "→ Creating virtual environment (.venv)..."
python -m venv .venv

Write-Host "→ Activating virtual environment..."
.\.venv\Scripts\Activate.ps1

# ── 2. Dependencies ──────────────────────────────────────────────────────────
Write-Host "→ Upgrading pip..."
pip install --upgrade pip --quiet

Write-Host "→ Installing requirements.txt..."
pip install -r requirements.txt --quiet
Write-Host "  ✓ Dependencies installed"

# ── 3. Environment file ──────────────────────────────────────────────────────
if (-Not (Test-Path ".env")) {
    Copy-Item ".env.template" ".env"
    Write-Host "  ✓ .env created from template — add your ANTHROPIC_API_KEY before running"
} else {
    Write-Host "  ✓ .env already exists — skipping"
}

# ── 4. Project directories ───────────────────────────────────────────────────
Write-Host "→ Creating project directories..."
@("input", "src", "tests") | ForEach-Object {
    New-Item -ItemType Directory -Force -Path $_ | Out-Null
}
# Placeholder files so git tracks the empty folders
"" | Out-File -FilePath "input\.gitkeep"  -Encoding utf8 -NoNewline
"" | Out-File -FilePath "src\__init__.py" -Encoding utf8 -NoNewline
"" | Out-File -FilePath "tests\__init__.py" -Encoding utf8 -NoNewline
Write-Host "  ✓ /input, /src, /tests ready"

# ── 5. Done ──────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "Setup complete. Next steps:"
Write-Host "  1. Edit .env and set ANTHROPIC_API_KEY"
Write-Host "  2. Drop feedback files into \input"
Write-Host "  3. Run tests:  pytest tests\ -v"
Write-Host ""
Write-Host "To activate the environment in a new shell:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
