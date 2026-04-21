param(
    [ValidateSet("cpu", "cu121")]
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

$VenvPython = ".\.venv\Scripts\python.exe"

Write-Host "[1/4] Creating virtual environment..."
python -m venv .venv

Write-Host "[2/4] Upgrading pip..."
& $VenvPython -m pip install --upgrade pip

Write-Host "[3/4] Installing PyTorch ($Device)..."
if ($Device -eq "cu121") {
    & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
} else {
    & $VenvPython -m pip install torch torchvision
}

Write-Host "[4/4] Installing training dependencies..."
& $VenvPython -m pip install -r .\requirements-train.txt

Write-Host ""
Write-Host "Environment setup complete."
Write-Host "Use this Python: $VenvPython"
Write-Host "Run check: $VenvPython .\train_env_check.py"
