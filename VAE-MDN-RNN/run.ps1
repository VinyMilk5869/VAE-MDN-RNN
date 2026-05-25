$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPy = Join-Path $root ".venv\Scripts\python.exe"

if (!(Test-Path $venvPy)) {
  throw "No existe .venv. Ejecuta primero .\setup.ps1"
}

Push-Location $root
try {
  $env:WM_PORT = "8010"
  & $venvPy app.py
} finally {
  Pop-Location
}
