$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPy = Join-Path $root ".venv\Scripts\python.exe"
$runtimePy = "C:\Users\Santy\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

if (!(Test-Path $venvPy)) {
  & $runtimePy -m venv (Join-Path $root ".venv")
}

& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Fallo actualizando pip" }
& $venvPy -m pip install -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Fallo instalando requirements" }

Write-Output "Entorno listo en $root\.venv"
