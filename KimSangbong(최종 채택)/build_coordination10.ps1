$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$name = 'ALICE-M1-Coordination10-Shared2D'
if (Test-Path "dist/$name.exe") { throw 'Remove or archive existing new-version EXE before rebuilding.' }
uv run --locked --with pyinstaller pyinstaller --noconfirm --onefile --name $name --paths src --add-data 'models:models' --hidden-import mixed_demo.models --hidden-import mixed_demo.dynamics --hidden-import sklearn.linear_model --exclude-module matplotlib --exclude-module IPython --exclude-module tkinter --exclude-module pytest src/demo_cli.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed: $LASTEXITCODE" }
