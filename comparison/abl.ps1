$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
python adapt.py
if($LASTEXITCODE){throw 'adapt'}
Set-Location ablation
nvcc -std=c++17 -arch=sm_89 -O3 -diag-suppress=177 ablation.cu -o ablation.exe
if($LASTEXITCODE){throw 'compile'}
.\ablation.exe
if($LASTEXITCODE){throw 'validation'}
python errors.py
if($LASTEXITCODE){throw 'errors'}
.\time.ps1
