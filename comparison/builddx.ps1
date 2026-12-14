$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
nvcc -std=c++17 -O3 -arch=sm_89 -diag-suppress=177 -Xcompiler /utf-8 rundx.cu -o dx.exe -lnvrtc -lcuda
if($LASTEXITCODE){throw 'driver'}
$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
.\dx.exe 1 0 512 1 0 1 2 3 4
if($LASTEXITCODE){throw "test $LASTEXITCODE"}
