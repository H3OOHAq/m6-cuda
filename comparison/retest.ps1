$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if(Test-Path -LiteralPath fresh){throw "Use a clean extraction or rename the existing fresh directory."}
New-Item -Path fresh -ItemType Directory | Out-Null
Copy-Item -Path *.py,*.ps1,*.cuh,*.h,*.cu,q5.dat,q6.dat,h6.dat,ref64.bin,in64.bin -Destination fresh
$dxzip='nvidia-mathdx-26.06.1-cuda13.zip'
if(Test-Path -LiteralPath $dxzip){Copy-Item -LiteralPath $dxzip -Destination fresh}
Set-Location fresh
nvcc -std=c++17 -O3 -arch=sm_89 -diag-suppress=177 compare.cu -o compare.exe
if($LASTEXITCODE){throw 'build'}
python errors.py --prepare
if($LASTEXITCODE){throw 'inputs'}
.\compare.exe
if($LASTEXITCODE){throw 'pointwise'}
python errors.py
if($LASTEXITCODE){throw 'check'}
& .\time.ps1
& .\abl.ps1
Set-Location $PSScriptRoot
Set-Location fresh
python matched.py
if($LASTEXITCODE){throw 'matched'}
if(!(Test-Path -LiteralPath $dxzip)){
    Write-Output "Without the optional NVIDIA archive only the NVCC tests are run."
    python summarize.py --no-dx
    if($LASTEXITCODE){throw 'summary'}
    return
}
python extract.py
if($LASTEXITCODE){throw 'MathDx package'}
& .\builddx.ps1
& .\timedx.ps1
python summarize.py
if($LASTEXITCODE){throw 'summary'}
