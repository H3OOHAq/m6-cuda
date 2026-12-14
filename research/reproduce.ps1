$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if(Test-Path 'fresh'){throw 'Use a new folder or rename fresh before rerunning'}
New-Item -ItemType Directory 'fresh'|Out-Null
Copy-Item -Path *.py,*.cu,*.h,*.cuh,run.ps1,more.ps1 -Destination fresh
Set-Location fresh
function Invoke-CheckedNative([string]$program,[string[]]$paramsList){
    & $program @paramsList
    if($LASTEXITCODE -ne 0){throw "$program failed"}
}
Invoke-CheckedNative python @('make.py','4','5','6')
foreach($f in 'make32.py','bound.py','reference.py','independent.py'){Invoke-CheckedNative python @($f)}
$flags=@('-std=c++17','-O3','-arch=sm_89','-diag-suppress=177')
foreach($f in 'test','further','single','example','tails'){Invoke-CheckedNative nvcc ($flags+@("$f.cu",'-o',"$f.exe"))}
Invoke-CheckedNative nvcc ($flags+@('lab.cu','-o','extended.exe'))
Invoke-CheckedNative nvcc ($flags+@('-use_fast_math','single.cu','-o','singlefast.exe'))
Invoke-CheckedNative '.\example.exe' @()
& .\run.ps1
& .\more.ps1
Invoke-CheckedNative '.\further.exe' @()
.\tails.exe | Out-File tail.csv -Encoding ascii
if($LASTEXITCODE){throw 'tails'}
foreach($f in 'validate.py','mfpt.py','stats.py','discrete.py'){Invoke-CheckedNative python @($f)}
