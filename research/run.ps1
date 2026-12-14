$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
nvcc -std=c++17 -O3 -arch=sm_89 -diag-suppress=177 mainstudy.cu -o lab.exe
if($LASTEXITCODE){throw 'build'}
$meter=Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 500' -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $PWD 'clocks.csv')
try{
    .\lab.exe 15 0 10000 0 1 2 3 5 7 8 9 10 11 | Out-File arithmetic.csv -Encoding ascii
    if($LASTEXITCODE){throw 'arithmetic'}
    .\lab.exe 15 2 1024 0 1 2 3 5 7 8 9 10 11 | Out-File stores.csv -Encoding ascii
    if($LASTEXITCODE){throw 'stores'}
    .\lab.exe 11 1 50000 0 2 5 7 8 9 10 11 | Out-File langevin.csv -Encoding ascii
    if($LASTEXITCODE){throw 'langevin'}
}finally{if(!$meter.HasExited){$meter.Kill()}}
