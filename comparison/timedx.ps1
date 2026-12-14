$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:Path="$env:CUDA_PATH\bin\x64;$env:Path"
$meter=Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 500' -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $PWD 'dxclocks.csv')
try {
    .\dx.exe 15 0 4096 1 0 1 2 3 4 | Out-File dxsum.csv -Encoding ascii
    if($LASTEXITCODE){throw 'dxsum'}
    .\dx.exe 15 1 1024 1 0 1 2 3 4 | Out-File dxstore.csv -Encoding ascii
    if($LASTEXITCODE){throw 'dxstore'}
    .\dx.exe 11 2 20000 1 0 1 2 3 4 | Out-File dxsde.csv -Encoding ascii
    if($LASTEXITCODE){throw 'dxsde'}
}finally{if(!$meter.HasExited){$meter.Kill()}}
