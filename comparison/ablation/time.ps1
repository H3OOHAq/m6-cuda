$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$meter=Start-Process nvidia-smi -ArgumentList '--query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw --format=csv,noheader,nounits -lms 500' -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $PWD 'clocks.csv')
try {
    foreach($ph in 1,0){
        .\ablation.exe 21 0 8192 $ph 0 1 2 3 | Out-File "sum$ph.csv" -Encoding ascii
        if($LASTEXITCODE){throw "sum$ph"}
        .\ablation.exe 21 1 1024 $ph 0 1 2 3 | Out-File "store$ph.csv" -Encoding ascii
        if($LASTEXITCODE){throw "store$ph"}
        .\ablation.exe 15 2 20000 $ph 0 1 2 3 | Out-File "sde$ph.csv" -Encoding ascii
        if($LASTEXITCODE){throw "sde$ph"}
        Write-Output "Finished source $ph"
    }
}finally{if(!$meter.HasExited){$meter.Kill()}}
