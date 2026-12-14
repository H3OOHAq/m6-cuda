$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
.\test.exe
if($LASTEXITCODE){throw 'test'}
python accuracy.py
if($LASTEXITCODE){throw 'accuracy'}
.\extended.exe 15 0 10000 0 5 7 12 8 10 11 13 | Out-File extra.csv -Encoding ascii
if($LASTEXITCODE){throw 'extension'}
.\single.exe | Out-File fp32.csv -Encoding ascii
if($LASTEXITCODE){throw 'fp32'}
.\singlefast.exe | Out-File fp32fast.csv -Encoding ascii
if($LASTEXITCODE){throw 'fp32fast'}
