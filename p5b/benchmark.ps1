$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $dest=Join-Path $PSScriptRoot ('fresh/run-'+(Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    New-Item -ItemType Directory -Path $dest | Out-Null
    foreach($target in 'base','strict','hit'){
        $flag=if($target -eq 'strict'){'-DSTRICT'}elseif($target -eq 'hit'){'-DFAST_HIT'}else{'-DBASE'}
        nvcc -O3 -arch=sm_89 -std=c++17 $flag bench.cu -o "$dest/$target.exe"
        if($LASTEXITCODE){throw "compiler $target"}
    }
    foreach($b in 71,72,91){
        $steps=if($b -eq 91){50000}else{10000}
        $targets=if($b -eq 71){'base','strict','hit'}elseif($b -eq 72){'hit','strict','base'}else{'base','hit'}
        $n=if($steps -eq 50000){9}else{13}
        foreach($target in $targets){
            & "$dest/$target.exe" $n $b $steps | Out-File "$dest/$target-$b.csv" -Encoding ascii
            if($LASTEXITCODE){throw "test $target $b"}
        }
    }
    python analyze.py $dest
    if($LASTEXITCODE){throw 'analysis'}
    Write-Output "New results in $dest"
} finally { Pop-Location }
