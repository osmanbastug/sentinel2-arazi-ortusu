# Tur 2: ölçüm modeli (tur2o) ve son model (tur2) sırayla eğitilir.
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
$env:ODAK = "veri\hazir26\odak_tur2o.npy"
& $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur2o.npy t26_tur2o *> modeller\t26_tur2o_konsol.txt
$env:ODAK = "veri\hazir26\odak_tur2.npy"
& $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur2.npy t26_tur2 *> modeller\t26_tur2_konsol.txt
"bitti"
