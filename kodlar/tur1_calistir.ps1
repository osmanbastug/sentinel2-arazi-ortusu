# Tur 1: kararları işle, ölçüm modeli (tur1o) ve son model (tur1) sırayla eğitilir.
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
& $py kodlar\16_kararlari_isle.py | Out-Null
$env:ODAK = "veri\hazir26\odak_tur1o.npy"
& $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur1o.npy t26_tur1o *> modeller\t26_tur1o_konsol.txt
$env:ODAK = "veri\hazir26\odak_tur1.npy"
& $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur1.npy t26_tur1 *> modeller\t26_tur1_konsol.txt
"bitti"
