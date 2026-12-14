# Tur 4: tur 3 + çıplak leke masası kararları (etiket_tur4), indekssiz 84 kanal, 3 tohum. Ayarlar tur 3 ile aynı.
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
$env:ODAK = "veri\hazir26\odak_tur4.npy"
$env:GIRDI = "girdi.npy"
foreach ($t in 0, 1, 2) {
    $env:TOHUM = "$t"
    & $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur4.npy "t26_tur4_s$t" *> "modeller\t26_tur4_s$($t)_konsol.txt"
}
"bitti"
