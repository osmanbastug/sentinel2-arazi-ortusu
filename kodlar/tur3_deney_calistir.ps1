# Tur 3 deneyi: indekssiz (84 kanal) ve indeksli (102 kanal) ölçüm modelleri, 3'er tohum.
# Hepsi etiket_tur3o ile (ayrılan kartları görmez). Son model, sonuca göre ayrıca eğitilir.
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
$env:ODAK = "veri\hazir26\odak_tur3o.npy"
if (-not (Test-Path veri\hazir26\girdi_indeks.npy)) { & $py kodlar\25_indeks_girdi.py *> modeller\indeks_girdi_konsol.txt }
foreach ($t in 0, 1, 2) {
    $env:TOHUM = "$t"
    $env:GIRDI = "girdi.npy"
    & $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur3o.npy "t26_tur3o_s$t" *> "modeller\t26_tur3o_s$($t)_konsol.txt"
    $env:GIRDI = "girdi_indeks.npy"
    & $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur3o.npy "t26_tur3io_s$t" *> "modeller\t26_tur3io_s$($t)_konsol.txt"
}
"bitti"
