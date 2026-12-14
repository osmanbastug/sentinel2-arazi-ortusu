# Tur 3 son model: bütün kararlarla (etiket_tur3), indekssiz 84 kanal, 3 tohum.
# Harita = üç modelin olasılık ortalaması (topluluk). Gerekçe: tohumlar arası %8-10 piksel oynuyor,
# indeksler ölçülebilir fark yaratmadı (modeller/indeks_deneyi.json).
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
$env:ODAK = "veri\hazir26\odak_tur3.npy"
$env:GIRDI = "girdi.npy"
foreach ($t in 0, 1, 2) {
    $env:TOHUM = "$t"
    & $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur3.npy "t26_tur3_s$t" *> "modeller\t26_tur3_s$($t)_konsol.txt"
}
"bitti"
