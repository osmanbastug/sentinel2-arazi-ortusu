# Radar deneyi: tur 4 ile birebir aynı etiket/odak/ayarlar, tek fark girdi (girdi_radar.npy, 84 + 18 radar kanalı), 3 tohum.
# Radarsız karşılığı zaten var: t26_tur4_s{0,1,2}. Karşılaştırma eski 480 hakem noktasıyla (34_radar_karsilastir.py);
# o noktalar artık doğrulama seti, son ölçüm YENİ hakem örneğiyle yapılacak.
$env:PATH = "$env:USERPROFILE\anaconda3\envs\geoai;$env:USERPROFILE\anaconda3\envs\geoai\Library\bin;$env:PATH"
$env:PYTHONUTF8 = "1"
$py = "$env:USERPROFILE\anaconda3\envs\geoai\python.exe"
Set-Location (Split-Path $PSScriptRoot)
$env:HAZIR = "veri\hazir26"
$env:ODAK = "veri\hazir26\odak_tur4.npy"
$env:GIRDI = "girdi_radar.npy"
foreach ($t in 0, 1, 2) {
    $env:TOHUM = "$t"
    & $py kodlar\06_egit.py 60 2000 veri\hazir26\etiket_tur4.npy "t26_tur4r_s$t" *> "modeller\t26_tur4r_s$($t)_konsol.txt"
}
"bitti"
