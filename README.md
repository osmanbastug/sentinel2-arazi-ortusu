# Sentinel-2 ile Arazi Örtüsü Haritası

**Kendi eğittiğim derin öğrenme modeliyle 10 m çözünürlüklü arazi örtüsü haritası ve kör noktalarla doğruluk ölçümü**
Seyrek–Menemen çevresi, İzmir · 20 × 20 km · Aralık 2025 – Kasım 2026 · Aralık 2026

Osman Baştuğ · Coğrafya, İzmir Bakırçay Üniversitesi

![Uydu görüntüsü, WorldCover 2021 ve bizim harita](gorseller/08_ana_gorsel.png)

---

## Özet

20 × 20 km'lik bir alanın arazi örtüsünü Sentinel-2 uydu görüntülerinden çizen bir model (U-Net) eğittim. Haritayı rastgele seçilmiş 480 kör noktayla ölçtüm:

| | Genel doğruluk (%95 güven aralığı) |
|---|---|
| **Bizim harita (2026)** | **%87,1** (84,1 – 90,1) |
| ESA WorldCover 2021, aynı noktalar | %82,8 (79,0 – 86,1) |
| Fark | +4,3 puan (1,7 – 6,9) |

Bu rakamı okurken bilinmesi gerekenler:
- Ölçüm **görüntü yorumuyla** yapıldı, sahada değil. Noktalara tek kişi (ben) karar verdim.
- WorldCover **2021** yılını, bizim harita **2026**'yı gösteriyor. Farkın bir kısmı aradaki gerçek değişim olabilir.
- 480 noktanın 411'ine tek sınıf verilebildi. Kalan 69'u çoğunlukla karışık piksel ve tuz havuzu. Hepsi yanlış sayılsa bizim harita %80,4, WorldCover %76,7 olur.

**Sen de ölçebilirsin:** [Toplu hakem masası](https://osmanbastug.github.io/sentinel2-arazi-ortusu/toplu_masa/) aynı kör noktaları tarayıcıda açıyor. Bkz. [bölüm 5](#5-toplu-hakem-masası-sen-de-ölç).

---

## 1. Amaç ve sınıflar

İşin çoğunu makine yapsın, insan sadece modelin emin olmadığı ya da hazır haritayla çeliştiği yerlere baksın. Başarı ölçütü ikisi birden: haritanın doğruluğu ve insana düşen işin azlığı.

Sınıflar, ESA WorldCover'ın bu alanda bulunan 8 sınıfı: tarım, çayır/otlak, yapılaşmış, ağaç, çalılık, çıplak, su, sulak alan.
- Zeytinlik ve meyve bahçeleri **ağaç** sayıldı (WorldCover ile aynı tanım, karşılaştırma adil olsun diye). Tarım, her yıl ekilip hasat edilen tarla.
- 10 m'de tek tek bina görünmediği için bina yerine **yapılaşmış alan** sınıfı kullanıldı.
- Haritalanan şey arazi **örtüsü**, kullanım değil. Ağaçlı bir mezarlık "ağaç" sayılır.

## 2. Yöntem

1. **Bir yıllık görüntü serisi.** Aralık 2025 – Kasım 2026 arasında alanın en az yarısının açık olduğu 60 Sentinel-2 günü indirildi (66 adaydan), bulutlu pikseller ayıklandı. Her 10 metrelik karenin yıl içinde nasıl yeşerip sarardığı (NDVI eğrisi) çıkarıldı. Model girdisi: 6 iki aylık dönem × 10 bant + 24 yarım aylık NDVI = 84 kanal.
2. **Hazır haritadan ilk ders.** Model ilk etiketlerini WorldCover 2021'den aldı. Bu haritanın hatalı olabileceği baştan kabul edildi; 2026 eğrisiyle güçlü çelişen %2,3 piksel eğitimden çıkarıldı.
3. **İnceleme masası.** Modelle WorldCover'ın çeliştiği yerler kartlara döküldü. Her kartta altı mevsimin görüntüsü, pikselin yıllık eğrisi, 3 km'lik geniş görünüm ve OpenStreetMap bağlantısı var. Üç masada **354 alana** baktım, 45'ine ikinci kez. Kararlar eğitime geri verildi.
4. **Üç model, bir harita.** Aynı ayarla üç model eğitildi (farklı başlangıç rastgeleliği), son harita üçünün olasılık ortalaması.
5. **Kör ölçüm.** Haritadan 480 nokta tabakalı rastgele seçildi: az bulunan sınıflara daha çok nokta, hesapta her nokta sınıfın alanıyla tartıldı (Olofsson vd. 2014). Masada haritanın cevabı, WorldCover ve model önerisi gizliydi. Bu noktalar eğitime hiç girmedi.
6. **Düzeltme ve yeniden ölçüm.** İlk ölçüm çıplak sınıfının çöktüğünü gösterdi. 99 çıplak lekesi gözden geçirildi, model yeniden eğitildi ve ölçüm **yepyeni 480 noktayla** tekrarlandı. Yukarıdaki rakam bu ikinci ölçüm.
7. WorldCover da aynı noktalarla, aynı yöntemle ölçüldü.

**İlke:** Model yalnızca uydu görüntüsüyle çalışır. OpenStreetMap modele ya da etikete girmedi; sadece masada benim bakıp kendi kararımı verdiğim bir yardımcıydı. Google ve Esri görüntüleri, lisans gereği etiket üretmek için kullanılmadı.

## 3. Sonuçlar

![Sınıf sınıf doğruluk](gorseller/10_sinif_dogrulugu.png)

| Sınıf | Haritada öyle denen yer doğru mu? (bizim / WorldCover) | Gerçekte öyle olan yer bulunuyor mu? (bizim / WorldCover) |
|---|---|---|
| Su | %97 / %94 | %99 / %100 |
| Tarım | %92 / %90 | %98 / %96 |
| Yapılaşmış | %87 / %90 | **%83 / %65** |
| Çayır/otlak | %86 / %79 | %70 / %69 |
| Sulak alan | %60 / %57 | %71 / %32 |
| Ağaç | %55 / %41 | %76 / %73 |
| Çıplak | %52 / %26 | %37 / %25 |
| Çalılık | **%22** / %12 | %20 / %10 |

- **Güçlü:** Tarım, su, yapılaşmış ve çayır. Gerçekte yapılaşmış olan yerlerin %83'ü bulunuyor, WorldCover'da bu oran %65.
- **Zayıf:** Çalılık, ağaç, çıplak ve sulak alan. Çalılık denen yerlerin çoğu aslında çayır. Sulak alan rakamı yalnızca 15 noktaya dayanıyor, aralığı çok geniş.
- **Değerlendirme:** Harita WorldCover'dan ölçülebilir biçimde iyi. Tarım, su, yapılaşmış ve çayırda kullanılabilir; zayıf dört sınıfta tek başına referans sayılmamalı.

## 4. Ters giden şeyler ve dersler

- **Yansıma kaydırmasını iki kez çıkardık.** Sentinel-2'nin yeni işlem sürümlerinde değerlere +1000 ekleniyor; veri kaynağı bunu zaten düzeltmişti, biz bir kez daha çıkarınca suyun değerleri sıfıra düştü. Sınıfların değerleri yazdırılınca fark edildi (su sıfır olamaz). **Ders:** İndirilen veriyi bilinen bir yüzeyle sına.
- **Masadaki yanıltıcı "%100".** Bir kartta ekran "Ağaç %100" diyordu; ben çalılık seçmiştim ve itiraz ettim. Kontrol edince makinenin eğriyi sadece iki aday arasında karşılaştırdığı ortaya çıktı; eğriye en yakın sınıf gerçekten çalılıktı. Masa bu itirazla yeniden tasarlandı.
- **Eğitimin kendi şansı, iyileştirmeler kadar büyük çıktı.** Aynı ayarla, yalnızca başlangıç rastgeleliği farklı iki eğitim haritanın %7,6–10'unu değiştirdi. "İyileşme" sandığımız bazı farklar bunun içindeydi. **Ders:** Tek eğitime bakıp karar verilmez; sonraki denemeler 3 tohumla yapıldı.
- **İki fikir işe yaramadı, eklenmedi.** Ek indeksler (NDBI, BSI, MNDWI) ve Sentinel-1 radarı. Kural deneyden önce konmuştu: fark açıkça sıfırın üstünde değilse eklenmez. Radarın farkı −0,5 puan [−1,9, +1,0] çıktı.
- **Doğruluk yeni örnekte düştü ve öyle raporlandı.** İlk ölçüm %89,4'tü; düzeltilmiş harita yepyeni noktalarda %87,1 aldı. Önceki sürüm de yeni noktalarda %85,8 aldı, yani harita kötüleşmedi, örnek değişti. **Ders:** Tek ölçüm birkaç puan oynar; güven aralığı bu yüzden yazılır.

## 5. Toplu hakem masası: sen de ölç

**[Masayı aç](https://osmanbastug.github.io/sentinel2-arazi-ortusu/toplu_masa/)**

Ölçümün en zayıf yanı tek yorumcu olması. Bu masa aynı 480 kör noktayı herkese açıyor:
- Kurulum yok, telefonda da çalışıyor. Kararlar yalnızca senin tarayıcında tutuluyor; kişisel bilgi toplanmıyor.
- 480 nokta 48'erlik 10 tura bölündü. Kısa bir tur bile anlamlı; aynı turu yapan iki kişi doğrudan kıyaslanabilir.
- Tur bitince haritanın cevabı açılıyor: kendi kararlarına göre bizim haritanın ve WorldCover'ın doğruluğunu, kararlarının benimkilerle uyumunu görüyorsun.
- İstersen kararlarını dosya olarak indirip bu depoda bir issue'ya ekleyebilirsin. Gönderdiğin herkese açık olur.

Gelen sonuçlar ana ölçümün yerine geçmez; yorumcular arası uyumu göstermek için ayrı raporlanır. Cevaplar sayfanın içinde ayrı bir dosyada duruyor; meraklı biri açıp bakabilir, bu yüzden gönderilen sonuçlar "ikinci görüş" sayılır.

## 6. Sınırlılıklar

- Hakem noktaları sahada değil, görüntü yorumuyla etiketlendi. Hakem de haritayla aynı Sentinel-2 görüntüsüne bakıyor; ölçülen şey "uzman yorumuyla uyum", yer gerçeği değil. 10 m'de insanın da ayıramadığı hatalar ölçümde görünmeyebilir.
- Masa kararlarını veren ve noktaları etiketleyen aynı kişi. Masada karar verilmiş yerlere düşen noktalar çıkarılınca genel doğruluk değişmedi (%87,0).
- Yalnızca bu alanda sınandı; başka bölgede nasıl çalışacağı bilinmiyor.

---

## Nasıl çalıştım: yapay zekâ ile birlikte

**Bu depodaki kodun tamamı yapay zekâ asistanı Claude (Anthropic) ile yazıldı.** Kodu ben yazmadım.

Benim işim:
- **Hedefi koymak.** "Sonuç, başka haritaların kıyaslanacağı hakem seviyesinde olsun." WorldCover'ın rolünü sorguladım: "Doğru olduğunu nereden biliyoruz?" Bu soru, hazır haritayı öğretmen yapıp doğruluğu bağımsız noktalarla ölçme kararına götürdü.
- **Karar vermek.** Sınıf tanımları (zeytinlik = ağaç), modelin yalnızca uydu görüntüsüyle çalışması ilkesi, hangi denemenin tutulacağı.
- **Bakmak.** 354 alan masada, 960 kör nokta iki ölçümde, 99 çıplak lekesi ayrıca.
- **Hatayı yakalamak.** Masadaki "%100" önerisine itiraz ettim, masa yeniden tasarlandı. Yapılaşmış alanlar için geniş görünüm ve karışık durumlar için not alanı önerdim.
- **Bu masayı önermek.** Tek hakem sınırını kapatmak için ölçümün herkese açılmasını istedim.

---

## Depoda ne var?

| Klasör | İçerik |
|---|---|
| `kodlar/` | Veri indirme, girdi hazırlama, eğitim, masalar, ölçüm ve görseller (01–37) |
| `toplu_masa/` | Toplu hakem masası (statik sayfa, GitHub Pages) |
| `araclar/masa.html` | Tek tuşlu inceleme masası arayüzü (`kodlar/masa_sunucu.py` ile yerelde çalışır) |
| `olcum/` | Doğruluk ölçümleri ve deney sonuçları (`hakem2_dogruluk.json` başlık rakamının kaynağı) |
| `egitim_gunlukleri/` | Her eğitimin epoch günlüğü ve sonuç özeti |
| `gorseller/` | Haritalar ve grafikler |

Depoya konmayanlar: ham görüntü verisi ve model ağırlıkları (boyut), masa kartları ve karar dosyaları (kişisel notlar içeriyor). Kodlar orijinal klasör yapısına göre yazıldı; veri olmadan doğrudan çalışmaz, ama `kodlar/09`–`10` ile görüntüler açık kaynaktan yeniden indirilebilir.

**Kodların sırası:**

| Dosya | Ne yapıyor |
|---|---|
| `01`–`08` | İlk deneme (2021, 4 tarih): alan, indirme, WorldCover, girdi, eğitim, ilk masa |
| `09`–`13` | 2026 serisi: 60 günü indirme, kompozitler, yıllık eğriler, eğri eşleştirme, 84 kanallı girdi |
| `14`–`24` | Sınıf rehberi, üç inceleme masası ve kararların etikete işlenmesi |
| `25`–`27` | İndeks deneyi, 3 tohumlu son harita |
| `28`–`29`, `35` | Kör hakem noktaları ve alan ağırlıklı doğruluk |
| `30`–`31` | Çıplak leke masası |
| `32`–`34` | Sentinel-1 radar deneyi |
| `36` | Toplu hakem masasının verisi |
| `37` | Yayın görselleri |

## Veri ve lisanslar

| Veri | Lisans | Kullanım |
|---|---|---|
| Copernicus Sentinel-2 L2A (Earth Search / AWS) | Copernicus açık veri | Model girdisi, masa görüntüleri |
| ESA WorldCover v200 (2021) | CC BY 4.0 | İlk etiketler, karşılaştırma |
| Copernicus Sentinel-1 RTC (Planetary Computer) | CC BY 4.0 | Yalnızca deney; son haritada yok |
| OpenStreetMap | ODbL | Masada bağlantı olarak; modele girmedi |

Değiştirilmiş Copernicus Sentinel verisi (2025–2026) içerir. WorldCover: © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. © OpenStreetMap katkıcıları.

Kodlar [MIT lisansı](LICENSE) ile paylaşılmıştır.

**Kullanılan araçlar:** Python (PyTorch, segmentation-models-pytorch, Rasterio, NumPy), U-Net + ResNet34, STAC (Earth Search, Planetary Computer), HTML + JavaScript · Koordinat sistemi: WGS 84 / UTM 35N (EPSG:32635)
