# Ön kayıt: skor doğrulaması, seed 5–9 (7 Aralık 2026)

Bu dosya, seed 5–9 koşulmadan önce donduruldu. Bu tohumlar daha önce hiçbir analizde kullanılmadı.

## Seçilen skor

Seçim, `run_scores.py` içinde önceden sabitlenmiş ölçüte göre yapıldı: seed 0–4'teki 135 sinyal görevi üzerinden ortalama sıralama AUC'si.

- Seçilen skor: **memT_ms**, ortalama AUC 0.954.
- Diğer skorlar: knn10 0.934, memT 0.907, memN 0.498, op (mevcut CASPER-t) 0.488.

memT_ms'in tanımı:
- Derecelendirilmiş kaba üyelik |T(x) ∩ [x]| / |T(x)| hesaplanır.
- Bu değer, ε ızgarasında medyan çift mesafesine eşit ya da altındaki en fazla 8 eşik üzerinden ortalanır.
- Kesme kuralı değişmedi: Q1 + Monte Carlo marjı, κ = 1.5, N = 30.

## Hipotezler

Hepsi seed 5–9'daki 135 sinyal görevi üzerinde test edilir. C1, C3 ve C4 tek yönlü Wilcoxon işaretli sıra testleriyle sınanır ve Holm düzeltmesi uygulanır (3 test, α = 0.05).

- **C1:** Sıralama AUC'si memT_ms > op.
- **C2 (eşdeğerlik):** Eşleşmiş K'da memT_ms'in cRec'i ile 5 klasik sıralamanın (ANOVA, MI, LASSO, RF, ReliefF) medyan cRec'i arasındaki ortalama farkın %90 bootstrap güven aralığı ±0.05 içindedir. Holm düzeltmesine girmez.
- **C3:** Eşleşmiş K'da cRec memT_ms > Random-K.
- **C4:** XOR ailesinde (15 görev), eşleşmiş K'da cRec memT_ms > 5 klasik sıralamanın medyanı.

## Betimsel olarak raporlanacaklar

- Null görevlerde FWER ve FSR. Kesme kuralı göreli olduğu için FWER'in 1 olması bekleniyor.
- Kendi durma noktasında cF1 ve FDP.

## Sonucu ne olursa olsun

Hipotezler tutmasa da sonuçlar raporlanacak.
