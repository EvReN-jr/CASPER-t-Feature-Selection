# Ön kayıt: CASPER-t kapsam kuralı ve sentetik aileler (7 Aralık 2026)

Bu dosya, `synth_families.py` ve `run_synth_families.py` asıl tohumlar (0–4) koşulmadan önce donduruldu. SHA-256 değerleri `prereg_log.txt` dosyasında.

## Bu kayıttan önce görülenler (açıklık için)

- 9 ana ve 7 yüksek boyutlu gerçek verinin tüm sonuçları görüldü. Kapsam kuralı bu sonuçlardan türetildi (`scope_analysis/RAPOR_adim1.md`).
- Hata ayıklama tohumu 99'da 8 görevin sonuçları görüldü: görev 0, 2, 3, 5, 9, 17, 25 ve 29. Seed 99 analize girmez.

## Kapsam kuralı (dondurulmuş)

Bir veri ya da görev, iki koşulun ikisini de sağlıyorsa **kapsam içi** sayılır:

1. **p ≤ 30.** p, ön işlemeden sonraki öznitelik sayısıdır.
2. **resolved ≥ 0.55.** `resolved`, CASPER-t'nin eğitim fit'inde ortalama düşüşü medyan düşüşten 2·SE'den fazla ayrışan özniteliklerin payıdır. SE = Monte Carlo standart hatası, N=30.

İki koşul da yalnızca eğitim verisinden hesaplanır. Kuralda başka koşul yok; p≤5 durumu için ayrı bir istisna tanımlanmadı.

## Sentetik tasarım

- Görevler: HiGKT'deki 15 aile, toplam 175 görev (5 tohum × 35). Aile başına görev sayıları HiGKT ile aynı.
- Seçim, tabakalı %70'lik eğitim kısmında yapılır. Sütunlar her görevde rastgele permüte edilir.
- HiGKT metninde verilmeyen parametreler `synth_families.py` içinde sabittir:
  - p değerleri her aile için kodda listeli.
  - Many-class sınıf sayısı: 4.
  - Kopya gürültüsü: 0.5.
  - Logistik katsayılar: Block 1.5, CorrBlocks 1.0, Dense 1.5, Complementary 4.0, Proxy 2.0.
- Uyarı: Bu generator HiGKT'nin orijinal kodu değildir. HiGKT'nin yayımlanmış sayılarıyla doğrudan karşılaştırılmaz.

## Yöntemler

- **CASPER-t:** makaledeki varsayılanlarla, kendi durma noktasında. Ayrıca sıralaması K'da kesilerek değerlendirilir.
- **Boruta:** kendi durma noktasında; boş seçime izin verilir.
- **K'da kesilen sıralamalar:** ANOVA, MI, LASSO, RF, ReliefF, mRMR, NRS (Hu).
- **Random-K:** 200 çekiliş.

## Metrikler

HiGKT ile aynı tanımlar:
- **cRec:** en az bir üyesi seçilen ilgili grupların payı.
- **gPrec:** seçilenler içinde bir ilgili gruba ait olanların payı.
- **cF1:** cRec ve gPrec'in harmonik ortalaması.
- **power, FDP, FDP_ind.**
- **Null görevlerde:** FWER ve FSR.
- **Sıralama AUC'si:** ilgili ve ilgisiz öznitelikler arasında.

## Önceden belirlenmiş hipotezler

Sinyal görevleri: 135 görev; Null ve Parity hariç. Testler tek yönlü, α = 0.05; çoklu test düzeltmesi Holm, 4 hipotez.

- **H1:** Eşleşmiş K'da cRec(CASPER-t) − cRec(Random-K) farkı, kapsam içi görevlerde kapsam dışı görevlerden büyüktür. Test: Mann–Whitney.
- **H2:** Kapsam içi görevlerde cRec(CASPER-t) > cRec(Random-K). Test: Wilcoxon işaretli sıra.
- **H3:** Kapsam içi görevlerde CASPER-t, 6 klasik sıralamanın (ANOVA, MI, LASSO, RF, ReliefF, mRMR) eşleşmiş K'daki medyan cRec'ine pratik olarak eşdeğerdir. Ölçüt: ortalama farkın %90 bootstrap güven aralığı (görevler üzerinden, 10000 tekrar) ±0.05 içinde. Bu bir eşdeğerlik testidir; Holm düzeltmesine girmez.
- **H4:** XOR ailesinde (15 görev) cRec(CASPER-t) > cRec(ANOVA). Test: Wilcoxon.

Null görevlerde FWER ve FSR yalnızca betimsel olarak raporlanır. Göreli kural yüzünden FWER'in 1 olması bekleniyor.

Bunların dışındaki her analiz **keşifsel** olarak etiketlenecek. Hata ayıklamada görülen "permütasyon γ'yı artırıyor" mekanizması da bunlara dahil.

## Sonucu ne olursa olsun

Hipotezler tutmasa da sonuçlar makalede raporlanacak.
