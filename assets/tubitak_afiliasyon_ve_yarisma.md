# TÜBİTAK Bilge Afiliye Araştırma Ağı Başvuru & 2027 Yarışmaları Konumlandırma Paketi

## Bölüm 1: Bilge Afiliasyon Ağı Ön Kayıt Formu

**Hangi grupta yer alıyorsunuz?**
Üniversiteler & Araştırma Grupları *(alternatif: Genç Araştırmacılar & Öğrenciler)*

**Ad Soyad**
Göktuğ Özkan

**E-posta**
drozkan2@gmail.com

**Kurum (isteğe bağlı)**
*(Boş bırakılabilir veya Bağımsız Klinik Yapay Zekâ Araştırmacısı)*

**Unvan veya görev**
Uzm. Dr., İç Hastalıkları Uzmanı (MD)

**Web sitesi veya profil bağlantısı**
https://github.com/goktugozkanmd/bilge-clinical-eval

**Kendinizi veya ekibinizi kısaca tanıtın** (yaklaşık 800 karakter)

> İç Hastalıkları uzmanı hekimim. Klinik yapay zekâ değerlendirmesi, ilaç güvenliği ve kaynak doğrulama üzerine çalışıyorum. Applied Clinical Informatics dergisinde (PMID: 42874665) klinik büyük dil modellerinde atıf doğrulamasını ele alan bir makalem yayımlandı. UK AI Security Institute inspect_evals ve The AI Alliance trust-safety-evals projelerine 22'den fazla birleştirilmiş katkım var. ManuGate MD ve Medical AI Failure Atlas'ı geliştiriyorum. 11 Aralık 2026'da Bilge modelleri üzerinde iki açık değerlendirme yürüttüm: Türkçe tıbbi tokenizer denetimi ve klinik/ilaç güvenliği geri getirme kıyaslaması. Çalışmalarda gerçek hasta verisi kullanmıyorum. Ağa kıyaslama, klinisyen adjudication ve klinik güvenlik alanlarında katkı sunmak istiyorum.

**Katkı alanları**
- [x] Kıyaslama ve Bağımsız Değerlendirme
- [x] Güvenlik ve Güvenilirlik
- [x] Veri Mühendisliği ve Kürasyonu
- [x] Türkçe ve Türk Dillerine Özgü Tokenizer Çalışmaları

**Yetkinlikler ve imkânlar**
- İç hastalıkları uzmanı olarak klinik doğruluk ve ilaç güvenliği perspektifinden değerlendirme tasarımı.
- Applied Clinical Informatics (SCIE Q2, PMID: 42874665): klinik LLM'lerde atıf doğrulaması.
- UK AI Security Institute (inspect_evals) ve The AI Alliance (trust-safety-evals) projelerinde 22+ birleştirilmiş PR.
- ManuGate MD ve Medical AI Failure Atlas geliştiriciliği.
- PyData Global 2026 konuşmacılığı.
- Tekrarlanabilir kıyaslama kurulumu: tokenizer denetimi ve embedding/geri getirme testleri, resmî SHA-256 doğrulamalı model dosyalarıyla.
- Sıfır gerçek hasta verisi politikası ve klinisyen adjudication olmadan ham vaka kullanmama ilkesi.
- Açık kaynak değerlendirme kodu, veri seti ve canlı bulgular: https://github.com/goktugozkanmd/bilge-clinical-eval

**Ağa nasıl katkı sunmak istiyorsunuz?**

1. **Türkçe klinik güvenlik ve ilaç etkileşimi kıyaslama paketi.** Mevcut TR-ClinRAG-Bench ve TR-MedTok-Audit çalışmalarını, ağın ortak kullanabileceği sürümlü ve belgelenmiş bir pakete dönüştürmek.
2. **Klinik alana özel embedding yönergeleri.** Bilge-embedding-1B için sorgu biçimi önerileri geliştirmek. Gözlemimiz, yönergesiz kullanımın resmî soru-cevap yönergesine göre Recall@1'de +3,3 puan daha yüksek çıktığı yönünde (%95,0 ve %91,7). Bunu daha geniş veriyle doğrulamak ve belgelemek istiyorum.
3. **Klinisyen adjudication protokolü.** Türkçe klinik değerlendirme verisi için çoklu hekim onayı, anlaşmazlık çözümü ve kapsam dışı bırakma kriterlerini içeren bir protokol hazırlamak. TurKMedBench ham vakaları bu nedenle şimdilik kapsam dışı tutuldu.
4. **Entegrasyon geri bildirimi.** `modeling_llama_bidirect.py` gibi dosyaların kullanımında karşılaşılan sorunları, yeniden üretilebilir adımlarla ağa raporlamak.

### Canlı BİLGE çalışması: kısa bulgu özeti (11 Aralık 2026)

| Çalışma | Bulgu |
|---|---|
| **TR-MedTok-Audit** (150 Türkçe metin, 7 tokenizer) | Bilge-9B-base ve Bilge-embedding-1B, tıbbi Türkçede GPT-4'e göre %47,6 daha az token tüketiyor (1,664 ve 3,177 token/kelime). "böbrek yetmezliğinde" ifadesi 4 parçaya karşı 9 parça. Yoğun tıbbi terimlerde parçalanma %71 artıyor. Gemma-3 tabanlı Bilge-27B ise %43,5 daha fazla token harcıyor. |
| **TR-ClinRAG-Bench** (60 benzersiz klinik ve ilaç güvenliği pasajı, 60 sorgu) | Resmî SHA-256 doğrulamalı Bilge-embedding-1B, zorlu zıt-kutup çiftlerinde (hiperkalemi/hipokalemi, hiponatremi/hipernatremi vb.) 0/20 tuzak hatası ve 60/60 Recall@3 (%100) ile bu denemede bunu başaran tek model oldu. Günlük hasta dili sorgularında Recall@1 %80,0 ile BAAI/bge-m3'ün (%95,0) gerisinde kaldı. |
| **Veri politikası** | Sıfır gerçek hasta verisi. TurKMedBench ham vakaları, klinisyen adjudication tamamlanmadığı için kapsam dışı. |

---

## Bölüm 2: 2027 Ulusal Bilge Yarışmaları Stratejik Konumlandırma Özeti

### Yarışma 1: Bilge-embedding-1B ile Uygulama Geliştirme Yarışması

**Konumlandırma.** Hastane içi, kapalı devre çalışan bir ilaç güvenliği arama motoru. Kaynaklar TİTCK KÜB/KT belgeleri ve klinik kılavuzlardır. Veri hastane dışına çıkmaz.

**Dayanak bulgular.**
- Zıt-kutup çiftlerinde 0/20 polarite hatası ve %100 Recall@3. İlaç güvenliğinde yanlış kutbun getirilmesi en maliyetli hata türüdür ve bu bulgu tam o noktaya denk geliyor.
- Günlük hasta dili sorgularında Recall@1 %80,0 ile bge-m3'ün (%95,0) gerisinde. Bu zayıflığı başvuruda açıkça belirtiyorum.

**Planlanan geliştirmeler.**
1. İlk aşamada Bilge-embedding-1B ile aday getirme, ikinci aşamada reranker ile sıralama.
2. Hasta dili sorgularını klinik terminolojiye çeviren hafif bir sorgu genişletme katmanı.
3. Sorgu yönergesi karşılaştırması. Yönergesiz kullanım ile resmî soru-cevap yönergesi, daha geniş bir sorgu kümesinde yeniden ölçülecek.
4. Her yanıtta kaynak belge, bölüm ve sürüm bilgisi. Kaynak bulunamazsa sistem cevap üretmeyip "bulunamadı" der.

**Değerlendirme ölçütleri.** Polarite hata oranı, Recall@1 ve Recall@3, hasta dili alt kümesi başarımı, kaynak gösterme doğruluğu.

### Yarışma 2: Bilge-9B ile Model Geliştirme Yarışması

**Konumlandırma.** Bilge-9B tabanlı, klinik güvenlik, kaynaklı yanıt ve halüsinasyon reddi odaklı bir türev model.

**Dayanak bulgular.**
- Bilge-9B-base, tıbbi Türkçede GPT-4'e göre %47,6 daha az token kullanıyor. Bu, aynı bağlam penceresine daha fazla klinik metin sığması ve daha düşük çıkarım maliyeti anlamına geliyor.
- Yoğun tıbbi terimlerde parçalanma %71 artıyor. Bu kısıt, terim ağırlıklı ince ayar verisiyle ele alınacak bir iyileştirme alanı olarak görülüyor.
- Applied Clinical Informatics çalışmasındaki atıf doğrulama yaklaşımı, kaynaklı yanıt hedefinin ölçüm çerçevesini oluşturuyor.

**Planlanan geliştirmeler.**
1. Kaynak yoksa reddetme, kaynak varsa atıfla yanıtlama davranışı için ince ayar.
2. Klinisyen adjudication'dan geçmiş, sentetik ve gerçek hasta içermeyen değerlendirme seti.
3. Halüsinasyon reddi, atıf doğruluğu ve ilaç güvenliği senaryolarını ayrı ayrı ölçen bir panel.
4. Model adlandırma ve atıf uyumu: `bilge-community-1.0` isimlendirme kuralına ve Bilge'ye atıf şartlarına uygun yayın.

**Değerlendirme ölçütleri.** Atıf doğruluğu, ret doğruluğu (yanıtlanmaması gereken sorularda), klinik güvenlik senaryosu başarımı, token verimliliği.

---

## Sınırlar ve Dürüstlük Notu

- TR-ClinRAG-Bench 60 pasaj ve 60 sorguyla küçük ölçeklidir. Sonuçlar yön gösterici olup genellenebilir üstünlük iddiası olarak sunulmamıştır.
- "Tek model" ifadesi yalnızca bu denemede karşılaştırılan modeller için geçerlidir.
- Sorgu yönergesi bulgusu (+3,3 puan) bu veri kümesinde gözlenmiştir. Daha geniş veriyle doğrulanması gerekir.
- Gemma-3 tabanlı Bilge-27B'nin token maliyeti sonucu olduğu gibi raporlanmıştır.
- Gerçek hasta verisi kullanılmamıştır. TurKMedBench ham vakaları, klinisyen adjudication tamamlanana kadar kapsam dışıdır.
