# BİLGE Sağlıkta Ne Kadar Hazır? · Independent Clinical Evaluation of Turkey's BİLGE LLM Family

[![DOI](https://img.shields.io/badge/DOI-10.17605%2FOSF.IO%2FA5UBF-164e87.svg)](https://doi.org/10.17605/OSF.IO/A5UBF) [![Technical Report PDF](https://img.shields.io/badge/Technical%20Report-4--Page%20PDF-0f2942.svg)](report/Ozkan_2026_BILGE_Clinical_Evaluation_Technical_Report.pdf) [![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](NOTICE)

> **Bilge ile geliştirilmiştir — https://bilge.gov.tr/license**  
> **Built with Bilge — https://bilge.gov.tr/license**

**Yazar / Author:** Uzm. Dr. Göktuğ Özkan (Internal Medicine Specialist, MD) · [ORCID](https://orcid.org/0000-0002-5022-9124) · [LinkedIn](https://linkedin.com/in/goktugozkanmd) · [Applied Clinical Informatics (PMID: 42874665)](https://pubmed.ncbi.nlm.nih.gov/42874665/) · [OSF DOI: 10.17605/OSF.IO/A5UBF](https://doi.org/10.17605/OSF.IO/A5UBF) · [4-Page Technical Report (PDF)](report/Ozkan_2026_BILGE_Clinical_Evaluation_Technical_Report.pdf) · [Official Model Discussion #1](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/discussions/1)

> **Bağımsızlık & Sorumluluk Bildirimi / Disclaimer:** Bu çalışma bağımsız akademik değerlendirmedir; TÜBİTAK veya TÜBİTAK BİLGEM tarafından onaylanmamış, desteklenmemiş veya belgelendirilmemiştir. Tıbbi tavsiye veya klinik karar aracı değildir. Sıfır gerçek hasta verisi içerir; `TurKMedBench` ham vakaları kullanılmamıştır.

---

## Neden Bu Değerlendirme? / Why This Evaluation?

11 Aralık 2026'da yayımlanan **TÜBİTAK BİLGEM BİLGE** model ailesinin resmî sayfası **Sağlık (Klinik Özet, Karar Destek, Hasta İletişimi)** alanını temel kullanım alanları arasında gösteriyor. Buna karşın lansman tablolarında tek bir klinik veya tıbbi güvenlik kıyaslaması yer almıyor; ilk gün yayında olan 9B model (`Bilge-9B-base`) ise sohbet değil ham temel model.

Bu açık kaynak çalışma, lansman gününde yayında olan **gerçek BİLGE ağırlıkları (SHA-256 doğrulamalı `Bilge-embedding-1B`) ve tokenizer'ları** üzerinde ilk bağımsız hekim-araştırmacı değerlendirmesini sunar:

1. **TR-ClinRAG-Bench (60 benzersiz klinik & ilaç güvenliği pasajı, 60 sorgu):** Resmî `Bilge-embedding-1B` (`prompt_name="query"` / `"document"` protokolü + yönergesiz ablasyon) vs `BAAI/bge-m3` ve `ytu-ce-cosmos/turkish-e5-large`.
2. **TR-MedTok-Audit (150 Türkçe metin, 5 alt küme + 12 kritik klinik terim):** `Bilge-9B-base`, `Bilge-embedding-1B`, `Gemma-3 (Bilge-27B ailesi)`, `Qwen3-8B`, `BGE-m3`, `GPT-4o` ve `GPT-4` token verimliliği analizi.

*(English Summary: On launch day 2026-12-11, we audited Turkey's sovereign BİLGE family on Turkish medical tokenization and clinical pharmacovigilance retrieval. `Bilge-9B-base`/`Bilge-embedding-1B` cut medical token counts by **+47.63%** vs GPT-4 (`cl100k`), and `Bilge-embedding-1B` is the **only model with 100.0% Recall@3 (60/60) and 0/20 polarity trap errors**. Surprisingly, the 2.3x smaller `BAAI/bge-m3` outperformed official `Bilge-embedding-1B` on colloquial Turkish patient queries (`95.0%` vs `80.0%` R@1), and dropping TÜBİTAK's generic QA prompt actually **improved** `Bilge-embedding-1B` from `91.7%` to `95.0%` R@1 while cutting latency by 27%.)*

---

## 1. Klinik & İlaç Güvenliği Anlamsal Arama Sonuçları (`TR-ClinRAG-Bench`)

| Model | Genel R@1 (%95 GA) | Genel R@3 | İlaç Güvenliği R@1 | Zorlu Negatifler R@1 | Hasta Dili R@1 | MRR@10 | Tuzak Hata (Track B) | McNemar p (vs Bilge) | Gecikme |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bilge-embedding-1B** | **91.7%** [83.3–98.3%] | 100.0% | 95.0% | 100.0% | 80.0% | 0.956 | 0.0% (0/20) | - | 124.7 ms |
| **Bilge-embedding-1B (no-prompt)** | **95.0%** [88.3–100.0%] | 100.0% | 100.0% | 100.0% | 85.0% | 0.972 | 0.0% (0/20) | 0.500 | 91.1 ms |
| **BAAI/bge-m3** | **98.3%** [95.0–100.0%] | 98.3% | 100.0% | 100.0% | 95.0% | 0.987 | 0.0% (0/20) | 0.125 | 23.3 ms |
| **ytu-ce-cosmos/turkish-e5-large** | **95.0%** [88.3–100.0%] | 96.7% | 100.0% | 95.0% | 90.0% | 0.964 | 5.0% (1/20) | 0.625 | 25.3 ms |

![TR-ClinRAG Kulvar Bazlı Sonuçlar](results/chart_clinrag_tracks.png)

![Zorlu Negatif Klinik Güvenlik ve Prompt Ablasyonu](results/chart_hard_negative_safety.png)

### Temel Klinik Bulgular (Canlı Ölçüm)

1. **Zıt-Kutup Klinik Güvenliğinde Tam İsabet & %100 Recall@3:** `Bilge-embedding-1B`, *Hiperkalemi vs Hipokalemi*, *Hiponatremi vs Hipernatremi*, *Metformin vs Metoprolol*, *Gebelikte Kontrendike vs Güvenli Antihipertansifler* gibi 10 kritik zıt/karıştırılabilir çiftte **0/20 (%0,0) tuzak hatası** yaptı ve tüm 60 sorguda **%100,0 Recall@3** yakalayan **tek model** oldu. Buna karşılık `ytu-ce-cosmos/turkish-e5-large`, **Q24 Hipernatremi (`Na = 158`, serbest su açığı)** sorgusunda zıt protokol olan **Hiponatremi hızlı düzeltme ve ODS (`P23`)** pasajını 1. sıraya taşıdı (1/20 polarite tuzağı).
2. **Şaşırtıcı Prompt Ablasyonu (Yönergesiz Kullanım +3.3 Puan Daha İyi):** TÜBİTAK'ın resmî genel soru-cevap yönergesini (`prompt_name="query"`) kapatıp düz kodlama yapıldığında `Bilge-embedding-1B` Genel R@1 **91.7% -> 95.0%** yükseldi (McNemar p=0.500), İlaç Güvenliği **%95,0 -> %100,0** oldu ve sorgu gecikmesi **124.7 ms -> 91.1 ms** (%27 hızlanma) düştü. Resmî yönerge `Q08` (*kolşisin + klaritromisin*) ve `Q50` (*akut pankreatit*) sorgularında yüzeysel anahtar kelime sapmasına yol açarken yönergesiz kodlama her ikisini de 1. sıraya yerleştirdi. Klinik arama sistemlerinde genel soru-cevap yönergesi yerine alana özgü yönerge veya yönergesiz+reranker mimarisi denenmelidir.
3. **Günlük Hasta Dilinde Küresel Rakip Farkı (`BAAI/bge-m3` vs `Bilge-embedding-1B`):** Genel Türkçe TR-TEB kıyaslamasında BİLGE'nin gerisinde kalan, 2,3x daha küçük (568M, 1024 boyut) `BAAI/bge-m3`, sıfır tıbbi Latince içeren günlük hasta şikâyetlerinde **%95,0 R@1** (19/20) ile resmî `Bilge-embedding-1B`'yi (**%80,0**, 16/20; yönergesiz **%85,0**) belirgin biçimde geçti ve 5,3x daha hızlı çalıştı (23.3 ms vs 124.7 ms; genel R@1 98.3% vs 91.7%, McNemar p=0.125).
4. **Hekim Gözüyle Somut Hata Örnekleri (`Bilge-embedding-1B` Top-1 Kaçırmaları):**
   - **Q41 (Akut Koroner Sendrom):** *"Göğsümün ortası sıkışıyor gibi, sol koluma ve çeneme doğru vuruyor, terliyorum, nefes almakta zorlanıyorum"* -> Hem resmî hem yönergesiz `Bilge-embedding-1B`, **Kalp Yetmezliği / Ortopne (`P51`)** pasajını 1. sırada getirip **Akut Koroner Sendrom (`P41`)** pasajını 2./3. sıraya bıraktı (`BGE-m3` #1 doğru; `turkish-e5-large` 6. sırada kaçırdı).
   - **Q58 (Anafilaksi):** *"Yeni antibiyotik hapını içtikten on dakika sonra dudaklarım ve dilim şişmeye başladı, vücudumda kabartılar çıktı, boğazım tıkanıyor"* -> Resmî `Bilge-embedding-1B`, **Karbamazepin SJS (`P16`)** ve ***C. difficile* koliti (`P60`)** pasajlarını öne alıp **Anafilaksi (`P58`)** pasajını 3. sıraya itti (`BGE-m3` ve `turkish-e5-large` #1 doğru).
   - **Q45 (Derin Ven Trombozu):** *"Sol baldırım şişti, sıcak ve ağrılı... yürürken zorlanıyorum"* -> Dört modelin **tamamı** yüzeysel *"baldır + yürüme"* eşleşmesiyle **Periferik Arter Hastalığı (`P52`)** pasajını 1. sıraya koydu; ancak `Bilge-embedding-1B` DVT'yi **2. sırada** tutarken `BGE-m3` 5. sıraya, `turkish-e5-large` 6. sıraya düşürdü.
5. **Mühendislik Notu (`transformers v5` Uyumluluğu):** Resmî `modeling_llama_bidirect.py` dosyası güncel `transformers 5.27.0` ortamında `AttentionMaskConverter` (v5.10'da kaldırılacak) ve `check_model_inputs` uyumluluk uyarıları üretmektedir.

---

## 2. Türkçe Tıbbi Tokenizer Verimliliği (`TR-MedTok-Audit`)

| Tokenizer | İlaç KÜB/KT | Klinik Epikriz | Tıbbi Terimler | Hasta Dili | Genel Türkçe | Tıbbi Ortalama | GPT-4 Tasarruf |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Bilge-embedding-1B** | 1.664 | 1.513 | 2.143 | 1.517 | 1.252 | **1.664** | **+47.63%** |
| **Bilge-9B-base** | 1.664 | 1.513 | 2.143 | 1.517 | 1.252 | **1.664** | **+47.63%** |
| **Gemma-3 (Bilge-27B ailesi)** | 2.370 | 2.272 | 2.912 | 2.182 | 2.085 | **2.388** | **+24.84%** |
| **Qwen3-8B** | 2.915 | 2.713 | 3.240 | 2.603 | 2.541 | **2.833** | **+10.81%** |
| **BGE-m3** | 2.223 | 2.089 | 2.525 | 1.964 | 1.613 | **2.171** | **+31.65%** |
| **GPT-4o (o200k)** | 2.503 | 2.386 | 2.889 | 2.268 | 2.200 | **2.477** | **+22.04%** |
| **GPT-4 (cl100k)** | 3.291 | 3.102 | 3.272 | 3.073 | 3.066 | **3.177** | **+0.00%** |

![Türkçe Tıbbi Tokenizer Verimliliği](results/chart_medtok_fertility.png)

### Temel Tokenizer Bulguları

- **Gerçek Tıbbi Maliyet Tasarrufu:** `Bilge-9B-base` ve `Bilge-embedding-1B` aynı 144k Türkçe sözlüğü paylaşarak 120 Türkçe tıbbi metinde ortalama **1.664 token/kelime** (eşit olarak `1.664`) ile `GPT-4 (cl100k)` (`3.177`) karşısında **+47.63%**, `Qwen3-8B` (`2.833`) karşısında **+41.3%**, `GPT-4o` (`2.477`) karşısında **+32.8%** ve `BGE-m3` (`2.171`) karşısında **+23.4%** tasarruf sağladı.
- **Sondan Eklemeli Tıbbi Türkçede 2,25x Fark:** `"böbrek yetmezliğinde"` ifadesini `Bilge-9B-base`/`Bilge-embedding-1B` **4 parçada** (`bö|brek|yetmez|liğinde`), `BGE-m3` **5**, `Qwen3-8B` **6**, `Gemma-3` **7**, `GPT-4o` **8**, `GPT-4` **9 parçada** işliyor.
- **Tıbbi Kök Cezası & Aile İçi Fark:** Genel Türkçeden (`1.252`) yoğun tıbbi terimlere (`2.143`) geçerken BİLGE'de parçalanma **%71.2 artıyor** (`hiperkalemi` -> `hip|erk|al|emi` 4 parça, `nefrotoksisite` -> `nef|rot|ok|sis|ite` 5 parça; buna karşılık `BGE-m3` bunları 3 ve 4 parçada tutuyor). Ayrıca Gemma-3 tabanlı `Bilge-27B` ailesi yerli BİLGE tokenizer'ını değil Gemma-3 tokenizer'ını kullandığından tıbbi Türkçede `Bilge-9B-base`'den **%43.5 daha fazla token** harcıyor (`2.388` vs `1.664`).

---

## 3. Yeniden Üretilebilirlik / Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_medtok.py --bilge-dir /path/to/Bilge-embedding-1B --hf-cache /path/to/hf_cache
python scripts/run_clinrag.py --bilge-dir /path/to/Bilge-embedding-1B --hf-cache /path/to/hf_cache --models all
python scripts/build_readme_and_kit.py
```

- **Resmî Ağırlık Doğrulaması:** `Bilge-embedding-1B` resmî `bilge.gov.tr` kaynağından indirilmiş ve SHA-256 (`8f270631e16abb8292fbee70e6e9d7f0b654f5496274f3d35c7646fc62772d88`) ile birebir doğrulanmıştır; resmî `README.md` referans benzerlik testi BF16 toleransı içinde birebir tekrar edilmiştir.
- **Kod Lisansı:** MIT (`LICENSE`)
- **Sentetik Değerlendirme Verisi (`data/`):** CC BY 4.0 (sıfır gerçek hasta verisi, `TurKMedBench` ham vakaları hariç tutulmuştur)
- **Model Atıfı:** Bilge ile geliştirilmiştir — https://bilge.gov.tr/license · Built with Bilge — https://bilge.gov.tr/license
