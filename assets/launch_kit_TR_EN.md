## 1. X (Twitter) Flood

**1/6**
bilge.gov.tr sağlıkta klinik özet ve karar desteği vaat ediyor. Yayımlanan tabloda klinik güvenlik testi yok. Bilge-embedding-1B'yi 60 Türkçe klinik sorguda BGE-m3 ve turkish-e5-large ile karşılaştırdım. @tubitakbilgem

*Görseller: 2/6 `chart_medtok_fertility.png` (token/kelime), 3/6 `chart_clinrag_tracks.png` (kulvar bazlı R@1), 4/6 `chart_hard_negative_safety.png` (tuzak güvenliği & prompt ablasyonu).*

**2/6**
Bilge'nin 144k Türkçe sözlüğü tıbbi metinde 1,664 token/kelime. GPT-4'e göre %47,6, Qwen3-8B'ye göre %41,3, BGE-m3'e göre %23,4 tasarruf. "böbrek yetmezliğinde" Bilge'de 4, GPT-4'te 9 parça. Sınır: hiperkalemi 4 parça, BGE-m3'te 3.

**3/6**
Güçlü yan: resmî yönergeyle R@3 %100, 60 sorgunun hepsi ilk 3'te (3 model / 4 kurulum içinde tek). Zıt çiftlerde 0/20 tuzak hatası. turkish-e5-large, hipernatremi sorgusuna hiponatremi/ODS pasajını #1 getirdi.

**4/6**
Beklenmeyen bulgu: resmî query yönergesi yerine düz kullanım R@1'i %91,7'den %95,0'a çıkardı, gecikmeyi 124,7'den 91,1 ms'ye indirdi. McNemar p=0,500: yön gösteriyor, kanıt değil.

**5/6**
Zayıf yan: hasta dili R@1. BGE-m3 %95, e5-large %90, Bilge %80 resmî, %85 düz. Göğüs sıkışmasında kalp yetmezliği, antibiyotik sonrası dudak-dil şişmesinde SJS #1 geldi. Küçük örnek. Kod: https://github.com/goktugozkanmd/bilge-clinical-eval

**6/6**
Tüm kod, 60 klinik sorgu, 150 metin ve grafikler açık: https://github.com/goktugozkanmd/bilge-clinical-eval
Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
Bağımsız değerlendirme, tıbbi tavsiye değil, TÜBİTAK onayı taşımaz. #BİLGE #TÜBİTAK #YapayZeka #SağlıktaYapayZeka

## 2. LinkedIn (Türkçe)

TÜBİTAK BİLGEM'in Bilge-embedding-1B modelini Türkçe klinik aramada test ettim. Sonuç karışık, ama öğretici.

60 Türkçe klinik ve ilaç güvenliği pasajı, 60 sorgu, üç kulvar: ilaç güvenliği, zıt çiftlerle zorlu negatifler, hasta dili. Karşılaştırma modelleri BAAI/bge-m3 ve turkish-e5-large.

Güçlü yanlar: resmî yönergeyle R@3 yüzde 100, test edilen 3 model arasında bunu yakalayan tek model. Zıt çiftlerde sıfır tuzak hatası. Tokenizer tıbbi Türkçede GPT-4'e göre yüzde 47,6 daha az token harcıyor. "Böbrek yetmezliğinde" ifadesi Bilge'de 4, GPT-4'te 9 parçaya bölünüyor.

Zayıf yanlar: hasta dilinde R@1 yüzde 80. Göğüs sıkışması sorgusunda kalp yetmezliği, ilaç sonrası dudak-dil şişmesinde karbamazepin SJS pasajı birinci geldi. 2,3 kat küçük BGE-m3 bu kulvarda yüzde 95 aldı. Hiperkalemi gibi Latince kökler hâlâ BGE-m3'ten fazla parçalanıyor.

Beklenmedik bulgu: resmî sorgu yönergesini kaldırmak R@1'i yüzde 91,7'den 95,0'a çıkardı, gecikmeyi yüzde 27 düşürdü. 60 sorguda fark istatistiksel olarak kesin değil.

Not: bilge.gov.tr sağlıkta klinik özet ve karar desteği vaat ediyor; yayımlanan tabloda klinik güvenlik testi yok.

Bu bir ret ya da övgü değil, hekim gözüyle hata profili. Türkçe klinik yapay zekâda sıralama kalitesi kadar, hangi sorguda nerede yanıldığı da raporlanmalı.

GitHub (kod, 60 klinik sorgu, 150 tıbbi metin ve tüm grafikler): https://github.com/goktugozkanmd/bilge-clinical-eval

Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
Bağımsız akademik değerlendirmedir, tıbbi tavsiye değildir, TÜBİTAK onayı taşımaz.

#BİLGE #TÜBİTAK #TÜBİTAKBİLGEM #TürkçeYapayZeka #YapayZeka #SağlıktaYapayZeka #KlinikBilişim #ClinicalAI #HealthcareAI #OpenSourceAI #LLM #MedicalAI

## 3. LinkedIn (English)

Sovereign Turkish language models need clinical safety evidence, not only general benchmark scores. I tested TÜBİTAK BİLGEM's Bilge-embedding-1B against BAAI/bge-m3 and turkish-e5-large on 60 Turkish clinical and pharmacovigilance retrieval queries.

What held up: with the official prompts, Bilge reached 100% R@3, the only model to do so across all four tested runs, and made 0/20 errors on polarity traps such as opposing protocols. turkish-e5-large retrieved the hyponatremia/ODS passage for a hypernatremia query. Bilge's 144k tokenizer also uses 47.6% fewer tokens than GPT-4 on medical Turkish.

What did not: on lay-language triage, Bilge scored 80% R@1 versus 95% for BGE-m3, the global multilingual baseline, which is 2.3x smaller and 5.3x faster. Chest tightness retrieved heart failure; lip and tongue swelling after an antibiotic retrieved carbamazepine SJS. Both stayed in the top three, but triage needs rank one.

One surprise: dropping the official query prompt raised R@1 from 91.7% to 95.0% and cut latency by 27% (McNemar p=0.500, so directional only).

The Bilge launch page promises clinical summarization and decision support. The published results table contains no clinical safety tests. I would like to see them.

GitHub (full code, synthetic datasets & charts): https://github.com/goktugozkanmd/bilge-clinical-eval

Built with Bilge — https://bilge.gov.tr/license
Independent academic evaluation, not medical advice. Not endorsed by TÜBİTAK.

#ClinicalAI #HealthcareAI #MedicalAI #OpenSourceAI #LLM #Pharmacovigilance #DigitalHealth #BİLGE #TÜBİTAK #NLP

## 4. Hugging Face Discussion (BILGEM-AI/Bilge-embedding-1B)

**Title:** Clinical retrieval evaluation in Turkish: 100% R@3, 0/20 polarity-trap errors, a prompt_name ablation, and a lay-language gap

**Body:**

Hello BİLGEM team, and thank you for releasing Bilge-embedding-1B. I am an internal medicine physician and clinical AI safety evaluator. I ran an independent clinical retrieval test and want to share the results, including where the model is strong and where it is not.

**Setup**

- TR-ClinRAG-Bench: 60 unique Turkish clinical and drug-safety passages, 60 queries, three lanes: Drug Safety (20), Hard Negatives (20, i.e. 10 opposing or confusable pairs), and Patient-Language Triage (20, no medical Latin).
- Compared with BAAI/bge-m3 and ytu-ce-cosmos/turkish-e5-large.
- Official SHA-256 verified weights, official `prompt_name="query"` / `"document"`.

**Results**

| Model | R@1 | R@3 | Drug Safety | Hard Neg. | Patient Lang. | ms/query |
|---|---|---|---|---|---|---|
| Bilge-embedding-1B (official prompts) | 91.7% | 100.0% | 95.0% | 100.0% | 80.0% | 124.7 |
| Bilge-embedding-1B (no prompt) | 95.0% | 100.0% | 100.0% | 100.0% | 85.0% | 91.1 |
| BGE-m3 (568M) | 98.3% | 98.3% | 100.0% | 100.0% | 95.0% | 23.3 |
| turkish-e5-large (560M) | 95.0% | 96.7% | 100.0% | 95.0% | 90.0% | 25.3 |

**What works well**

1. Bilge is the only model with 100% R@3 (60/60). BGE-m3 pushed the DVT query to rank 5.
2. 0/20 polarity-trap errors with official prompts. turkish-e5-large returned the hyponatremia/ODS passage for a hypernatremia (Na 158) query, which is a clinically opposite protocol.
3. The 144k tokenizer averages 1.664 tokens/word on medical Turkish, 47.6% fewer than GPT-4 (cl100k), 41.3% fewer than Qwen3-8B, 32.8% fewer than GPT-4o and 23.4% fewer than BGE-m3. "böbrek yetmezliğinde" splits into 4 pieces, against 9 for GPT-4.

**Observations that may be useful to you**

1. **prompt_name ablation.** On declarative clinical queries, plain use without `prompt_name="query"` gave R@1 95.0% against 91.7% (+3.3pp) and 91.1 vs 124.7 ms/query. Q08 (colchicine–clarithromycin) and Q50 (acute pancreatitis) moved to rank 1. McNemar p=0.500, so with 60 queries this is directional only. The general QA instruction may not suit short clinical statements; a clinical or statement-style prompt variant might be worth testing.
2. **Patient-language gap.** Four emergency presentations missed rank 1 with official prompts, though all stayed in the top 3:
   - chest tightness radiating to arm and jaw returned heart failure;
   - lip and tongue swelling after an antibiotic returned carbamazepine SJS;
   - calf swelling returned peripheral arterial disease / claudication (all four runs missed rank 1 on this one, though Bilge kept DVT at rank 2 vs rank 5 for BGE-m3 and rank 6 for turkish-e5-large);
   - belt-like abdominal pain returned cholecystitis instead of acute pancreatitis (the no-prompt run fixed this one).
   
   BGE-m3 scored 95% on this lane despite being 2.3x smaller. For triage use, rank 1 matters, so this lane is worth targeted training data.
3. **Tokenizer limit.** Fragmentation rises 71.2% from general Turkish (1.252) to dense medical terms (2.143). Latin and Greek roots still split more than in BGE-m3: "hiperkalemi" gives 4 pieces against 3, "nefrotoksisite" 5 against 4. In the family, Bilge-27B inherits the Gemma-3 tokenizer and uses 43.5% more tokens on medical Turkish than Bilge-9B (2.388 vs 1.664).
4. **Engineering note.** `modeling_llama_bidirect.py` emits deprecation warnings under `transformers` v5 for `AttentionMaskConverter` and `check_model_inputs`, which are slated for removal. Updating them would avoid breakage for downstream users.

**Limitations.** 60 queries, single-physician benchmark design, one run per configuration. Differences between models are not statistically significant at n=60 (overall BGE-m3 vs Bilge Recall@1 McNemar exact p=0.125, 0 vs 4 discordant pairs).

**Offer.** I would be glad to contribute clinical safety evaluations (pharmacovigilance, polarity pairs, lay-language triage) through the Bilge Affiliation Network, and to share the benchmark and scripts for reproduction:

- GitHub (reproducible code, synthetic datasets & plots): https://github.com/goktugozkanmd/bilge-clinical-eval

Built with Bilge — https://bilge.gov.tr/license
Independent academic evaluation, not medical advice. Not endorsed by TÜBİTAK.

**Kısa Türkçe özet**

Bilge-embedding-1B, 60 Türkçe klinik sorguda R@3 yüzde 100 ile bunu yakalayan tek model oldu ve zıt çiftlerde 0/20 tuzak hatası yaptı. Tokenizer tıbbi Türkçede GPT-4'e göre yüzde 47,6 tasarruf sağlıyor. Hasta dilinde R@1 yüzde 80 kaldı; 2,3 kat küçük BGE-m3 yüzde 95 aldı. Resmî `prompt_name="query"` yerine düz kullanım R@1'i yüzde 91,7'den 95,0'a çıkardı ve gecikmeyi yüzde 27 düşürdü, ancak p=0,500 olduğu için bu yön gösterir, kanıt değildir. `modeling_llama_bidirect.py` için `transformers` v5 uyarıları var. Bilge Afiliye Araştırma Ağı üzerinden klinik güvenlik değerlendirmesi katkısı sunmaktan memnuniyet duyarım.

Bilge ile geliştirilmiştir — https://bilge.gov.tr/license
Bağımsız akademik değerlendirmedir, tıbbi tavsiye değildir, TÜBİTAK onayı taşımaz.
