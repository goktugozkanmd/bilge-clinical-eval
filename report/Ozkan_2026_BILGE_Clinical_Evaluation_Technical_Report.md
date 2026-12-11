# Turkish Medical Tokenization and Clinical Passage Retrieval in the Bilge Model Family

**Technical Report / Benchmark Note | December 11, 2026**  
**Göktuğ Özkan, MD** | Internal Medicine Specialist  
**ORCID** [0000-0002-5022-9124](https://orcid.org/0000-0002-5022-9124) | **Contact** drozkan2@gmail.com  
**Repository** https://github.com/goktugozkanmd/bilge-clinical-eval | **Model Discussion** https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/discussions/1

> **License and non-endorsement**  
> Built with Bilge (https://bilge.gov.tr/license). Bilge ile geliştirilmiştir (https://bilge.gov.tr/license).  
> Independent academic evaluation. Not endorsed, sponsored, or certified by TÜBİTAK or TÜBİTAK BİLGEM. Not medical advice or a clinical decision tool.

## Abstract

**Background.** TÜBİTAK BİLGEM lists healthcare among the intended uses of its Bilge model family. The launch evaluations leave open two questions for Turkish clinical applications. How much space does medical text occupy in the token budget, and which passage does an embedding model retrieve when similar wording describes different conditions?

**Methods.** TR-MedTok-Audit compared 7 tokenizers on 150 Turkish texts and examined the segmentation of 12 medical terms. TR-ClinRAG-Bench paired 60 queries with 60 synthetic passages across drug safety, clinical hard negatives, and patient descriptions. I evaluated Bilge-embedding-1B with and without its official prompts and compared it with BGE-m3 and turkish-e5-large on the same Apple M1 GPU.

**Results.** The shared Bilge tokenizer used 1.664 tokens per medical word, compared with 3.177 for GPT-4 cl100k. Prompted Bilge retrieved the intended passage first for 55/60 queries and within the first 3 for 60/60. It resolved every hard negative but missed the first rank for chest pressure, unilateral calf swelling, abdominal pain, and an acute antibiotic reaction. Removing prompts recovered the colchicine interaction and acute pancreatitis at rank 1. BGE-m3 ranked 59/60 targets first but placed deep vein thrombosis fifth.

**Conclusions.** Bilge combined economical Turkish tokenization with complete top 3 coverage on this corpus. Patient descriptions exposed errors that the polarity pairs did not capture. The intended use of the retrieved passages determines which errors matter.

## 1. Introduction

On December 11, 2026, TÜBİTAK BİLGEM announced 5 models and released 3. Bilge-9B-base is a raw pretrained model with the Qwen3 architecture and no instruction tuning. Bilge-embedding-1B uses a 1.3B bidirectional Llama backbone and produces 2048-dimensional vectors. Its documentation gives no Matryoshka truncation scheme. Bilge-gemma3-27b-translate uses continued pretraining of Gemma-3 27B. Bilge-1B-base and Bilge-gemma3-27B-it had yet to appear at launch [1,8,9].

The official site names clinical summarization, decision support, and patient communication as targets. The embedding README opens with “Grip aşısı” and “Hipertansiyon.” Yet the published launch tables contain no clinical safety benchmark. Even the general embedding score requires source attribution. The site gives a TR-TEB mean of 68.22, while the README gives 67.92, tied with F2LLM-v2-14B [1].

Clinical knowledge tests and citation audits examine different points of failure [2,3]. This note examines the step before answer generation, when a retriever selects the text a clinician or downstream system might see. It also measures tokenization separately. Prior work documents variation in tokenization across models and languages [4,5]. Turkish discharge prose and a term such as “nefrotoksisite” offer distinct tests of the same vocabulary.

## 2. Methods

TR-MedTok-Audit contained 5 subsets of 30 texts each. These covered drug product information and patient leaflets (`ilac_kub_kt`), discharge summaries (`klinik_epikriz`), dense medical terminology (`tibbi_terimler`), patient descriptions (`hasta_dili`), and general Turkish (`genel_turkce`). I compared tokens per word and pooled token counts for the 120 medical texts. The general Turkish control remained outside the medical average. Inspection of 12 critical terms provided a separate view of where each tokenizer split a word.

TR-ClinRAG-Bench used 60 unique, non-overlapping synthetic Turkish clinical and pharmacovigilance passages and 60 queries. Each track contained 20 queries. Track A tested drug safety. Track B used 10 hard-negative pairs covering electrolyte polarity, drug names, and treatment context. Examples included hyperkalemia versus hypokalemia, metformin versus metoprolol, and contraindicated versus safe antihypertensives in pregnancy. Track C used patient descriptions without medical Latin. Recall at rank 1 and rank 3 measured whether the intended passage appeared within each cutoff. Mean reciprocal rank through rank 10 (MRR@10) retained information about its position. A trap error meant ranking the designated opposite passage above the intended target passage. I used 5,000 bootstrap resamples for 95% confidence intervals and exact binomial McNemar tests for paired rank 1 outcomes [10].

I downloaded the Bilge weights from official Mirror 2 and verified SHA-256 `8f270631e16abb8292fbee70e6e9d7f0b654f5496274f3d35c7646fc62772d88`. The README similarity test reproduced the reference pattern within BF16 rounding. Row 0 expected `[0.6478, 0.3988, 0.1509, 0.1429]` and returned `[0.6454, 0.4002, 0.1531, 0.1431]`. Row 1 expected `[0.1357, 0.0974, 0.5929, 0.4270]` and returned `[0.1337, 0.0947, 0.5802, 0.4292]`.

All configurations ran on an Apple M1 GPU with 8 GB unified memory using direct-to-MPS weight loading (safetensors for Bilge-embedding-1B and turkish-e5-large; PyTorch binary weights for BAAI/bge-m3). Bilge used native BF16. BAAI/bge-m3 and ytu-ce-cosmos/turkish-e5-large used FP16 [6,7]. The prompted Bilge configuration used the official `prompt_name="query"` and `prompt_name="document"` settings.

## 3. Results

### 3.1 Medical Tokenization Efficiency

Bilge-embedding-1B and Bilge-9B-base shared the same 144k Turkish tokenizer. Independent public weights yielded the same tokenizer SHA-256 `a4dec2a3a50d29eadfda1e2a9ccf2d346dc91064045b0658662e97b4cd106ef1`. On the medical corpus, Bilge used 47.63% fewer tokens than GPT-4 cl100k, 41.3% fewer than Qwen3-8B, 32.8% fewer than GPT-4o o200k, and 23.4% fewer than BGE-m3.

**Table 1. Tokens per word by text type across 7 audited tokenizers, with pooled medical token counts and savings relative to GPT-4 cl100k (Bilge-embedding-1B and Bilge-9B-base produced identical counts and appear on one row).**

| Tokenizer | Drug labels | Discharge | Terms | Patient | General | Medical | Medical tokens | Savings |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bilge-embedding-1B / Bilge-9B-base | 1.664 | 1.513 | 2.143 | 1.517 | 1.252 | 1.664 | 2,108 | 47.63% |
| Gemma-3, Bilge 27B family | 2.370 | 2.272 | 2.912 | 2.182 | 2.085 | 2.388 | 3,025 | 24.84% |
| Qwen3-8B | 2.915 | 2.713 | 3.240 | 2.603 | 2.541 | 2.833 | 3,590 | 10.81% |
| BGE-m3 | 2.223 | 2.089 | 2.525 | 1.964 | 1.613 | 2.171 | 2,751 | 31.65% |
| GPT-4o o200k | 2.503 | 2.386 | 2.889 | 2.268 | 2.200 | 2.477 | 3,138 | 22.04% |
| GPT-4 cl100k | 3.291 | 3.102 | 3.272 | 3.073 | 3.066 | 3.177 | 4,025 | 0.00% |

![Figure 1. Tokens per word across Turkish medical text types and the general Turkish control.](../results/chart_medtok_fertility.png)

Bilge encoded “böbrek yetmezliğinde” as 4 tokens (`bö|brek|yetmez|liğinde`). BGE-m3 needed 5, Qwen3 needed 6, Gemma-3 needed 7, GPT-4o needed 8, and GPT-4 needed 9, a 2.25-fold ratio relative to Bilge. Within Bilge, tokens per word rose 71.2% from general Turkish to dense medical terminology. Some Latin and Greek roots fragmented more in Bilge than in BGE-m3. Bilge split “hiperkalemi” as `hip|erk|al|emi`, while BGE-m3 produced `hiper|kale|mi`. For “nefrotoksisite,” the respective splits were `nef|rot|ok|sis|ite` and `nef|rot|oksi|site`.

### 3.2 Clinical and Pharmacovigilance Retrieval

BGE-m3 had the highest rank 1 recall and the lowest measured latency. At 568M parameters, it was 2.3 times smaller than Bilge and answered queries 5.3 times faster than prompted Bilge on this hardware. Bilge was the only model to retrieve every target within the first 3 passages, with either prompt setting. Against prompted Bilge, the paired rank 1 comparison yielded *p* = 0.125 for BGE-m3, with 0 Bilge-only and 4 BGE-only successes. For turkish-e5-large, the corresponding counts were 1 and 3 (*p* = 0.625).

**Table 2. Retrieval by configuration. Track columns report rank 1 recall. Intervals are bootstrap 95% confidence intervals for overall rank 1 recall.**

| Configuration | R@1, % (95% CI) | R@3, % | MRR@10 | Drug, % | Pairs, % | Lay, % | Traps | ms/query |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bilge, prompted | 91.7 (83.3 to 98.3) | 100.0 | 0.956 | 95.0 | 100.0 | 80.0 | 0/20 | 124.7 |
| Bilge, no prompt | 95.0 (88.3 to 100.0) | 100.0 | 0.972 | 100.0 | 100.0 | 85.0 | 0/20 | 91.1 |
| BGE-m3 | 98.3 (95.0 to 100.0) | 98.3 | 0.987 | 100.0 | 100.0 | 95.0 | 0/20 | 23.3 |
| turkish-e5-large | 95.0 (88.3 to 100.0) | 96.7 | 0.964 | 100.0 | 95.0 | 90.0 | 1/20 | 25.3 |

![Figure 2. Rank 1 recall for drug safety, hard-negative pairs, and lay-language triage.](../results/chart_clinrag_tracks.png)

![Figure 3. Opposite-passage selections on the clinical hard-negative track.](../results/chart_hard_negative_safety.png)

The trap behind the 5.0% error rate for turkish-e5-large concerned a sodium concentration of 158 mmol/L. For Q24, the model ranked P23, on rapid correction of hyponatremia and osmotic demyelination syndrome, above the intended hypernatremia passage, 0.634 versus 0.624. Both passages concerned sodium correction. They addressed opposite electrolyte disturbances. Bilge and BGE-m3 avoided the designated traps on all 20 queries.

### 3.3 Prompt Ablation and Clinical Failure Mode Analysis

Removing Bilge's prompts reduced measured latency by 26.9%. Rank 1 recall rose from 55/60 to 57/60. Q08 and Q50 moved from rank 2 to rank 1, and no target lost a first-place ranking (*p* = 0.500). Reviewing all 5 prompted misses explains what changed and what persisted.

**Q08, colchicine toxicity.** The gout query concerned colchicine with clarithromycin or cyclosporine. Prompted Bilge preferred P15, on clarithromycin and statin-associated rhabdomyolysis, to P08, on colchicine toxicity, 0.535 versus 0.522. The leading passage matched the antibiotic and the interaction context but concerned a different co-medication. Removing the prompts restored P08 to first place.

**Q41, acute coronary syndrome.** The patient described substernal pressure radiating to the left arm and jaw, with sweating and shortness of breath. Prompted Bilge placed P51, on heart failure and orthopnea, first. The coronary syndrome passage P41 ranked second with prompts and third without them. BGE-m3 placed it first and turkish-e5-large placed it sixth.

**Q45, deep vein thrombosis.** All 4 configurations returned P52, on peripheral arterial disease and claudication, for a warm, swollen, painful left calf. The passages shared wording about calf pain and walking. Unilateral warmth and swelling distinguished the intended passage P45. Bilge retained it at rank 2, while BGE-m3 placed it fifth and turkish-e5-large sixth.

**Q50, acute pancreatitis.** The patient described severe belt-like epigastric pain radiating to the back, with relief on leaning forward. Prompted Bilge ranked acute cholecystitis P48 above acute pancreatitis P50, 0.453 versus 0.442. Removing the prompts put pancreatitis first.

**Q58, anaphylaxis.** Lip and tongue swelling, urticaria, and throat tightness began 10 minutes after a new antibiotic pill. Prompted Bilge ranked carbamazepine-associated Stevens-Johnson syndrome P16 first (0.401), *C. difficile* colitis P60 second (0.396), and anaphylaxis P58 third (0.383). Without prompts, colitis led and anaphylaxis moved to second. BGE-m3 and turkish-e5-large both ranked anaphylaxis first. The timing and airway symptoms distinguished the target from the other drug reactions.

## 4. Discussion

A retrieval cutoff changes the practical reading of these results. If a system displays a single passage, BGE-m3 made the fewest errors here. If a reviewer can inspect 3 candidates, Bilge retained every intended passage, including deep vein thrombosis. That distinction matters for the calf query, where every first result pointed to an arterial condition. A correct passage farther down the list helps only if the reader or downstream system actually considers it.

The patient-language track exposed a different weakness from the hard-negative pairs. Bilge distinguished named electrolyte opposites, yet its first result missed the pattern of chest pressure with radiation and the onset of airway symptoms after a drug. Evaluators should retain symptom-based queries alongside terminology pairs and inspect the passage that displaced the target. Removing prompts merits local testing. It improved pancreatitis and colchicine retrieval here, but moved the coronary syndrome passage down a rank.

Token budgets also depend on the family member. The Gemma-3 tokenizer used 43.5% more medical tokens than Bilge-9B-base, 3,025 versus 2,108 for identical text. A pipeline that embeds Turkish drug information with Bilge and passes it to the translation model should budget the passage under each tokenizer. For index planning, Bilge produces 2048 dimensions, compared with 1024 for BGE-m3 and the 560M turkish-e5-large. The Bilge card documents no supported Matryoshka truncation [1,6,7].

Compatibility warrants a reproducibility check. Under `transformers 5.27.0`, `modeling_llama_bidirect.py` emitted deprecation warnings for `AttentionMaskConverter`, whose warning named v5.10 for removal, and `check_model_inputs`. Recording the working version and repeating the README similarity test after an upgrade would help distinguish a loading change from a retrieval change.

The corpus was small, synthetic, and limited to Turkish. Each track contained 20 queries. A clean polarity track cannot establish safety across clinical presentations, and the paired comparisons do not establish a general model ranking. Latency describes this M1 implementation at the stated precisions. The benchmark measured passage rank. It did not assess generated answers, clinician decisions, or patient outcomes.

## 5. Declarations

**Data and code availability.** All benchmark code, synthetic Turkish datasets, raw JSON outputs, and chart scripts are archived at https://github.com/goktugozkanmd/bilge-clinical-eval (code MIT; synthetic data CC BY 4.0). A launch-day summary is posted on the official model discussion board at https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/discussions/1. Zero real patient data were used; TurKMedBench raw cases were excluded pending clinician adjudication.

**License attribution and non-endorsement.** Built with Bilge (https://bilge.gov.tr/license). Bilge ile geliştirilmiştir (https://bilge.gov.tr/license). Independent academic evaluation. Not endorsed, sponsored, or certified by TÜBİTAK or TÜBİTAK BİLGEM. Not medical advice or a clinical decision tool.

**Funding and competing interests.** This work received no external funding. The author declares no competing financial or non-financial interests.

Declaration of generative AI and AI-assisted technologies. AI-assisted tools were used for language editing only. The author reviewed and edited all content and remains fully responsible for the manuscript.

## References

[1] TÜBİTAK BİLGEM. BİLGE Open Model Family (Bilge-embedding-1B, Bilge-9B-base) and License. Released December 11, 2026. Available at: https://www.bilge.gov.tr/ and https://huggingface.co/BILGEM-AI/Bilge-embedding-1B

[2] Singhal K, Azizi S, Tu T, et al. Large language models encode clinical knowledge. Nature. 2023;620(7972):172-180. doi:10.1038/s41586-023-06291-2. PMID: 37438534.

[3] Özkan G. Do Large Language Models Link to Incorrect Citations? A PubMed and DOI Benchmark. Applied Clinical Informatics. 2026;17(4):950-954. doi:10.1055/a-2972-4974. PMID: 42874665.

[4] Rust P, Pfeiffer J, Vulić I, et al. How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics (ACL 2021). 2021:3118-3135. doi:10.18653/v1/2021.acl-long.243.

[5] Petrov A, La Malfa E, Torr PHS, et al. Language Model Tokenizers Introduce Unfairness Between Languages. arXiv preprint arXiv:2305.15425. 2023.

[6] Chen J, Xiao S, Zhang P, et al. M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. arXiv preprint arXiv:2402.03216. 2024.

[7] YTU-CE-COSMOS. turkish-e5-large. Hugging Face Model Repository. 2025. Available at: https://huggingface.co/ytu-ce-cosmos/turkish-e5-large

[8] Gemma Team, Kamath A, Ferret J, et al. Gemma 3 Technical Report. arXiv preprint arXiv:2503.19786. 2025.

[9] Yang A, Li A, Yang B, et al. Qwen3 Technical Report. arXiv preprint arXiv:2505.09388. 2025.

[10] McNemar Q. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. Psychometrika. 1947;12(2):153-157. doi:10.1007/BF02295996.