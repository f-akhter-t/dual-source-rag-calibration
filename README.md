# Confidence Calibration in Dual-Source Retrieval-Augmented Biomedical Question Answering

Question IDs, prompts, retrieval identifiers, evaluation code and results for the paper of the same name.

Riktika Talukder, Farhana Akhter Talukder, Zinia Sultana Mukti
International Islamic University Chittagong
*ICEEICT 2027 (conditionally accepted)*

## What the study asks

Some medical question answering systems retrieve published literature, and some also retrieve a similar patient case. We test what the added case does to accuracy and confidence. Two 8B medical language models (Aloe and Med42) answer PubMedQA, BioASQ and MedMCQA questions with no retrieval, literature only, a patient case only, or both. Retrievers, prompts and decoding are held fixed.

![Methodology pipeline](figures/fig1_pipeline.png)

## Main result

Both sources compared with literature only (accuracy difference in percentage points, 95% CI):

| Split | Aloe | Med42 |
|---|---|---|
| PubMedQA test500 (official test set) | −4.2 [−7.4, −1.0] | −6.0 [−9.0, −2.8] |
| PubMedQA val200 | −15.0 [−20.5, −9.5] | −9.0 [−14.0, −4.5] |
| BioASQ | −0.3 [−1.7, +1.2] | −3.0 [−4.5, −1.4] |
| MedMCQA | −0.4 [−2.7, +1.9] | +0.3 [−1.5, +2.1] |

Recalibrated expected calibration error did not change detectably in any of the eight comparisons. AUC comparisons are exploratory.

## Contents

| Path | What it holds |
|---|---|
| `data/rev_release_ids.csv` | 3,741 rows: split, question ID, PubMed ID of the retrieved abstract, PMC-Patients ID of the retrieved case |
| `data/per_question_outputs.csv` | 29,928 rows: model, split, condition, question ID, predicted answer, whether it was correct, and the generation, verification and pipeline confidence |
| `prompts/prompts.json` | System prompts, user-message layouts for each condition, verifier prompt, source-labelling prompts, model names |
| `code/reproduce_tables.py` | Recomputes Tables II to IV from the per-question outputs |
| `code/evaluation.ipynb` | Metrics (exact McNemar test, ten-seed isotonic ECE, AUC, bootstrap intervals) and the additional runs |
| `results/table2_*.csv` to `table4_*.csv` | Tables II to IV of the paper |
| `results/rev_*_summary.json` | Summary of each additional run |
| `figures/` | Figs. 1 to 3 of the paper |
| `requirements.txt` | Package versions |

## Reproduce the main tables

```
pip install numpy scipy scikit-learn
python code/reproduce_tables.py
```

No GPU is needed. The script recomputes the accuracy, ECE, AUC, confidence intervals and Holm-adjusted p values in Tables II to IV from `data/per_question_outputs.csv` and compares them with the published values. It prints `All values reproduced.` when they match. The majority-class column of Table II is not recomputed.

## Where each additional experiment is

| Question | Paper | Notebook job | Result file |
|---|---|---|---|
| Does the order of the sources matter? | V-D | `order_*` | `rev_order_*_summary.json` |
| Does the result hold when the verifier reads the full evidence? | V-C | `wide_aloe` | `rev_wide_aloe_summary.json` |
| What happens without the abstract each question was written from? | V-D | `nosource_aloe_test500` | `rev_nosource_aloe_test500_summary.json` |
| Are the retrieved cases relevant to the question? | V-D | `score_ratings` | `rev_relevance_ratings_summary.json` |

## Data

| Split | Questions | Source |
|---|---|---|
| `val200` | 200 | PubMedQA, drawn with seed 42; not an official split |
| `test500` | 500 | PubMedQA, official test set |
| `bioasq` | 1,541 | BioASQ yes/no questions |
| `medmcqa` | 1,500 | MedMCQA |

Question texts, abstracts and patient notes are not redistributed, because they remain under the terms of their original sources. Use the IDs to fetch them from [PubMedQA](https://github.com/pubmedqa/pubmedqa), [BioASQ](http://bioasq.org), [MedMCQA](https://github.com/medmcqa/medmcqa), [PubMed](https://pubmed.ncbi.nlm.nih.gov) and [PMC-Patients](https://github.com/pmc-patients/pmc-patients).

The full model outputs contain these texts, so only the predictions and confidences are released. The notebook needs the full outputs and does not run from this repository alone. It documents how the additional runs were done. The individual relevance ratings are not included either; their summary is in `results/`.

## Settings

- Models: `HPAI-BSC/Llama3.1-Aloe-Beta-8B` and `m42-health/Llama3-Med42-8B`, 4-bit NF4 with bfloat16 compute
- Decoding: greedy, at most 220 new tokens
- Hardware: one NVIDIA T4

## Citation

See `CITATION.cff`, or use "Cite this repository" on the GitHub page.

## Contact

Farhana Akhter Talukder, f.akhter.t13@gmail.com
