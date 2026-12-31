# Confidence Calibration in Dual-Source Retrieval-Augmented Biomedical Question Answering

Question IDs, prompts, retrieval identifiers, evaluation code and result summaries for the paper of the same name (Riktika Talukder, Farhana Akhter Talukder, Zinia Sultana Mukti; ICEEICT 2027).

The study compares four evidence conditions (no retrieval, literature only, patient case only, and both) for two 8B medical language models, Aloe and Med42, on PubMedQA, BioASQ and MedMCQA.

## Contents

| Path | What it holds |
|---|---|
| `data/rev_release_ids.csv` | For every question: split, question ID, PubMed ID of the retrieved abstract and PMC-Patients ID of the retrieved case |
| `prompts/prompts.json` | System prompts for each dataset, the verifier prompt, the user-message format and the model names |
| `code/evaluation.ipynb` | Metrics (accuracy, exact McNemar test, ten-seed isotonic ECE, AUC, bootstrap intervals) and the additional runs: source order, full verifier window, source abstract removed |
| `results/*.json` | Summary of each additional run |

Splits: `val200` is 200 PubMedQA questions drawn with seed 42 and is not an official split. `test500` is the official PubMedQA test set. `bioasq` has 1,541 yes/no questions and `medmcqa` has 1,500 questions.

## What is not included

The question texts, abstracts and patient notes are not redistributed, because they remain under the terms of their original sources. Use the IDs to fetch them from [PubMedQA](https://github.com/pubmedqa/pubmedqa), [BioASQ](http://bioasq.org), [MedMCQA](https://github.com/medmcqa/medmcqa), [PubMed](https://pubmed.ncbi.nlm.nih.gov) and [PMC-Patients](https://github.com/pmc-patients/pmc-patients). The stored model outputs that the notebook reads contain these texts, so they are not included either. The notebook therefore documents the method and needs those files to run.

## Settings

- Models: `HPAI-BSC/Llama3.1-Aloe-Beta-8B` and `m42-health/Llama3-Med42-8B`, 4-bit NF4 with bfloat16 compute
- Decoding: greedy, at most 220 new tokens
- Software: `transformers==4.46.3`, `accelerate==1.1.1`
- Hardware: one NVIDIA T4

## Contact

Farhana Akhter Talukder, f.akhter.t13@gmail.com
