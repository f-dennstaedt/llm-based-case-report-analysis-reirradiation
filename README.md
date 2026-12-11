# Large Language Model–Based Analysis of Reirradiation Case Report Abstracts

Code and data accompanying the manuscript by Carole Köchli-Bossart, Simon Fauser, Adam Zabini, Paul Windisch, Nikola Cihoric, and Fabio Dennstädt.

The study applied a conditional 61-question extraction schema to 5,728 PubMed records with abstracts. Two reviewers labeled 100 abstracts and a third adjudicated disagreements. The descriptive analysis used the adjudicated answers for all fields in those 100 records and the DeepInfra predictions for the remaining 5,628. Eligibility required TRUE on all four screening questions.

## Reproduce the analysis

From the repository root, use Python 3.12 and install the analysis dependencies:

```text
python -m pip install -r requirements.txt
python analysis/reproduce.py
python analysis/overview_figures.py
python analysis/explore.py
python analysis/cooccurrence_figure.py
python analysis/disease_figure.py
python analysis/intervals.py
python analysis/modalities.py
```

These commands run offline and write tables and figures to `outputs/`. The validation set should contain 18 eligible reports, of which the model selected 16, with zero false positives. The Boolean reference contains 1,016 applicable answers, of which the model returned 969 and matched 923. Across data types, 951 of 1,054 reference answers matched after formatting normalization, counting missing predictions as nonmatches. The descriptive corpus should contain 415 reports (18 adjudicated and 397 model-selected). After three reviewed exclusions for gaps within a regimen, 171 reports contribute to the interval curve, with a median of 48 months.

The descriptive proportions measure how often findings were reported in selected case report abstracts. They cannot establish adverse event incidence, comparative effectiveness, or whether a modality or an interval caused an outcome.

## Contents

| Path | Contents |
| --- | --- |
| `data/pubmed_query.txt` | Saved PubMed query. The Case Reports filter was applied in the interface, with a publication-date cutoff of December 22, 2025. The search log recorded 6,206 hits and 5,728 available abstracts. |
| `data/field_dictionary.csv` | Question numbers, UUIDs, types, wording, and applicability conditions. |
| `data/model_predictions.csv` | Frozen parsed DeepInfra results for the full corpus. `Q1` to `Q61` map to the field dictionary. Blanks can reflect skipped or unavailable answers. |
| `data/validation_labels.csv` | Initial answers from both reviewers and adjudicated values for the 100 validation PMIDs, in question order. Blanks are retained. |
| `data/run_metadata.json` | Settings, completion information, API usage, and extraction status counts for the study run. |
| `analysis/` | Validation metrics, descriptive corpus selection, co-occurrence analyses, interval curves, and modality figures. |
| `extraction/` | Original runner, prompt templates, record order, validation membership, and input checksums. |

## Repeat DeepInfra inference

The repository contains PubMed identifiers and derived values. The original title and abstract text, reviewer workbook, raw API logs, and checkpoints are outside the package. The frozen predictions are sufficient for the offline analyses above.

To repeat the original requests, supply a local copy of the original `input.csv` at `extraction/input.csv`. It must have the archived SHA-256 in `extraction/checksums.json` and the columns `rowId,rowIndex,sourceText,recordKey`. The frozen order and validation subset are in `rows.json` and `validation_rows.json`. A new PubMed export may differ in content or formatting from this snapshot.

```text
python extraction/run_all.py --check
python extraction/run_groundtruth.py --check
```

The checks require neither credentials nor API calls. For a new, billable extraction, set `DEEPINFRA_API_KEY` locally and omit `--check`. The runner uses `openai/gpt-oss-120b`, medium reasoning effort, temperature 0, and a 1,024-token completion cap. It can resume from local checkpoints. The validation-only command is optional because the full run already contains the 100 validation records. New inference outputs are written to separate ignored directories.

The repository layout follows the companion materials for [the earlier radiotherapy and systemic therapy study](https://github.com/f-dennstaedt/radiotherapy-systemic-therapy-interaction-llm-case-report-analysis).
