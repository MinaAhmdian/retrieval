# Retrieving Chest Radiograph Exams by Shared Findings and Report Similarity

This repository contains the code for the paper *Retrieving Chest Radiograph Exams by Shared Findings and Report Similarity*. It builds a multi-dataset chest radiograph cohort, evaluates image and report encoders, trains an exam-level encoder, and compares retrieval methods with patient-level statistical analyses.

## Contents

- [Setup](#setup)
- [Workflow](#workflow)
- [Reproducibility notes](#reproducibility-notes)
- [Code guide](#code-guide)
- [License](#license)

## Setup

Clone the repository and create a Python 3.12 environment:

```bash
git clone https://github.com/MinaAhmdian/retrieval.git
cd retrieval
python3.12 -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS/Linux), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The experiments ran with Python 3.12 and PyTorch 2.14.0 on NVIDIA A100 GPUs. If your platform needs a different CUDA build of PyTorch, install that build first, following pytorch.org.

Copy `config.yaml` to a local configuration file, replace the `/PATH` values with your data and output directories, and pass that file to the relevant module. Every output is written under `paths.output_dir`. The configuration also specifies the encoder revisions used in the study.

## Workflow

The code runs from the repository root, which is on the Python path. Each processing step is implemented as a class that receives the configuration and, when needed, a dataset or run name. Call `run()` to execute a step. For example:

```python
from config import Config
from encoders.retrieval import Retrieval

Retrieval(Config("config.yaml"), "mimic").run()
```

This evaluates the public encoders and finding classifier on the MIMIC-CXR test set. Training run names use the format `<backbone>__<configuration>__<seed>`.

Work is saved with a provenance record (`provenance.py`): interrupted steps resume, and completed work is reused only while its inputs and settings are unchanged.

## Reproducibility notes

- **Image data:** The MIMIC-CXR, PadChest, and VinDr-CXR paths refer to the 512-pixel derivatives used in the study. Matching original releases alone does not guarantee identical decoded pixels.
- **CheXtriev population:** Reproducing this comparison requires a study-specific list of 12 training JPEGs that is unavailable in the original-image release. The configuration expects one release-relative path per line. Obtain the list through authorized access.
- **External tools and data:** CheXbert uses its official code and checkpoint (`tools.chexbert`). CheXtriev uses the repository revision in `published.source` with `published/chextriev_adaptation.patch`; its steps run in an environment with that repository's packages.
- **Optional dataset exports:** Downloading CheXpert Plus requires `redivis`; exporting TAIX-Ray requires `pyarrow`.

## Code guide

### Cohort, labels, and evidence

- `prep.chexpert_download.CheXpertDownload` downloads CheXpert Plus; `prep.taix_export.TaixExport` exports TAIX-Ray.
- `corpora.vindr_headers.VinDrHeaders` reads age, sex, and view from VinDr-CXR DICOM headers.
- `cohort.exam_builder.ExamBuilder` loads datasets and selects up to two frontal and two lateral images per exam using the official or patient split.
- `cohort.image_pass.ImagePass` hashes image pixels and computes BioViL-T embeddings for view classification. `cohort.view_classifier.ViewClassifier` assigns views where they are missing. Run the exam builder again with these assignments before building the cohort; this second pass supplies views for Open-I and affected ReXGradient exams.
- `labels.chexbert_labeler.CheXbertLabeler` labels report findings and impressions. `labels.radgraph_annotator.RadGraphAnnotator` extracts RadGraph-XL entities from test reports.
- `cohort_files.evidence_table.EvidenceTable` combines datasets and draws test queries, excluding exams with images duplicated in an earlier split (`duplicate_filter.py`).
- `cohort_files.characteristics.Characteristics` reports dataset and split counts and CheXbert agreement with released labels for MIMIC-CXR and CheXpert Plus. The study cohort contains 1,035,129 exams after 364 duplicate exclusions; its SHA-256 is `b7b371bcaa43ef1870b00791d9b8e064c4b03d04e4a42e81d66c670a2098ce0e`.
- `cohort_files.dataset_table.main_dataset_table` reports exam, patient, query, and archive counts, plus lateral-image, context-text, age, and sex coverage. The overall patient count covers the eight datasets with patient identifiers; VinDr-CXR uses image identifiers. Its companion finding-support table reports positive query and archive counts and the PadChest missing-label bound.

### Public encoders and finding classifier

- `encoders.model_fetcher.ModelFetcher` downloads encoders at the configured revisions; wrappers are in `encoders/models.py`.
- `encoders.image_resizer.ImageResizer`, `encoders.image_embedder.ImageEmbedder`, and `encoders.text_embedder.TextEmbedder` resize and embed images, reports, and context texts.
- `encoders.finding_classifier.FindingClassifier` fits one logistic regression per finding on frozen BioViL-T features.
- `encoders.retrieval.Retrieval` evaluates public-encoder rules and the classifier profile rule on a test archive, writing per-query metrics (`query_metrics.py`, `lib/metrics.py`).
- `encoders.encoder_files.EncoderFiles` combines per-query metrics across test sets and writes query means. `encoders.best_frozen.main_best_frozen` selects the best public-encoder rule for each test set, archive, and metric.

### Exam encoder

- The model is implemented in `lib/exam_encoder.py`, using a backbone with LoRA adapters (`trained_encoder/backbones.py`, `exam_model.py`), losses from `lib/losses.py`, evidence dropout, and ranking rules in `lib/scoring.py`.
- `trained_encoder.slot_image_resizer.SlotImageResizer` resizes images beyond the first frontal and lateral image.
- `trained_encoder.training_texts.TrainingTexts` embeds training reports; `trained_encoder.context_permutations.ContextPermutations` selects shuffled-context donors.
- `trained_encoder.trainer.Trainer` trains a run. `trained_encoder.test_outputs.TestEmbedder` embeds test exams with its selected weights.
- `trained_encoder.trained_retrieval.TrainedRetrieval` evaluates profile, alignment, and two-stage rules. `trained_encoder.model_files.ModelFiles` combines per-query metrics.

### Controls, transfer, and downstream tasks

- `controls.validation` assigns and embeds validation queries (`ValidationAssignments`, `ValidRadGraph`, `ValidEmbedder`, `ValidReportEmbedder`); `controls.controls_retrieval.ValidRetrieval` evaluates candidate depths, and `controls.depth_selection.DepthSelection` selects a depth with `lib/fusion.py`.
- `controls.permutations` draws shuffled-lateral and shuffled-report donors. `controls.replacement_heads` fits a missing head for a model trained with one head. `controls.fusion_model.FusionModel` fuses frontal and lateral images inside the backbone.
- `controls.controls_retrieval.ControlsRetrieval` evaluates controls, shuffled reports, and the selected-depth two-stage rule. `controls.controls_files.ControlsFiles` writes evidence and bootstrap summaries.
- `run_groups.group_retrieval.TransferRetrieval` evaluates models trained without one training dataset; `run_groups.group_files.TransferFiles` combines their evidence and bootstrap summaries.
- `downstream.downstream_predictions.DownstreamPredictions` predicts query findings from retrieved exams. `downstream.downstream_files.DownstreamFiles` computes AUROC and F1 with bootstrap summaries (`downstream_metrics.py`).

### CheXtriev comparison

- `published.population.PublishedPopulation` builds the protocol population from MIMIC-CXR-JPG and Chest ImaGenome scene graphs. `published.crops.PublishedCrops` writes anatomical-region crops.
- `published.chextriev` fetches ResNet-50 weights (`FetchWeights`), trains CheXtriev (`ChextrievTrainer`), and embeds test images (`ChextrievEmbedder`).
- `published.frontal` embeds each test image alone with the exam encoder (`FrontalImages`, `FrontalEmbedder`).
- `published.retrieval.PublishedRetrieval` computes protocol top-5 metrics (`top5.py`). `published.study_common.StudyCommon` evaluates on the common MIMIC-CXR test subset, and `published.files.PublishedFiles` writes evidence and bootstrap summaries.

### Reranking

- `rerank.rerank_retrieval.RerankRetrieval` ranks each test archive with reports in two stages at the selected depth. First-stage rankings use the finding classifier or exam-encoder profile; rerankers use public-encoder rules or exam-encoder alignment. In addition to standard per-query metrics, it reports `Precision at 10`: the share of the ten highest-ranked exams positive for each positive query finding.
- `rerank.rerank_files.RerankFiles` combines evidence and bootstrap summaries, checks consistency with the controls evaluation, and selects the best public-encoder reranker for each first stage, test set, archive, and metric.
- `rerank.rerank_retrieval.DepthRetrieval` evaluates NDCG@10 across `depth.ks` for the exam encoder and the finding classifier with its selected reranker. `rerank.rerank_files.DepthFiles` combines these results.

### Statistical analyses

Each `main_` function takes the path to `config.yaml`.

| Module | Analysis |
| --- | --- |
| `retrieval_levels.main_retrieval_levels` | Per-query retrieval scores, bootstrap standard deviations, and percentile intervals. Rankings specify evidence source (`encoders`, `model`, `controls`, or `transfer`), unit fields from `retrieval_levels.UNIT`, and training seeds. Use `["none"]` for frozen encoders or the classifier; for the full encoder at depth 100, use `controls` evidence and seeds `[42, 1337, 2024]`. Calling with only the config path writes the full method and dataset grid. CheXtriev evaluations use `published.files`. |
| `patient_comparisons.main_patient_comparisons` | Patient-resampled two-stage ranking comparisons, corrected permutation tests across the classifier and eligible frozen rules, equal-patient weighting within findings, and simultaneous within-archive intervals for frozen rules. |
| `final_differences.main_final_differences` | Paired differences between the exam encoder and public encoders, classifier, controls, transfer models, and queries without lateral images or context. Uses query bootstraps and sign-flip permutation tests with Benjamini-Hochberg correction (`lib/stats_utils.py`) within each family. |
| `top_ten_overlap.main_top_ten_overlap` | Abnormal-finding precision among the top ten, bounds on report-entity Dice-threshold overlap, and paired comparisons of full and top-ten rankings, with and without support devices. |
| `paired_retrieval.main_paired_retrieval` | Two-stage versus profile rankings and input-removal tests for queries with a lateral view or history. |
| `paired_retrieval.main_burden` | Query-independent finding-count and training-prevalence comparators in archives with reports. |
| `secondary_patient.main_secondary_patient` | Clustered intervals for the matched CheXtriev comparison and macro AUROC of the two ten-neighbor predictors. |
| `patient_tests.main_patient_tests` | Patient-resampled ablation, baseline, single-head, per-finding, transfer, and CheXtriev comparisons; patient-level NDCG@10 intervals for image-only archives. |
| `extra_differences.main_extra_differences` | Paired comparisons for copied frontal images, shuffled context, missing lateral images or context, and CheXtriev on its protocol and common subset. |
| `rule_differences.main_rule_differences` | Finding-classifier comparisons with public-encoder rules and comparisons among exam-encoder ranking rules. |
| `downstream.downstream_differences.main_downstream_differences` | Exam-encoder retrieved-exam predictions versus finding-classifier predictions. |
| `rerank_tests.main_rerank_tests` | Patient-resampled two-stage reranking comparisons with a shared Benjamini-Hochberg family; simultaneous NDCG@10 intervals over public-encoder rules. |
| `seed_variation.main_seed_variation` | Standard deviation across training seeds from one-row-per-seed summaries. |

## License

See [LICENSE](LICENSE).
