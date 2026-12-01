# Cross-Lingual Speech Emotion Recognition Benchmark

Code, split metadata, results and statistics for the paper
**"Beyond Language Mismatch: A Controlled Benchmark of Handcrafted, Self-Supervised and Weakly Supervised Representations for Cross-Lingual Speech Emotion Recognition"** ([Authors], 2026).

The study evaluates eGeMAPS descriptors and frozen WavLM-base+, XLS-R 300M, Whisper-small and emotion2vec-base representations, fine-tuned variants of two encoders, and a late-fusion ensemble on eight emotional speech corpora in five languages (11,282 clips, four classes: angry, happy, neutral, sad) under within-corpus, cross-corpus and leave-one-language-out (LOLO) protocols. Every result is reported under a strict protocol (no target information) and after label-free per-corpus standardisation (corpus-z).

## Repository layout

All files are kept at the top level of the repository.

| Files | Content |
|---|---|
| `SER_cross_lingual.ipynb`, `Journal.ipynb`, `Journal_Azeem_Continue.ipynb` | Colab notebooks for feature extraction, probes, fine-tuning, fusion, statistics and SHAP analysis |
| `*.csv` | Result tables (`lolo_ser_results.csv`, `fusion_results.csv`, `final_statistics.csv`, summary tables), learned layer weights, prediction files and the corpus manifest with file identifiers, speakers, labels, languages and folds |
| `fig*.png` | Figures used in the paper |
| `README.md`, `LICENSE`, `CITATION.cff` | Documentation, licence and citation file |

## Data

The audio corpora are third-party resources and are **not** redistributed here. Obtain them from their original providers: CREMA-D, RAVDESS, SAVEE, TESS, EmoDB, EMOVO, ShEMO and the Urdu emotional speech corpus. The corpus manifest in the CSV files lists the identifiers, speakers, labels and splits needed to rebuild every experiment.

Cached layer-wise embeddings (mean-pooled) are archived separately: see the Zenodo record linked below.

## Reproducing the experiments

1. Download the corpora and place them as described in the first notebook.
2. Run the feature-extraction cells (WavLM-base+, XLS-R 300M, Whisper-small, emotion2vec-base via FunASR, eGeMAPS via openSMILE).
3. Run the probe cells (three seeds: 0, 1, 2; strict and corpus-z; adversarial weight 0.0 and 0.1).
4. Run the fine-tuning cells (XLS-R 300M and WavLM-base+, adversarial weight 0.1, three seeds) and the fusion cell.
5. Run the summary and statistics cells to regenerate the tables and figures.

## Environment

Google Colab, single NVIDIA Tesla T4 GPU; PyTorch, Hugging Face Transformers, FunASR 1.4.29, scikit-learn, XGBoost, openSMILE and SHAP. Record exact versions with `pip freeze` and add them as `requirements.txt` before release.

## Statistics

Differences are tested on the eight per-corpus UAR values (exact two-sided Wilcoxon signed-rank test, bootstrap confidence intervals over corpora, Holm correction within the confirmatory family). See `final_statistics.csv`.

## Citation

See `CITATION.cff`. Archived release: [Zenodo DOI].

## Licence

Code: MIT (see `LICENSE`). Result tables and figures: CC BY 4.0.
