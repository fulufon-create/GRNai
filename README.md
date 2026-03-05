# GRNai: Gene Regulatory Network AI Starter

This repository is a practical starter kit for building AI models for **Gene Regulatory Network (GRN) inference** using transcriptomics data (including datasets you can export from [CIGS](https://cigs.iomicscloud.com/)).

## What this gives you

- A clean project structure for GRN modeling experiments.
- A baseline model pipeline for **regulator-target edge scoring**.
- Evaluation helpers for AUROC/AUPR against a gold-standard edge list.
- A reproducible config-driven workflow so you can iterate quickly.

> The methodology is inspired by current GRN benchmarking practices (as in recent reviews, including the paper you referenced), while staying practical for your own dataset and compute budget.

## Suggested end-to-end workflow

1. **Collect data from CIGS**
   - Expression matrix: genes x samples (or samples x genes; configurable)
   - Optional metadata: condition, batch, cell type, perturbation labels
   - Optional prior network or TF list (recommended)

2. **Prepare model inputs**
   - Normalize/log-transform counts where needed
   - Keep highly variable genes (HVGs) + known TFs
   - Split into train/validation/test by condition or sample strategy

3. **Train GRN model**
   - Baseline implemented here: per-target tree ensemble importance scoring
   - Build directed regulator -> target edge scores

4. **Evaluate**
   - Compare predicted edges with a known edge list
   - Track AUROC/AUPR and top-k precision

5. **Interpret and iterate**
   - Export top edges for pathway analysis and biological review
   - Try alternative model families (graph neural nets, transformers, probabilistic models)

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m grn_ai.pipeline \
  --expression data/expression.csv \
  --regulators data/regulators.txt \
  --gold-standard data/gold_standard_edges.csv \
  --output outputs
```

## Input formats

### 1) Expression matrix (`--expression`)
- CSV with genes as columns and samples as rows by default.
- If your file is genes x samples, pass `--genes-as-rows`.

### 2) Regulators list (`--regulators`)
- Plain text, one gene symbol per line.

### 3) Gold-standard edges (`--gold-standard`, optional)
- CSV with columns: `regulator,target,label`
- `label` is 1 for true edge, 0 for non-edge.

## Next steps to align with state-of-the-art reviews

To move beyond this baseline toward publishable quality:

- Use **multi-dataset benchmarking** (different tissues/conditions/species).
- Add **causal/perturbation-aware training** when perturb-seq/CRISPR data are available.
- Add **uncertainty calibration** for edge confidence.
- Compare against classic GRN tools and deep learning baselines.
- Evaluate not only global AUPR but also TF-centric and pathway-centric metrics.

## Repository layout

```
src/grn_ai/
  data.py        # Loading and validation
  models.py      # Baseline GRN model
  evaluate.py    # Metrics for edge prediction
  pipeline.py    # CLI pipeline
```

---

If you want, the next iteration can include:
- single-cell specific preprocessing,
- a graph neural network baseline,
- automatic hyperparameter search,
- and experiment tracking (MLflow/W&B).
