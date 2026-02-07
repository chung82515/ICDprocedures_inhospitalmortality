# Clinical-T5 Procedure-Based Risk Prediction

This repository provides preprocessing and training scripts for procedure-based clinical
risk prediction using **Clinical-T5**, with internal evaluation on **MIMIC-IV** and external
validation on **MIMIC-III**.

No patient-level data are included. Users must have credentialed access to PhysioNet.

---

## What’s included

### Preprocessing
- Build patient-level **train/validation** cohorts from **MIMIC-IV**
- Construct an **external test set** from **MIMIC-III**
- Enforce leakage-safe design choices (ICD-9 restriction, same-day procedures, patient-level split)

### Models
- **Baseline fine-tuning:** `train_clinical_t5_ihm.py`
- **Single LoRA:** `train_clinical_t5_lora_single_test.py`
- **LoRA Ensemble:** `train_clinical_t5_lora_ensemble_test.py`
- **Bayesian LoRA:** `train_clinical_t5_bayes_lora_test.py`

All models predict **in-hospital mortality** from ordered procedure sequences with age and gender.

---

## Dataset construction (summary)

- **Train/Val:** MIMIC-IV
  - ICD-9 procedures only
  - Same-day procedures relative to admission (mortality task)
  - Patient-level splitting
- **Test:** MIMIC-III (external)
  - Full procedure sequence (timestamps unavailable)
  - Adults aged 18–90 only

See `README_dataset_construction.md` for full details.

---

## Environment setup

```bash
pip install -r requirements.txt
```

(Optionally provide `environment.yml` for exact Conda reproduction.)

---

## Running experiments

```bash
python train_clinical_t5_ihm.py
python train_clinical_t5_lora_single_test.py
python train_clinical_t5_lora_ensemble_test.py
python train_clinical_t5_bayes_lora_test.py
```

---

## Evaluation

- Discrimination: AUROC, AUPRC
- Calibration: NLL, ECE
- Thresholds selected on validation data
- Uncertainty via MC Dropout / Ensembles / Bayesian inference

---

## Compliance

- No raw data are shared
- Users must comply with PhysioNet data use agreements

---

## Citation

Please cite the accompanying publication and the MIMIC-IV / MIMIC-III databases.
