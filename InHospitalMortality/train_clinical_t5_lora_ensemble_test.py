#!/usr/bin/env python
"""
LoRA‑Ensemble fine‑tuning (N adapters) on Clinical‑T5 with test metrics.
Run:
    python train_clinical_t5_lora_ensemble_test.py
"""

import os, random, numpy as np, pandas as pd, torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel
from tqdm import tqdm

from train_clinical_t5_ihm import (
    CSV_PATH, MODEL_PATH, OUT_DIR, EPOCHS, BATCH, ACCUM, LR, DEVICE,
    ProcDataset, collate, tok, val_dl, test_dl, ece, eval_epoch_core, print_metrics, _prob_death)

N = 5
BASE_SEED = 42
root = Path(OUT_DIR) / "lora_ensemble_test"
root.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
train_dl = DataLoader(DS(df[df.split == "train"]), BATCH, shuffle=True,
                      collate_fn=collate, pin_memory=True)

# ---------- helper to train a single adapter ----------

def train_adapter(seed: int, save_path: Path):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    bnb = BitsAndBytesConfig(load_in_8bit=True)
    base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH,
                                                 device_map="auto",
                                                 quantization_config=bnb)
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q","v","k","o"],
                     lora_dropout=0.05, bias="none", task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(base, cfg).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for i, batch in enumerate(train_dl, 1):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            (model(**batch).loss / ACCUM).backward()
            if i % ACCUM == 0 or i == len(train_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step(); optim.zero_grad()
    model.save_pretrained(save_path)

# ---------- train N adapters (if needed) -------------
for i in range(N):
    sp = root / f"run{i}"
    if not any(sp.iterdir()):
        print(f"🔧 training adapter {i}")
        train_adapter(BASE_SEED + i, sp)
    else:
        print(f"↺ adapter {i} exists, skipping")

# ---------- load ensemble ---------------------------
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, device_map="auto")
adapters = [PeftModel.from_pretrained(base, root / f"run{i}") for i in range(N)]

@torch.no_grad()
def ensemble_prob(batch):
    ps = [_prob_death(m, batch) for m in adapters]
    return torch.stack(ps).mean(0)

# ---------- validation & test -----------------------
p_val, y_val = eval_epoch_core(adapters[0], val_dl, prob_fn=ensemble_prob)
print_metrics(p_val, y_val, tag="VAL ensemble")

p_test, y_test = eval_epoch_core(adapters[0], test_dl, prob_fn=ensemble_prob)
print_metrics(p_test, y_test, tag="TEST ensemble")

