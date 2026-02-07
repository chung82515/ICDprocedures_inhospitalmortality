#!/usr/bin/env python
"""
Bayesian‑LoRA fine‑tuning on Clinical‑T5, emitting VAL and TEST metrics.
Run:
    python train_clinical_t5_bayes_lora_test.py
Requires: peft, torchdiffeq (for some users), torch ≥2.0.
"""

import os, pandas as pd, torch, torch.nn as nn, numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer


from train_clinical_t5_ihm import (
    CSV_PATH, MODEL_PATH, OUT_DIR, EPOCHS, BATCH, ACCUM, LR, DEVICE,
    ProcDataset, collate, tok, val_dl, test_dl, ece, eval_epoch_core, print_metrics)

# ---------- Bayesian linear building block ----------
class BayesLinear(nn.Linear):
    def __init__(self, in_f, out_f, bias=False):
        super().__init__(in_f, out_f, bias)
        self.rho = nn.Parameter(torch.full_like(self.weight, -5.0))
    def sample_w(self):
        sigma = torch.log1p(torch.exp(self.rho))
        eps = torch.randn_like(sigma)
        return self.weight + sigma * eps
    def kl(self, prior_sigma=1.0):
        sigma = torch.log1p(torch.exp(self.rho))
        return (torch.log(prior_sigma / sigma) +
               (sigma.pow(2) + self.weight.pow(2)) / (2 * prior_sigma ** 2) - 0.5).sum()
    def forward(self, x):
        return nn.functional.linear(x, self.sample_w(), self.bias)

class BayesLoraLayer(LoraLayer):
    def reset_lora_parameters(self):
        self.lora_A = BayesLinear(self.in_features, self.r, bias=False)
        self.lora_B = BayesLinear(self.r, self.out_features, bias=False)

# ---------- model ----------
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, device_map="auto")
lora_cfg = LoraConfig(r=8, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="SEQ_2_SEQ_LM", target_modules=["q","v","k","o"],
                      lora_layer_cls=BayesLoraLayer)
model = get_peft_model(base, lora_cfg).to(DEVICE)
optim = torch.optim.AdamW(model.parameters(), lr=LR)
BETA = 1e-4  # KL weight

df = pd.read_csv(CSV_PATH)
train_dl = DataLoader(DS(df[df.split == "train"]), BATCH, shuffle=True,
                      collate_fn=collate, pin_memory=True)

# ---------- helpers ----------

def _kl_total(m):
    return sum(l.lora_A.kl() + l.lora_B.kl() for l in m.modules() if isinstance(l, BayesLoraLayer))

# ---------- training ----------
for ep in range(1, EPOCHS + 1):
    model.train(); tot = steps = 0
    for batch in tqdm(train_dl, desc=f"Bayes‑LoRA ep{ep}", unit="b"):
        steps += 1
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        nll = model(**batch).loss / ACCUM
        loss = nll + BETA * _kl_total(model)
        loss.backward()
        if steps % ACCUM == 0 or steps == len(train_dl):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); optim.zero_grad()
        tot += loss.item() * ACCUM
    print(f"Epoch {ep} ELBO {tot/steps:.4f}")
    p_val, y_val = eval_epoch_core(model, val_dl, mc_samples=20)
    print_metrics(p_val, y_val, tag=f"VAL Bayes ep{ep}")

# ---------- TEST evaluation ----------
print("🏁  final TEST evaluation …")
p_test, y_test = eval_epoch_core(model, test_dl, mc_samples=20)
print_metrics(p_test, y_test, tag="TEST Bayes")

# ---------- save ----------
save_dir = os.path.join(OUT_DIR, "bayes_lora_test")
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
print("✅  Bayesian LoRA saved to", save_dir)

