#!/usr/bin/env python
"""
Single‑LoRA fine‑tuning on Clinical‑T5 **with test‑set metrics**.
Run:
    python train_clinical_t5_lora_single_test.py
Requires: peft, bitsandbytes and the helpers in train_clinical_t5_gpu_test.py.
"""

import os, pandas as pd, torch, numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

# —— reuse helpers ——
from train_clinical_t5_ihm import (
    CSV_PATH, MODEL_PATH, OUT_DIR, EPOCHS, BATCH, ACCUM, LR, DEVICE,
    ProcDataset, collate, tok, val_dl, test_dl, ece, eval_epoch_core, print_metrics)

# ---------------- data ----------------
df = pd.read_csv(CSV_PATH)
train_dl = DataLoader(DS(df[df.split == "train"]), BATCH, shuffle=True,
                      collate_fn=collate, pin_memory=True)

# --------------- model ----------------
bnb = BitsAndBytesConfig(load_in_8bit=True)
base = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH,
                                             device_map="auto",
                                             quantization_config=bnb)
lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q","v","k","o"],
                      lora_dropout=0.05, bias="none", task_type="SEQ_2_SEQ_LM")
model = get_peft_model(base, lora_cfg).to(DEVICE)
optim = torch.optim.AdamW(model.parameters(), lr=LR)

# --------------- training -------------
for ep in range(1, EPOCHS + 1):
    model.train(); tot = steps = 0
    for batch in tqdm(train_dl, desc=f"single‑LoRA ep{ep}", unit="b"):
        steps += 1
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        loss = model(**batch).loss / ACCUM
        loss.backward()
        if steps % ACCUM == 0 or steps == len(train_dl):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step(); optim.zero_grad()
        tot += loss.item() * ACCUM
    print(f"Epoch {ep} train loss {tot/steps:.4f}")
    p_val, y_val = eval_epoch_core(model, val_dl)
    print_metrics(p_val, y_val, tag=f"VAL ep{ep}")

# --------------- TEST evaluation -------------
print("🏁  final TEST evaluation …")
p_test, y_test = eval_epoch_core(model, test_dl)
print_metrics(p_test, y_test, tag="TEST")

# --------------- save adapter ---------------
save_dir = os.path.join(OUT_DIR, "_lora_single_test")
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir); tok.save_pretrained(save_dir)
print("✅  LoRA adapter saved to", save_dir)

