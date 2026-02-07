#!/usr/bin/env python
"""
Clinical-T5 fine-tuning for IN-HOSPITAL SURVIVAL prediction
Target:
  died_in_hosp = 0 → survived
  died_in_hosp = 1 → death
"""

import ast, os, numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Dataset
from transformers import T5ForConditionalGeneration, T5TokenizerFast, logging
from sklearn.metrics import (
    accuracy_score, log_loss, precision_score, f1_score,
    matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix
)
from tqdm import tqdm
logging.set_verbosity_error()

# ----------------- hyper-params & paths ------------------------------
CSV_PATH   = "./proc_survival_test_mimic3.csv"
MODEL_PATH = "../T5/clinical-t5/Clinical-T5-Large"
OUT_DIR    = "./clinical_t5_large_ihm"
EPOCHS     = 3
BATCH      = 4
ACCUM      = 4
LR         = 5e-5
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MAX_IN     = 512
MAX_OUT    = 6
# --------------------------------------------------------------------

print(f"🚀 device = {DEVICE}")
df = pd.read_csv(CSV_PATH)

tok = T5TokenizerFast.from_pretrained(MODEL_PATH)

# ---------------------- dataset helpers -----------------------------

def make_input(proc_codes, age, gender):
    return f"PROC_CODES: {' '.join(proc_codes)} ; AGE: {int(age)} ; GENDER: {gender}"

class ProcDataset(Dataset):
    def __init__(self, sub_df):
        self.src = sub_df.apply(
            lambda r: make_input(ast.literal_eval(r.proc_seq), r.age, r.gender),
            axis=1
        ).tolist()

        # IHM target
        self.tgt = sub_df.died_in_hosp.map({
            0: "survived",
            1: "death"
        }).tolist()

    def __len__(self):
        return len(self.tgt)

    def __getitem__(self, idx):
        return self.src[idx], self.tgt[idx]

def collate(batch):
    xs, ys = zip(*batch)

    enc = tok(
        list(xs),
        padding=True,
        truncation=True,
        max_length=MAX_IN,
        return_tensors="pt"
    )

    tgt = tok(
        list(ys),
        padding=True,
        truncation=True,
        max_length=MAX_OUT,
        return_tensors="pt"
    ).input_ids

    empty = (tgt == tok.pad_token_id).all(dim=1)
    tgt[empty, 0] = tok.eos_token_id
    tgt[tgt == tok.pad_token_id] = -100
    enc["labels"] = tgt
    return enc

# ------------------ dataloaders -------------------------------------
train_dl = DataLoader(
    ProcDataset(df[df.split == "train"]),
    BATCH, shuffle=True, collate_fn=collate, pin_memory=True
)
val_dl = DataLoader(
    ProcDataset(df[df.split == "val"]),
    BATCH, shuffle=False, collate_fn=collate, pin_memory=True
)
test_dl = DataLoader(
    ProcDataset(df[df.split == "test"]),
    BATCH, shuffle=False, collate_fn=collate, pin_memory=True
)

# ------------------ model & optimiser -------------------------------
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE)
optim = torch.optim.AdamW(model.parameters(), lr=LR)

# ------------------ calibration helper ------------------------------
def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.any():
            err += abs(y[m].mean() - p[m].mean()) * (m.sum() / len(p))
    return err

# ------------------ evaluation helpers ------------------------------
_DEATH_ID   = tok("death").input_ids[0]
_SURVIVE_ID = tok("survived").input_ids[0]

def _prob_survival(model, batch):
    logits = model(**batch).logits[:, 0, :]
    return torch.sigmoid(logits[:, _SURVIVE_ID] - logits[:, _DEATH_ID])

def eval_epoch_core(model, dl, mc_samples=1):
    model.eval()
    probs, labels = [], []

    with torch.no_grad():
        for batch in dl:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            p = torch.zeros(batch["input_ids"].size(0), device=DEVICE)
            for _ in range(mc_samples):
                p += _prob_survival(model, batch)
            p = (p / mc_samples).cpu().numpy()
            probs.append(p)

            for ids in batch["labels"]:
                keep = [i for i in ids.tolist() if i >= 0]
                text = tok.decode(keep, skip_special_tokens=True).strip().lower()
                labels.append(1 if text == "survived" else 0)

    return np.concatenate(probs), np.array(labels, dtype=int)

def print_metrics(p, y, tag="VAL"):
    yhat = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()

    print(f"── {tag} ──")
    print(f"Acc  {accuracy_score(y,yhat):.4f} | "
          f"NLL {log_loss(y,p):.4f} | "
          f"ECE {ece(p,y):.4f}")
    print(f"Spec {tn/(tn+fp):.4f} | "
          f"Prec {precision_score(y,yhat,zero_division=0):.4f} | "
          f"F1 {f1_score(y,yhat):.4f}")
    print(f"MCC  {matthews_corrcoef(y,yhat):.4f} | "
          f"AUROC {roc_auc_score(y,p):.4f} | "
          f"AUPRC {average_precision_score(y,p):.4f}\n")

# ------------------ training loop -----------------------------------
for ep in range(1, EPOCHS + 1):
    model.train()
    tot = steps = 0

    for batch in tqdm(train_dl, desc=f"epoch {ep}", unit="b"):
        steps += 1
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        loss = model(**batch).loss / ACCUM
        loss.backward()

        if steps % ACCUM == 0 or steps == len(train_dl):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()

        tot += loss.item() * ACCUM

    print(f"Epoch {ep} train loss {tot/steps:.4f}")

    p_val, y_val = eval_epoch_core(model, val_dl)
    print_metrics(p_val, y_val, tag=f"VAL ep{ep}")

# ------------------ test evaluation ---------------------------------
print("🏁 Final TEST evaluation")
p_test, y_test = eval_epoch_core(model, test_dl)
print_metrics(p_test, y_test, tag="TEST")

# ------------------ save model --------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
print("✅ saved model to", OUT_DIR)

