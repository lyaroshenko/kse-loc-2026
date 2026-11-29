import argparse, os, json, pickle
import numpy as np, pandas as pd, wandb, torch
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, Trainer, TrainingArguments)
from ner_utils import tokenize_batch, spans_to_bio, predict_probs, GradNormCallback, make_compute_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--run_name", required=True)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--optim", default="adamw_torch")
ap.add_argument("--scheduler", default="linear")
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--n_train", type=int, default=0)
ap.add_argument("--work", default="/kaggle/working")
a = ap.parse_args()

W = a.work
out = f"{W}/preds/{a.run_name}"
os.makedirs(out, exist_ok=True)
spans = lambda col: [[tuple(map(int, x)) for x in s] for s in col]

tok = AutoTokenizer.from_pretrained(a.model)
train = pd.read_parquet(f"{W}/train.parquet")
if a.n_train:
    train = train.head(a.n_train)
val_in = pd.read_parquet(f"{W}/val_in.parquet")
val_test = pd.read_parquet(f"{W}/val_test.parquet")
test = pd.read_parquet(f"{W}/test.parquet")

tr_spans, va_spans = spans(train.spans), spans(val_in.spans)
ds_tr = tokenize_batch(train.text.tolist(), tr_spans, tok, 128)
ds_va = tokenize_batch(val_in.text.tolist(), va_spans, tok, 128)
va_offsets = [spans_to_bio(t, s, tok, 128)["offset_mapping"] for t, s in zip(val_in.text, va_spans)]
va_gold = [[t[x:y] for x, y in s] for t, s in zip(val_in.text, va_spans)]

labels = ["O", "B-LOC", "I-LOC"]
model = AutoModelForTokenClassification.from_pretrained(
    a.model, num_labels=3, id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
    dtype=torch.float32)

args = TrainingArguments(
    output_dir=f"/tmp/{a.run_name}", run_name=a.run_name, report_to="wandb", seed=42,
    learning_rate=a.lr, weight_decay=a.wd, optim=a.optim, lr_scheduler_type=a.scheduler,
    num_train_epochs=a.epochs, max_steps=a.max_steps, warmup_steps=0.1,
    per_device_train_batch_size=32, per_device_eval_batch_size=64, fp16=True,
    eval_strategy="epoch", save_strategy="no", logging_steps=50, dataloader_num_workers=2)

trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_va,
                  data_collator=DataCollatorForTokenClassification(tok),
                  compute_metrics=make_compute_metrics(val_in.text.tolist(), va_offsets, va_gold),
                  callbacks=[GradNormCallback()])
trainer.train()
trainer.evaluate()
json.dump(trainer.state.log_history, open(f"{out}/log_history.json", "w"))

model.eval()
for name, df in [("val_in", val_in), ("val_test", val_test), ("test", test)]:
    probs, offsets = predict_probs(model, tok, df.text.tolist(), max_len=512, stride=128)
    pickle.dump({"probs": probs, "offsets": offsets}, open(f"{out}/{name}.pkl", "wb"))
wandb.finish()
