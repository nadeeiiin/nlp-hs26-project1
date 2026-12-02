"""Shared code for the transformer models (07 random init, 08 pretrained): input formats, dataset, collate, training loop.

"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoModelForMultipleChoice, get_scheduler

from preprocessing import normalize_apostrophes

INPUT_FORMATS = ("A", "B")
INPUT_MODES = ("full", "hyponly")


def encode_candidate(tokenizer, o1: str, h: str, o2: str, input_format: str, input_mode: str = "full") -> list[int]:
    """Token ids of one candidate.
    A: pair (O1 O2, h)       -> <s> O1 O2 </s></s> h </s>
    B: story order           -> <s> O1 </s> h </s> O2 </s>
    input_mode="hyponly" (ablation): only the hypothesis -> <s> h </s> (input_format is ignored)"""
    o1, h, o2 = (normalize_apostrophes(t) for t in (o1, h, o2))
    if input_mode == "hyponly":
        return tokenizer(h)["input_ids"]
    if input_mode != "full":
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    if input_format == "A":
        return tokenizer(f"{o1} {o2}", h)["input_ids"]
    if input_format == "B":
        sep = tokenizer.sep_token
        return tokenizer(f"{o1}{sep}{h}{sep}{o2}")["input_ids"]
    raise ValueError(f"input_format must be one of {INPUT_FORMATS}, got {input_format!r}")


class ARTMultipleChoiceDataset(Dataset):
    """Per example: ([ids candidate 1, ids candidate 2], label)."""

    def __init__(self, split, tokenizer, input_format: str = "A", input_mode: str = "full"):
        self.items = []
        for ex in split:
            cands = [encode_candidate(tokenizer, ex["observation_1"], ex[h], ex["observation_2"], input_format, input_mode)
                     for h in ("hypothesis_1", "hypothesis_2")]
            self.items.append((cands, int(ex["label"])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id: int):
    """Pads all candidates of a batch to the longest sequence in the batch -> input_ids/attention_mask [B, 2, max_len]."""
    def collate(batch):
        cands, labels = zip(*batch)
        max_len = max(len(c) for pair in cands for c in pair)
        input_ids = torch.full((len(batch), 2, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), 2, max_len), dtype=torch.long)
        for i, pair in enumerate(cands):
            for j, ids in enumerate(pair):
                input_ids[i, j, :len(ids)] = torch.tensor(ids)
                attention_mask[i, j, :len(ids)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": torch.tensor(labels)}
    return collate


def build_model(model_name: str, pretrained: bool):
    """pretrained=True: pretrained encoder + new multiple-choice head.
    pretrained=False: identical architecture (same config), all weights random."""
    if pretrained:
        return AutoModelForMultipleChoice.from_pretrained(model_name)
    return AutoModelForMultipleChoice.from_config(AutoConfig.from_pretrained(model_name))


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Mean loss, accuracy and share of h2 predictions."""
    model.eval()
    total_loss, correct, pred_h2, n = 0.0, 0, 0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        preds = out.logits.argmax(dim=-1)
        bs = batch["labels"].size(0)
        total_loss += out.loss.item() * bs
        correct += (preds == batch["labels"]).sum().item()
        pred_h2 += (preds == 1).sum().item()
        n += bs
    return {"loss": total_loss / n, "acc": correct / n, "pred_h2_share": pred_h2 / n}


def train(model, datasets: dict, config: dict, collate, device, run=None, ckpt_path=None):
    """AdamW + linear warmup/decay, gradient clipping, early stopping on val ACCURACY (patience in epochs),
    best checkpoint by val accuracy. Returns the model with the best weights + best metrics.
    config["min_delta"]: val acc must improve by MORE than this to count as a new best (0 = any improvement)."""
    train_loader = DataLoader(datasets["train"], batch_size=config["batch_size"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(datasets["validation"], batch_size=config["batch_size"], collate_fn=collate)

    # no weight decay for biases and LayerNorm weights
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": config["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(params, lr=config["lr"])
    total_steps = len(train_loader) * config["max_epochs"]
    
    if config.get("scheduler", "linear") == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["lr"],
            total_steps=total_steps,
            pct_start=config.get("pct_start", 0.3),
            anneal_strategy="cos",
            cycle_momentum=True, #default
        )
    else:   # any Hugging Face scheduler by name
        scheduler = get_scheduler(config.get("scheduler", "linear"), optimizer,
                                  num_warmup_steps=int(config["warmup_ratio"] * total_steps),
                                  num_training_steps=total_steps)

    best = {"val_acc": -1.0, "val_loss": None, "epoch": None}
    epochs_without_improvement = 0
    model.to(device)

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["grad_clip"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            bs = batch["labels"].size(0)
            total_loss += out.loss.item() * bs
            correct += (out.logits.argmax(dim=-1) == batch["labels"]).sum().item()
            n += bs
            if run is not None:
                run.log({"train/loss_step": out.loss.item(), "train/lr": scheduler.get_last_lr()[0],
                         "train/grad_norm": grad_norm.item()})

        val = evaluate(model, val_loader, device)
        metrics = {"epoch": epoch, "train/loss": total_loss / n, "train/acc": correct / n,
                   "val/loss": val["loss"], "val/acc": val["acc"], "val/pred_h2_share": val["pred_h2_share"]}
        print(f"epoch {epoch:2d} | train loss {metrics['train/loss']:.4f} acc {metrics['train/acc']:.3f} "
              f"| val loss {val['loss']:.4f} acc {val['acc']:.3f}")
        if run is not None:
            run.log(metrics)

        if val["acc"] > best["val_acc"] + config["min_delta"]:
            best = {"val_acc": val["acc"], "val_loss": val["loss"], "epoch": epoch}
            epochs_without_improvement = 0
            if ckpt_path is not None:
                torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["patience"]:
                print(f"early stopping after epoch {epoch} (best epoch {best['epoch']})")
                break

    if run is not None:
        run.summary.update({"best/val_acc": best["val_acc"], "best/val_loss": best["val_loss"],
                            "best/epoch": best["epoch"]})
    if ckpt_path is not None:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model, best
