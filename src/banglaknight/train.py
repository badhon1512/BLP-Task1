import argparse
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field, fields
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import Encoded, build_splits, eval_batches, join_forms, load_split, make_normalizer, train_batches
from .decision import evaluate_probs
from .losses import Objective, class_weights
from .metrics import NUM_LABELS

log = logging.getLogger("banglaknight")


@dataclass
class Config:
    name: str = "debug"
    model: str = "csebuetnlp/banglabert"
    data_dir: str = "data/raw"
    out_dir: str = "runs"
    split: str = "dev"  # dev | cv | full
    fold: int = 0
    n_folds: int = 5
    fold_seed: int = 13
    seed: int = 42
    max_len: int = 512
    normalize: str = "nfkc"
    join_forms: bool = False  # one input per prompt holding all three forms
    epochs: int = 4
    batch_prompts: int = 8
    batch_tokens: int = 0  # >0: fill batches with whole prompts up to this many padded tokens
    grad_accum: int = 1
    lr: float = 3e-5
    head_lr: float = 1e-4
    llrd: float = 1.0  # per-layer lr multiplier, from the top encoder layer down
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    decay_epochs: float = 0  # cosine horizon; 0 = epochs. The lr then stays at min_lr_ratio.
    min_lr_ratio: float = 0.05
    evals_per_epoch: int = 1
    max_grad_norm: float = 1.0
    class_weight_power: float = 0.0
    label_smoothing: float = 0.0
    consistency_weight: float = 0.0
    usr_weight: float = 0.0
    freeze_embeddings: bool = False
    grad_checkpointing: bool = False
    load_in_4bit: bool = False
    lora_r: int = 0  # 0 = full fine-tuning
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    eval_tokens: int = 32768
    blind_files: list[str] = field(default_factory=lambda: ["devtest.csv"])
    save_model: bool = False
    max_prompts: int = 0
    select_by: str = "crossfit_defense"
    patience: int = 0  # stop after this many evals without improvement; 0 = never
    overwrite: bool = False

    @property
    def run_dir(self):
        tag = f"fold{self.fold}" if self.split == "cv" else self.split
        return Path(self.out_dir) / self.name / f"{tag}_seed{self.seed}"


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="YAML file")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config fields")
    args = parser.parse_args()
    values = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    for item in args.set:
        key, value = item.split("=", 1)
        values[key] = yaml.safe_load(value)
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    return Config(**values)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(cfg, dtype):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {}
    if cfg.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs = {"dtype": dtype, "device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True)}
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model, num_labels=NUM_LABELS, **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id  # decoder models pool the last non-pad token
    if cfg.freeze_embeddings:
        model.get_input_embeddings().requires_grad_(False)
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if cfg.lora_r:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                                                 lora_dropout=cfg.lora_dropout, target_modules="all-linear"))
    if not cfg.load_in_4bit:
        model.cuda()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("%s: %.0fM trainable / %.0fM parameters", cfg.model, trainable / 1e6,
             sum(p.numel() for p in model.parameters()) / 1e6)
    return tokenizer, model


def trainable_state(model):
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}


def layer_lr(name, cfg, num_layers):
    if cfg.llrd == 1.0:
        return cfg.lr
    match = re.search(r"\.layers?\.(\d+)\.", name)
    depth = int(match.group(1)) + 1 if match else (0 if "embed" in name else num_layers + 1)
    return cfg.lr * cfg.llrd ** (num_layers + 1 - depth)


def build_optimizer(model, cfg):
    base = {id(p) for p in model.base_model.parameters()}
    num_layers = getattr(model.config, "num_hidden_layers", 0)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if cfg.lora_r:
            lr = cfg.lr if "lora_" in name else cfg.head_lr
        elif id(p) in base:
            lr = layer_lr(name, cfg, num_layers)
        else:
            lr = cfg.head_lr
        decay = 0.0 if p.ndim == 1 else cfg.weight_decay
        groups.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()],
                             fused=True)


def build_scheduler(optimizer, cfg, steps_per_epoch):
    horizon = max(2, int((cfg.decay_epochs or cfg.epochs) * steps_per_epoch))
    warmup = max(1, int(cfg.warmup_ratio * horizon))

    def factor(step):
        if step < warmup:
            return step / warmup
        progress = min(1.0, (step - warmup) / (horizon - warmup))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict(model, enc, pad_id, cfg, dtype):
    model.eval()
    probs = np.zeros((len(enc), NUM_LABELS), dtype=np.float32)
    for idx in eval_batches(enc, cfg.eval_tokens):
        batch = enc.batch(idx, pad_id, "cuda")
        with torch.autocast("cuda", dtype=dtype):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        probs[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
    return probs


def encode(df, tokenizer, cfg, normalize):
    if not cfg.join_forms:
        return Encoded(df, tokenizer, cfg.max_len, normalize), np.arange(len(df))
    joint = join_forms(df)
    rows = pd.Index(joint["prompt_id"]).get_indexer(df["prompt_id"])
    return Encoded(joint, tokenizer, cfg.max_len, normalize), rows


def save_probs(df, probs, path):
    cols = [c for c in ("id", "prompt_id", "form", "label") if c in df]
    out = df[cols].copy()
    out[[f"p{k}" for k in range(NUM_LABELS)]] = probs
    out.to_csv(path, index=False)


def setup_logging(run_dir):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run_dir / "train.log", "w", "utf-8")])
    for noisy in ("transformers", "huggingface_hub", "httpx"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def main():
    cfg = parse_config()
    run_dir = cfg.run_dir
    if (run_dir / "history.json").exists() and not cfg.overwrite:
        raise SystemExit(f"{run_dir} already has results; pass --set overwrite=true to replace them")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    setup_logging(run_dir)
    seed_everything(cfg.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer, model = load_model(cfg, dtype)

    normalize = make_normalizer(cfg.normalize)
    train_df, eval_df = build_splits(cfg)
    train_enc, _ = encode(train_df, tokenizer, cfg, normalize)
    eval_enc, eval_rows = (None, None) if eval_df is None else encode(eval_df, tokenizer, cfg, normalize)
    log.info("%s | train %d rows (%.1f%% truncated) | eval %s rows", cfg.model, len(train_enc),
             100 * train_enc.truncated, len(eval_enc) if eval_enc else 0)

    weight = class_weights(train_enc.labels, NUM_LABELS, cfg.class_weight_power) if cfg.class_weight_power else None
    objective = Objective(weight, cfg.label_smoothing, cfg.consistency_weight, cfg.usr_weight).cuda()
    optimizer = build_optimizer(model, cfg)
    make_batches = partial(train_batches, train_enc, cfg.batch_prompts, max_tokens=cfg.batch_tokens)
    n_batches = len(make_batches(rng=np.random.default_rng(0)))
    scheduler = build_scheduler(optimizer, cfg, math.ceil(n_batches / cfg.grad_accum))
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    rng = np.random.default_rng(cfg.seed)
    pad_id = tokenizer.pad_token_id
    log.info("%d micro-batches per epoch, %d optimizer steps", n_batches, math.ceil(n_batches / cfg.grad_accum))

    best, best_state, history, stale = None, None, [], 0
    start, losses = time.time(), []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        batches = make_batches(rng=rng)
        eval_steps = {round(len(batches) * k / cfg.evals_per_epoch) for k in range(1, cfg.evals_per_epoch + 1)}
        for step, idx in enumerate(batches, 1):
            batch = train_enc.batch(idx, pad_id, "cuda")
            with torch.autocast("cuda", dtype=dtype):
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = objective(logits, batch["labels"], batch["group"])
            scaler.scale(loss / cfg.grad_accum).backward()
            losses.append(loss.item())
            if step % cfg.grad_accum == 0 or step == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                log.info("epoch %d step %d/%d loss %.4f lr %.2e", epoch, step, len(batches),
                         np.mean(losses[-200:]), scheduler.get_last_lr()[0])
            if step not in eval_steps:
                continue

            record = {"epoch": round(epoch - 1 + step / len(batches), 2), "loss": float(np.mean(losses)),
                      "minutes": (time.time() - start) / 60, "max_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
            start, losses = time.time(), []
            if eval_enc is not None:
                probs = predict(model, eval_enc, pad_id, cfg, dtype)[eval_rows]
                model.train()
                record.update(evaluate_probs(probs, eval_df["label"], eval_df["form"], eval_df["prompt_id"]))
                if best is None or record[cfg.select_by] > best[cfg.select_by]:
                    best, stale = record, 0
                    best_state = trainable_state(model)
                    # Persist the best trainable weights immediately. Long LoRA runs can
                    # then survive a disconnected launcher or monitoring session.
                    torch.save(best_state, run_dir / "best_trainable.pt")
                    save_probs(eval_df, probs, run_dir / "eval_probs.csv")
                else:
                    stale += 1
            history.append(record)
            log.info(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in record.items()}))
            (run_dir / "history.json").write_text(json.dumps(history, indent=1))
            if cfg.patience and stale >= cfg.patience:
                break
        if cfg.patience and stale >= cfg.patience:
            log.info("early stop: no %s gain for %d evals", cfg.select_by, stale)
            break

    if best_state is not None:
        with torch.no_grad():
            params = dict(model.named_parameters())
            for k, v in best_state.items():
                params[k].copy_(v)
    for name in cfg.blind_files:
        path = Path(cfg.data_dir) / name
        if path.exists():
            blind = load_split(path)
            blind_enc, rows = encode(blind, tokenizer, cfg, normalize)
            save_probs(blind, predict(model, blind_enc, pad_id, cfg, dtype)[rows], run_dir / f"{path.stem}_probs.csv")
    if cfg.save_model:
        model.save_pretrained(run_dir / "model")
        tokenizer.save_pretrained(run_dir / "model")
    if best is not None:
        (run_dir / "summary.json").write_text(json.dumps(best, indent=1))
        log.info("done: best epoch %s, %s %.4f -> %s", best["epoch"], cfg.select_by, best[cfg.select_by], run_dir)
    else:
        log.info("done -> %s", run_dir)


if __name__ == "__main__":
    main()
