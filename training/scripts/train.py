"""Train the hybrid CTC/attention recognizer on cached data.

Example (from repository root):
    python training/scripts/train.py --run runs/smoke --train mathwriting/train \
        --valid-ids analysis/mathwriting/valid_unseen_ids.txt --d-model 128 --enc-layers 2 \
        --dec-layers 1 --steps 300 --limit-train 5000 --eval-every 100 --eval-limit 300

Track names (`--track`) go into the checkpoint and model card: "nc" when any CC BY-NC-SA
data (MathWriting) is used for training, "open" otherwise (design decision B1).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.data import BatchSet, InkDataset, bucket_batches, iterate, seed_worker  # noqa: E402
from asterink_ml.metrics import score  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402

NC_SOURCES = ("mathwriting", "crohme", "brush", "casia")  # non-commercial licences (CASIA: 2026-11-14)


def evaluate(model, ds, vocab, device, max_batch_points=60000, limit=None):
    model.eval()
    lens = ds.lengths()
    idx = list(range(len(ds)))[:limit] if limit else list(range(len(ds)))
    batches = bucket_batches([lens[i] for i in idx], max_batch_points, False, random.Random(0))
    batches = [[idx[i] for i in b] for b in batches]
    pairs_att, pairs_ctc, preds = [], [], []
    for batch in iterate(ds, batches, vocab.pad):
        att, ctc, _ = model.greedy(batch["x"].to(device), batch["lengths"].to(device),
                                   batch["stroke"].to(device))
        for ref, a, c, sid in zip(batch["labels"], att, ctc, batch["ids"]):
            ha, hc = vocab.decode(a), vocab.decode(c)
            pairs_att.append((ref, ha)); pairs_ctc.append((ref, hc))
            preds.append({"id": sid, "ref": ref, "att": ha, "ctc": hc})
    model.train()
    return score(pairs_att), score(pairs_ctc), preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--train", default="mathwriting/train", help="comma-separated cache splits")
    ap.add_argument("--valid", default="mathwriting/valid")
    ap.add_argument("--valid-ids", default=str(ROOT / "analysis" / "mathwriting" / "valid_unseen_ids.txt"))
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--enc-layers", type=int, default=8)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--batch-points", type=int, default=60000)
    ap.add_argument("--max-points", type=int, default=1024)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-limit", type=int, default=2000)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--overfit", type=int, default=0,
                    help="sanity check: train and evaluate on the same first N train samples, no augmentation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (0: main process)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/last.pt (model, optimizer, step)")
    ap.add_argument("--reverse", action="store_true", help="right-to-left attention decoder (CTC keeps L2R)")
    ap.add_argument("--image-view", action="store_true", help="add the rasterised-ink CNN view to the encoder")
    ap.add_argument("--init", default="", help="warm start: load matching weights from this checkpoint")
    ap.add_argument("--fp32", action="store_true", help="no bf16 autocast (numerical stability, 2026-11-14)")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping threshold")
    ap.add_argument("--skip-spikes", type=float, default=0.0,
                    help="skip batches whose loss exceeds this factor times the running mean (0: off)")
    ap.add_argument("--select", choices=("att", "ctc"), default="att",
                    help="checkpoint choice on the attention or the CTC head (ctc: text, where the attention "
                         "decoder learns repeated training texts by heart, CASIA 2026-11-14)")
    ap.add_argument("--time-dropout", type=float, default=0.0,
                    help="fraction of training inks whose time feature is replaced by a steady writer's")
    ap.add_argument("--snapshots", action="store_true", help="keep a copy of the weights at every eval (averaging)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    run = Path(args.run); run.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cache = Path(args.cache)

    train_splits = [CachedSplit(cache / s) for s in args.train.split(",")]
    valid_split = CachedSplit(cache / args.valid)
    # prefix match: derived caches (casia2, unipen_rt of an nc source, ...) keep the source's licence
    track = "nc" if any(s.split("/")[0].startswith(NC_SOURCES) for s in args.train.split(",")) else "open"

    vocab_path = run / "vocab.json"
    if vocab_path.exists():
        vocab = Vocab.load(vocab_path)
    else:
        vocab = Vocab.from_labels(m["label"] for s in train_splits for m in s.meta)
        vocab.save(vocab_path)

    train_sets = []
    for s in train_splits:
        idx = list(range(len(s)))
        if args.limit_train:
            rng.shuffle(idx); idx = idx[: args.limit_train]
        train_sets.append(InkDataset(s, vocab, idx, args.max_points, augment=not args.no_augment, seed=args.seed,
                                     time_dropout=args.time_dropout))
    keep = set(Path(args.valid_ids).read_text().split()) if args.valid_ids else None
    vidx = [i for i, m in enumerate(valid_split.meta) if keep is None or m["id"] in keep]
    valid = InkDataset(valid_split, vocab, vidx, max_points=4096)
    if args.overfit:
        ov = list(range(args.overfit))
        train_sets = [InkDataset(train_splits[0], vocab, ov, args.max_points, augment=False)]
        valid = InkDataset(train_splits[0], vocab, ov, args.max_points, augment=False)

    cfg = ModelConfig(vocab_size=len(vocab), d_model=args.d_model, enc_layers=args.enc_layers,
                      dec_layers=args.dec_layers, n_heads=args.heads, ctc_weight=args.ctc_weight,
                      pad_id=vocab.pad, bos_id=vocab.bos, eos_id=vocab.eos,
                      reverse=args.reverse, image_view=args.image_view)
    model = InkRecognizer(cfg).to(device)
    if args.init and not (args.resume and (run / "last.pt").exists()):
        init = torch.load(args.init, map_location=device)["model"]
        own = model.state_dict()
        loaded = {k: v for k, v in init.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(loaded, strict=False)
        print({"init": args.init, "loaded": len(loaded), "new": len(own) - len(loaded)}, flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / args.warmup,
        0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    use_amp = device.type == "cuda" and not args.fp32
    meta = {"args": vars(args), "config": cfg.to_dict(), "params": n_params, "track": track,
            "train_size": sum(len(d) for d in train_sets), "valid_size": len(valid)}
    (run / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("params", "track", "train_size", "valid_size")}), flush=True)

    log = open(run / "log.jsonl", "a", encoding="utf-8")
    step, t0, best, epoch = 0, time.time(), float("inf"), 0
    loss_ema, skipped = None, 0
    if args.resume and (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location=device)
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            opt.load_state_dict(state["optimizer"]); sched.load_state_dict(state["scheduler"])
        step, best, epoch = state["step"], state.get("best", best), state.get("epoch", 0)
        rng = random.Random(args.seed + epoch)
        print({"resumed": step, "best": best, "epoch": epoch}, flush=True)
    while step < args.steps:
        epoch += 1
        all_batches = []
        for k, ds in enumerate(train_sets):
            all_batches += [(k, b) for b in bucket_batches(ds.lengths(), args.batch_points, True, rng)]
        rng.shuffle(all_batches)
        loader = torch.utils.data.DataLoader(
            BatchSet(train_sets, all_batches, vocab.pad), batch_size=None, shuffle=False,
            num_workers=args.workers, worker_init_fn=seed_worker if args.workers else None,
            pin_memory=device.type == "cuda", prefetch_factor=4 if args.workers else None,
            persistent_workers=False)
        for batch in loader:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(batch["x"].to(device), batch["lengths"].to(device), batch["stroke"].to(device),
                            batch["targets"].to(device), batch["target_lengths"].to(device))
            opt.zero_grad(set_to_none=True)
            lv = float(out["loss"].item())
            if args.skip_spikes and loss_ema is not None and step > 200 and \
                    (not math.isfinite(lv) or lv > args.skip_spikes * loss_ema):
                skipped += 1  # a batch far above the running loss: skip it rather than let it derail training
                sched.step(); step += 1
                continue
            loss_ema = lv if loss_ema is None else 0.98 * loss_ema + 0.02 * lv
            out["loss"].backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
            opt.step(); sched.step(); step += 1
            if step % 25 == 0:
                rec = {"step": step, "loss": round(out["loss"].item(), 4), "ctc": round(out["ctc"].item(), 4),
                       "skipped": skipped,
                       "att": round(out["att"].item(), 4), "gnorm": round(gnorm, 3), "lr": sched.get_last_lr()[0],
                       "sec": round(time.time() - t0, 1), "epoch": epoch}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                sa, sc, preds = evaluate(model, valid, vocab, device, limit=args.eval_limit)
                rec = {"step": step, "eval": "valid-unseen", "att": sa.as_dict(10), "ctc": sc.as_dict(10)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print({"step": step, "att_cer": rec["att"]["cer"], "att_exprate": rec["att"]["exprate"],
                       "ctc_cer": rec["ctc"]["cer"], "ctc_exprate": rec["ctc"]["exprate"]}, flush=True)
                state = {"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "track": track}
                crit = sa.cer if args.select == "att" else sc.cer
                if crit < best:
                    best = crit; torch.save(state, run / "best.pt")
                    with open(run / "best_preds.jsonl", "w", encoding="utf-8") as fh:
                        for p in preds:
                            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
                # last.pt also carries the optimizer, so a stopped pod can continue (--resume).
                tmp = run / "last.pt.tmp"
                torch.save({**state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                            "best": best, "epoch": epoch}, tmp)
                tmp.replace(run / "last.pt")
                if args.snapshots:
                    (run / "snapshots").mkdir(exist_ok=True)
                    torch.save(state, run / "snapshots" / f"step{step:07d}.pt")
            if step >= args.steps:
                break


if __name__ == "__main__":
    main()
