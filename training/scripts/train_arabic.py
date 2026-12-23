"""Train and evaluate the Arabic line recognizer (nc reference; see asterink_ml/arabic.py).

Usage (on the pod):
    python training/scripts/train_arabic.py --cache data/cache/arabic --run runs/opt/arabic --epochs 60
Model selection on okhatt_dev + khatt_val; the test sets (okhatt_test, KITAB-Bench OnlineKhatt and
KHATT, 200 lines each) are only decoded once, with the best checkpoint, at the end. Metrics: CER
and WER over the whole set (as KITAB-Bench's torchmetrics call), after the KITAB normalisation,
and strict (only our own cleaning); split by whether the line text occurs in training.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.arabic import HEIGHT, LineRecognizer, ctc_greedy, kitab_normalize, visual_order  # noqa: E402

TRAIN = ("khatt_train", "okhatt_train")
DEV = ("okhatt_dev", "khatt_val")
TEST = ("okhatt_test", "kitab_onlinekhatt", "kitab_khatt")
RTL = True  # --script latin: no mirroring, no visual reordering, no KITAB normalisation (RIMES)


def norm(t: str) -> str:
    return kitab_normalize(t) if RTL else t


def target_order(t: str) -> str:
    return visual_order(t) if RTL else t


def load(cache: Path, name: str):
    z = np.load(cache / f"{name}.npz")
    meta = json.loads((cache / f"{name}.meta.json").read_text(encoding="utf-8"))
    imgs, off = z["imgs"], z["offsets"]
    return [(imgs[:, off[i]:off[i + 1]], m) for i, m in enumerate(meta)]


def edits(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def rates(pairs) -> dict:
    ce = cn = we = wn = exact = 0
    for ref, hyp in pairs:
        ce += edits(ref, hyp); cn += len(ref)
        rw, hw = ref.split(), hyp.split()
        we += edits(rw, hw); wn += len(rw)
        exact += ref == hyp
    return {"n": len(pairs), "cer": round(ce / max(cn, 1), 4), "wer": round(we / max(wn, 1), 4),
            "line_acc": round(exact / max(len(pairs), 1), 4)}


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape
    im = Image.fromarray(img)
    sx = rng.uniform(0.75, 1.25)
    sy = rng.uniform(0.75, 1.0)
    nw, nh = max(8, int(w * sx)), max(16, int(h * sy))
    im = im.resize((nw, nh), Image.BILINEAR)
    shear = rng.uniform(-0.3, 0.3)
    extra = int(abs(shear) * nh)
    im = im.transform((nw + extra, nh), Image.AFFINE, (1, shear, -extra if shear > 0 else 0, 0, 1, 0),
                      Image.BILINEAR)
    canvas = Image.new("L", (im.width, HEIGHT))
    canvas.paste(im, (0, rng.randint(0, HEIGHT - nh)))
    a = np.asarray(canvas)
    r = rng.random()
    if r < 0.3:  # thicker pen
        a = np.maximum.reduce([a, np.roll(a, 1, 0), np.roll(a, 1, 1), np.roll(a, -1, 1)])
    elif r < 0.4:  # thinner pen
        a = np.minimum(a, np.roll(a, 1, 1))
    return a


class Batches(torch.utils.data.Dataset):
    def __init__(self, data, stoi, batches, aug, seed=0):
        self.data, self.stoi, self.batches, self.aug, self.seed = data, stoi, batches, aug, seed

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, k):
        rng = random.Random(self.seed * 1000003 + k)
        imgs, tgts, texts = [], [], []
        for i in self.batches[k]:
            img, m = self.data[i]
            imgs.append(augment(img, rng) if self.aug else img)
            tgts.append([self.stoi[c] for c in target_order(m["text"]) if c in self.stoi])
            texts.append(m["text"])
        W = max(x.shape[1] for x in imgs)
        W = (W + 3) // 4 * 4
        x = np.zeros((len(imgs), 1, HEIGHT, W), np.float32)
        for b, im in enumerate(imgs):
            x[b, 0, :, :im.shape[1]] = im / 255.0
        lens = [(im.shape[1]) // 4 for im in imgs]
        return (torch.from_numpy(x), torch.tensor(lens), torch.tensor([t for tt in tgts for t in tt]),
                torch.tensor([len(t) for t in tgts]), texts, list(self.batches[k]))


def make_batches(data, max_width_sum, shuffle, rng):
    order = sorted(range(len(data)), key=lambda i: data[i][0].shape[1])
    out, cur, cur_w = [], [], 0
    for i in order:
        w = data[i][0].shape[1] * 1.25
        if cur and (cur_w + w > max_width_sum or len(cur) >= 160):
            out.append(cur); cur, cur_w = [], 0
        cur.append(i); cur_w += w
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


@torch.no_grad()
def decode(model, data, itos, device, max_width_sum):
    model.eval()
    batches = make_batches(data, max_width_sum, False, None)
    ds = Batches(data, {c: i for i, c in enumerate(itos)}, batches, False)
    hyps = {}
    for x, lens, _, _, _, idx in torch.utils.data.DataLoader(ds, batch_size=None, num_workers=4):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logp = model(x.to(device)).float()
        for i, h in zip(idx, ctc_greedy(logp, lens, itos, RTL)):
            hyps[i] = h
    model.train()
    return [hyps[i] for i in range(len(data))]


def report(data, hyps) -> dict:
    out = {"kitab": rates([(norm(m["text"]), norm(h)) for (_, m), h in zip(data, hyps)]),
           "strict": rates([(m["text"], h) for (_, m), h in zip(data, hyps)])}
    for lab, keep in (("seen_text", True), ("unseen_text", False)):
        sub = [(norm(m["text"]), norm(h)) for (_, m), h in zip(data, hyps) if m["seen_text"] == keep]
        if sub:
            out[lab] = rates(sub)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache/arabic")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--width-sum", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default="", help="decode dev+test with RUN/best.pt into RUN/<this>.json")
    ap.add_argument("--script", choices=("arabic", "latin"), default="arabic")
    ap.add_argument("--sets", default="", help="train;dev;test cache names, comma-separated (default: Arabic)")
    a = ap.parse_args()
    global RTL, TRAIN, DEV, TEST
    RTL = a.script == "arabic"
    if a.sets:
        TRAIN, DEV, TEST = (tuple(x for x in part.split(",") if x) for part in a.sets.split(";"))
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    cache, run = Path(a.cache), Path(a.run); run.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = [x for s in TRAIN for x in load(cache, s)]
    dev = {s: load(cache, s) for s in DEV}
    itos = ["<blank>"] + sorted({c for _, m in train for c in m["text"]})
    if a.eval_only:  # decode with the checkpoint's own alphabet (the cache may hold other sets)
        itos = torch.load(run / "best.pt", map_location="cpu")["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    if not a.eval_only:
        (run / "vocab.json").write_text(json.dumps(itos, ensure_ascii=False), encoding="utf-8")
    model = LineRecognizer(len(itos), hidden=a.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = len(make_batches(train, a.width_sum, False, None))
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.08)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    print(json.dumps({"params": n_params, "train": len(train), "vocab": len(itos), "steps": total,
                      "track": "nc"}), flush=True)
    best, step, t0 = math.inf, 0, time.time()
    for epoch in range(1, 0 if a.eval_only else a.epochs + 1):
        batches = make_batches(train, a.width_sum, True, rng)
        loader = torch.utils.data.DataLoader(Batches(train, stoi, batches, True, seed=epoch), batch_size=None,
                                             shuffle=False, num_workers=a.workers, persistent_workers=False)
        tot = 0.0
        for x, lens, tg, tl, _, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logp = model(x.to(device, non_blocking=True))
            loss = ctc(logp.float().transpose(0, 1), tg.to(device), lens.to(device), tl.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            tot += loss.item()
        print({"epoch": epoch, "step": step, "loss": round(tot / len(batches), 4),
               "lr": round(sched.get_last_lr()[0], 6), "sec": round(time.time() - t0)}, flush=True)
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            res = {s: report(d, decode(model, d, itos, device, a.width_sum))["kitab"] for s, d in dev.items()}
            score = float(np.mean([r["cer"] for r in res.values()]))
            print({"epoch": epoch, "dev": res, "score": round(score, 4)}, flush=True)
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "itos": itos, "hidden": a.hidden, "epoch": epoch,
                            "track": "nc"}, run / "best.pt")
    st = torch.load(run / "best.pt", map_location=device)
    model.load_state_dict(st["model"])
    final = {"best_epoch": st["epoch"], "dev_score": round(best, 4), "cache": str(cache)}
    for s in DEV + TEST:
        d = dev[s] if s in dev else load(cache, s)
        hyps = decode(model, d, itos, device, a.width_sum)
        final[s] = report(d, hyps)
        with open(run / f"{a.eval_only or ''}{s}.preds.jsonl", "w", encoding="utf-8") as fh:
            for (_, m), h in zip(d, hyps):
                fh.write(json.dumps({"id": m["id"], "ref": m["text"], "hyp": h}, ensure_ascii=False) + "\n")
    (run / f"{a.eval_only or 'results'}.json").write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
