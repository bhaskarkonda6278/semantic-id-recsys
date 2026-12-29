"""Train and test ONE condition on ONE dataset with ONE seed. Safe to re-run:
finished runs are skipped and interrupted runs continue from the last checkpoint."""
import argparse, json, os, random, time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from semid import codes, data, metrics, rqvae
from semid.model import (MAX_ITEMS, EncoderDecoder, Model, Trie, Vocab,
                         beam_search, pad)

CORE = ("kmeans", "kmeans-shuffled", "balanced", "balanced-shuffled")
MASKS = tuple(f"mask{m}" for m in ("100", "010", "001", "110", "101", "011"))    # RQ2
DEPTH = ("kmeans-shuf2", "kmeans-shuf3", "balanced-shuf2", "balanced-shuf3")     # RQ2
COLLISION = ("kmeansR", "balancedR")                                             # RQ3
COLLAPSE = ("rqvae", "rqvae-shuffled")                                           # RQ2
CONDITIONS = CORE + MASKS + DEPTH + COLLISION + COLLAPSE
ALPHAS = (-0.4, -0.2, 0.0, 0.2, 0.4)                                             # RQ3


def make_codes(emb, base, k, seed):
    if base == "rqvae":
        return rqvae.build(emb, k, seed=seed)
    if base.startswith("mask"):
        return codes.build(emb, k, balanced=tuple(c == "1" for c in base[4:]), seed=seed)
    return codes.build(emb, k, balanced=base.startswith("balanced"), seed=seed,
                       collision="reloc" if base.endswith("R") else "index")


def cached_codes(path, emb, base, k, seed):
    """First writer wins, so jobs running side by side use identical codes."""
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.{time.time_ns()}.npy"
        np.save(tmp, make_codes(emb, base, k, seed))
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        os.remove(tmp)
    return np.load(path)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(data.DATASETS) + ["demo"])
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="decoder", choices=("decoder", "encdec"))
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=6, help="evaluations without improvement")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--beams", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=100.0, help="stop cleanly before this")
    ap.add_argument("--out", default="results")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=0, help="optimiser steps of linear warmup")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    started = time.time()
    os.makedirs(a.out, exist_ok=True)
    encdec = a.arch == "encdec"
    tag = f"{a.dataset}_{a.condition}_seed{a.seed}" + ("_encdec" if encdec else "")
    done, ckpt = f"{a.out}/{tag}.json", f"{a.out}/{tag}.ckpt"
    if os.path.exists(done):
        print("already finished:", done)
        return True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(tag, "on", device, flush=True)

    seqs, emb = data.demo() if a.dataset == "demo" else data.load(f"data/{a.dataset}.npz")
    train = [s[:-2] for s in seqs]          # leave-one-out: last = test, previous = validation

    base, _, variant = a.condition.partition("-")
    ids = cached_codes(f"{a.out}/{a.dataset}_{base}_seed{a.seed}_k{a.k}.npy", emb, base, a.k, a.seed)
    intact = ids
    if variant == "shuffled":
        ids = codes.shuffle(ids, a.seed + 1)
    elif variant.startswith("shuf"):
        ids = codes.shuffle_from(ids, int(variant[4:]), a.seed + 1)
    assert len({tuple(r) for r in ids}) == len(ids), "codes are not unique"
    moved = float((ids != intact).any(1).mean())
    popular, ordered = metrics.popular_items(train, len(emb))
    vocab, trie = Vocab(ids), Trie(ids)
    model = (EncoderDecoder if encdec else Model)(vocab.size, ids.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    state = {"epoch": 0, "best": -1.0, "bad": 0, "best_model": None, "log": []}
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state.pop("model")); opt.load_state_dict(state.pop("opt"))
        print("resuming after epoch", state["epoch"])

    def rank(cut, beams, alpha=0.0):
        model.eval()
        ranked, kept = [], None
        for i in range(0, len(seqs), a.eval_batch):
            hist = [vocab.encode(s[:cut]) for s in seqs[i:i + a.eval_batch]]
            top, levels = beam_search(model, hist, trie, vocab, beams, device, alpha)
            ranked += top.tolist()
            kept = [[l] for l in levels] if kept is None else kept
            if i:
                for store, l in zip(kept, levels):
                    store.append(l)
        return ranked, [torch.cat(l) for l in kept]

    order = [u for u, s in enumerate(train) if len(s) >= 2]
    # encoder-decoder: every position of every training history is a target
    samples = [(u, t) for u, s in enumerate(train) for t in range(1, len(s))] if encdec else []
    while state["epoch"] < a.epochs and state["bad"] < a.patience:
        if (time.time() - started) / 3600 > a.max_hours:
            print("time budget reached; run again to continue")
            return False
        epoch = state["epoch"] + 1
        model.train()
        rng = random.Random(a.seed * 100000 + epoch)
        losses = []
        if encdec:
            rng.shuffle(samples)
        else:
            rng.shuffle(order)
        for i in range(0, len(samples if encdec else order), a.batch):
            if encdec:
                part = samples[i:i + a.batch]
                x = pad([vocab.encode(train[u][max(0, t - MAX_ITEMS):t]) for u, t in part], device)
                y = torch.tensor([[1] + vocab.tokens[train[u][t]] for u, t in part], device=device)
            else:
                batch = [vocab.encode(train[u][:rng.randint(2, len(train[u]))])
                         for u in order[i:i + a.batch]]
                x = pad(batch, device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                if encdec:
                    out = model.decode(y[:, :-1], model.encode(x), x == 0) @ model.tok.weight.T
                    loss = F.cross_entropy(out.flatten(0, 1), y[:, 1:].flatten())
                else:
                    out = model(x[:, :-1])
                    loss = F.cross_entropy(out.flatten(0, 1), x[:, 1:].flatten(), ignore_index=0)
            if a.warmup:
                step = (epoch - 1) * -(-len(samples if encdec else order) // a.batch) + i // a.batch + 1
                for group in opt.param_groups:
                    group["lr"] = a.lr * min(1.0, step / a.warmup)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        state["epoch"] = epoch
        line = {"epoch": epoch, "loss": float(np.mean(losses))}
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            ranked, _ = rank(-2, 20)
            score = metrics.summarise(ranked, [s[-2] for s in seqs], popular)["all"]["ndcg@10"]
            line["val_ndcg@10"] = score
            if score > state["best"]:
                state["best"], state["bad"] = score, 0
                state["best_model"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                state["bad"] += 1
        state["log"].append(line)
        print(line, f"{(time.time() - started) / 60:.1f} min", flush=True)
        if "val_ndcg@10" in line:
            torch.save({**state, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)

    model.load_state_dict(state["best_model"])
    targets = [s[-1] for s in seqs]
    result = {"tag": tag, "args": vars(a), "best_val_ndcg@10": state["best"],
              "epochs": state["epoch"], "items": len(emb), "users": len(seqs),
              "code_quality": codes.quality(ids, train, emb, a.k), "items_moved_by_shuffle": moved,
              "beam_width": {},
              "log": state["log"]}

    for beams in sorted({10, 20, a.beams}):          # does a wider search rescue more targets?
        ranked, kept = rank(-1, beams)
        result["beam_width"][beams] = metrics.summarise(ranked, targets, popular)
    result["test"] = result["beam_width"][a.beams]

    # RQ3: correct the pruning score for branch size. alpha is chosen on VALIDATION only.
    val, val_groups = {}, {}
    for alpha in ALPHAS:
        found, _ = rank(-2, a.beams, alpha)
        val_groups[alpha] = metrics.summarise(found, [s[-2] for s in seqs], popular)
        val[alpha] = val_groups[alpha]["all"]["ndcg@10"]
    chosen = max(val, key=val.get)
    result["val"] = val_groups[0.0]        # used to choose which levels to balance
    found = rank(-1, a.beams, chosen)[0] if chosen else ranked
    result["rescoring"] = {"val_ndcg@10": val, "chosen": chosen,
                           "test": metrics.summarise(found, targets, popular)}
    torch.save(state["best_model"], f"{a.out}/{tag}_model.pt")
    rescored_hit, rescored_ndcg = metrics.hit_ndcg(found, targets, 10)

    # at which code level does the right item drop out of the search?
    is_pop = np.array([t in popular for t in targets])
    path = trie.path[torch.tensor(targets)]
    alive = [(kept[l] == path[:, l:l + 1]).any(1).numpy() for l in range(len(kept))]
    result["survival"] = {g: [float(x[m].mean()) for x in alive]
                          for g, m in (("popular", is_pop), ("rare", ~is_pop))}

    # two simple baselines that any model should beat
    follows = defaultdict(Counter)
    for s in train:
        for x, y in zip(s, s[1:]):
            follows[x][y] += 1
    top_pop = ordered[:10]
    co = [([i for i, _ in follows[s[-2]].most_common(10)] + top_pop)[:10] for s in seqs]
    result["baselines"] = {"popularity": metrics.summarise([top_pop] * len(seqs), targets, popular),
                           "last-item co-occurrence": metrics.summarise(co, targets, popular)}

    hit, ndcg = metrics.hit_ndcg(ranked if a.beams >= 20 else rank(-1, a.beams)[0], targets, 10)
    np.savez_compressed(f"{a.out}/{tag}_peruser.npz", hit=hit, ndcg=ndcg, popular=is_pop,
                        rescored_hit=rescored_hit, rescored_ndcg=rescored_ndcg)
    with open(done, "w") as f:
        json.dump(result, f, indent=1)
    os.remove(ckpt) if os.path.exists(ckpt) else None
    print("test:", json.dumps(result["test"]["all"]))
    return True


if __name__ == "__main__":
    main()
