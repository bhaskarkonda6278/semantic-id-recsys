"""Download and prepare full 5-core datasets. No users or items are sampled away."""
import ast, csv, gzip, json, os, urllib.request
from collections import defaultdict

import numpy as np

SNAP = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"
UCSD = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
DATASETS = {
    "beauty": ("2014", "Beauty"),
    "sports": ("2014", "Sports_and_Outdoors"),
    "toys": ("2014", "Toys_and_Games"),
    "videogames": ("2023", "Video_Games"),
}
TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"


def fetch(url, folder):
    path = os.path.join(folder, url.rsplit("/", 1)[1])
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)      # 2014 metadata is Python-style


def join(parts):
    out = []
    for p in parts:
        if isinstance(p, (list, tuple)):
            out.append(join(p))
        elif p:
            out.append(str(p))
    return " ".join(out)


def load_raw(name, raw):
    year, cat = DATASETS[name]
    events = defaultdict(list)
    if year == "2014":
        for r in records(fetch(f"{SNAP}reviews_{cat}_5.json.gz", raw)):
            events[r["reviewerID"]].append((r["unixReviewTime"], r["asin"]))
        meta, key = fetch(f"{SNAP}meta_{cat}.json.gz", raw), "asin"
        fields = ("title", "brand", "categories", "description")
    else:
        path = fetch(f"{UCSD}benchmark/5core/rating_only/{cat}.csv.gz", raw)
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                events[r["user_id"]].append((int(r["timestamp"]), r["parent_asin"]))
        meta, key = fetch(f"{UCSD}raw/meta_categories/meta_{cat}.jsonl.gz", raw), "parent_asin"
        fields = ("title", "store", "categories", "features", "description")
    ids, seqs = {}, []
    for user in events.values():
        user.sort(key=lambda e: e[0])
        if len(user) >= 5:
            seqs.append([ids.setdefault(item, len(ids)) for _, item in user])
    texts = [""] * len(ids)
    for m in records(meta):
        i = ids.get(m.get(key))
        if i is not None:
            texts[i] = " | ".join(join([m.get(k)])[:400] for k in fields)
    missing = sum(not t for t in texts)
    print(f"{name}: {len(seqs)} users, {len(ids)} items, {missing} items without text")
    return seqs, texts


def download(name, folder="data"):
    """Only fetches files (light enough for a login node)."""
    year, cat = DATASETS[name]
    raw = os.path.join(folder, "raw")
    os.makedirs(raw, exist_ok=True)
    if year == "2014":
        urls = [f"{SNAP}reviews_{cat}_5.json.gz", f"{SNAP}meta_{cat}.json.gz"]
    else:
        urls = [f"{UCSD}benchmark/5core/rating_only/{cat}.csv.gz",
                f"{UCSD}raw/meta_categories/meta_{cat}.jsonl.gz"]
    for url in urls:
        fetch(url, raw)
    from huggingface_hub import snapshot_download
    snapshot_download(TEXT_MODEL, ignore_patterns=["onnx/*", "openvino/*", "*.ot", "*.h5", "pytorch_model.bin"])


def prepare(name, folder="data"):
    """Text embeddings (uses the GPU if present). Saves one file per dataset."""
    if os.path.exists(os.path.join(folder, name + ".npz")):
        return
    raw = os.path.join(folder, "raw")
    os.makedirs(raw, exist_ok=True)
    seqs, texts = load_raw(name, raw)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(TEXT_MODEL).encode(
        texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    save(os.path.join(folder, name + ".npz"), seqs, emb)


def save(path, seqs, emb):
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, items=np.concatenate(seqs), lengths=[len(s) for s in seqs],
             emb=np.asarray(emb, dtype="float32"))
    os.replace(tmp, path)


def load(path):
    z = np.load(path)
    seqs = np.split(z["items"], np.cumsum(z["lengths"])[:-1])
    return [s.tolist() for s in seqs], z["emb"]


def demo(n_items=300, n_users=600, seed=0):
    """Synthetic data with real structure, for testing the code only."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 10, n_items)
    emb = rng.normal(size=(10, 32))[group] + 0.3 * rng.normal(size=(n_items, 32))
    seqs = []
    for _ in range(n_users):
        pool = np.flatnonzero(group == rng.integers(0, 10))
        seqs.append([int(x) for x in rng.choice(pool, rng.integers(5, 12))])
    return seqs, emb.astype("float32")
