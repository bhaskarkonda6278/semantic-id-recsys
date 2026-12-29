"""Rerun ALL encoder-decoder runs with a gentler optimiser (some shuffled-code runs diverged).
Writes to results_encdec_lr/ only, and uses the same semantic IDs as the main results."""
import argparse, os, shutil, sys, time, traceback

import run
from semid import data

OUT = "results_encdec_lr"
PLAN = [(d, c, s) for s in range(3) for d in ("beauty", "sports", "toys") for c in run.CORE]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=47.0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    start, failed = time.time(), []
    for d, c, seed in PLAN[a.shard::a.shards]:
        left = a.max_hours - (time.time() - start) / 3600
        print(f"=== {d} {c} seed{seed} encdec (lr 3e-4)", flush=True)
        try:
            base = c.partition("-")[0]
            name = f"{d}_{base}_seed{seed}_k256.npy"
            run.cached_codes(f"results/{name}", data.load(f"data/{d}.npz")[1], base, 256, seed)
            shutil.copy(f"results/{name}", f"{OUT}/{name}")
            ok = left > 0.05 and run.main(["--dataset", d, "--condition", c, "--seed", str(seed),
                                           "--arch", "encdec", "--out", OUT, "--lr", "3e-4",
                                           "--warmup", "1000", "--max-hours", f"{left:.3f}"])
        except Exception:
            traceback.print_exc()
            failed.append((d, c, seed))
            continue
        if not ok:
            sys.exit("Time is up. Submit again to continue.")
    if failed:
        sys.exit(f"FAILED runs: {failed}")
    print("All runs in this job finished.")
