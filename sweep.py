"""The whole study in priority order. Finished runs are skipped, so it is safe to
submit again. --shard i --shards n lets several GPU jobs split the list."""
import argparse, sys, time, traceback

import torch

import run

DATASETS = ["beauty", "sports", "toys", "videogames"]


def plan(datasets, seeds):
    jobs = []
    for seed in range(seeds):            # one full seed of everything before the next
        for group in (run.CORE, run.DEPTH, run.MASKS, run.COLLISION, run.COLLAPSE):
            jobs += [(d, c, seed, "decoder") for d in datasets for c in group]
        jobs += [(d, c, seed, "encdec") for d in datasets if d != "videogames" for c in run.CORE]
    return jobs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=47.0)
    a = ap.parse_args()
    start, failed = time.time(), []
    mine = plan(a.datasets, a.seeds)[a.shard::a.shards]
    print(len(mine), "runs in this job")
    for n, (d, c, seed, arch) in enumerate(mine):
        left = a.max_hours - (time.time() - start) / 3600
        print(f"=== {n + 1}/{len(mine)} {d} {c} seed{seed} {arch}", flush=True)
        try:
            ok = left > 0.05 and run.main(["--dataset", d, "--condition", c, "--seed", str(seed),
                                           "--arch", arch, "--max-hours", f"{left:.3f}"])
        except Exception:                 # one broken run must not stop the rest
            traceback.print_exc()
            failed.append((d, c, seed, arch))
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            continue
        if not ok:
            sys.exit("Time is up. Submit the same job again to continue.")
    if failed:
        sys.exit(f"FAILED runs: {failed}")
    print("All runs in this job finished.")
