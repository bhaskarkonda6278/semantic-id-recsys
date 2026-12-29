"""results/*.json -> REPORT.md: one section per research question, with paired
bootstrap intervals. Works on partial results."""
import glob, json, sys
from collections import defaultdict

import numpy as np

GROUPS = ("all", "popular", "rare")
MASKS = {"000": "kmeans", "111": "balanced", **{m: f"mask{m}" for m in ("100", "010", "001", "110", "101", "011")}}


def bootstrap(diff, n=2000, seed=0):
    """95% interval for the mean per-user difference (users resampled with replacement)."""
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return diff.mean(), *np.percentile(means, [2.5, 97.5])


class Results:
    def __init__(self, folder):
        self.folder, self.runs = folder, defaultdict(dict)
        for f in sorted(glob.glob(f"{folder}/*.json")):
            r = json.load(open(f))
            a = r["args"]
            self.runs[(a["dataset"], a["arch"], a["condition"])][a["seed"]] = r

    def users(self, d, arch, c, seed, key):
        tag = f"{d}_{c}_seed{seed}" + ("_encdec" if arch == "encdec" else "")
        return np.load(f"{self.folder}/{tag}_peruser.npz")[key]

    def mean(self, d, arch, c, get):
        return float(np.mean([get(r) for r in self.runs[(d, arch, c)].values()]))

    def compare(self, d, arch, terms, label, key="ndcg"):
        """terms: list of (weight, condition, per-user key). Seeds must be shared by all."""
        have = [set(self.runs.get((d, arch, c), {})) for _, c, _ in terms]
        seeds = sorted(set.intersection(*have))
        if not seeds:
            return []
        diff = np.mean([sum(w * self.users(d, arch, c, s, k) for w, c, k in terms) for s in seeds], axis=0)
        pop = self.users(d, arch, terms[0][1], seeds[0], "popular")
        cells = []
        for g, m in (("all", slice(None)), ("popular", pop), ("rare", ~pop)):
            mean, lo, hi = bootstrap(diff[m])
            cells.append(f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        return [f"| {label} | {len(seeds)} | " + " | ".join(cells) + " |"]

    def pair(self, d, arch, a, b, label):
        return self.compare(d, arch, [(1, a, "ndcg"), (-1, b, "ndcg")], label)


HEAD = ["| difference in NDCG@10 (95% interval) | seeds | all | popular | rare |", "|---|---|---|---|---|"]


def overview(R, d, arch):
    cs = sorted(c for dd, aa, c in R.runs if (dd, aa) == (d, arch))
    out = ["| condition | seeds | R@10 | NDCG@10 | popular NDCG@10 | rare NDCG@10 | items moved | entropy | co-bought lift |",
           "|---|---|---|---|---|---|---|---|---|"]
    for c in cs:
        t = lambda g, m: R.mean(d, arch, c, lambda r: r["test"][g][m])
        out.append(f"| {c} | {len(R.runs[(d, arch, c)])} | {t('all', 'recall@10'):.4f} | {t('all', 'ndcg@10'):.4f} | "
                   f"{t('popular', 'ndcg@10'):.4f} | {t('rare', 'ndcg@10'):.4f} | "
                   f"{R.mean(d, arch, c, lambda r: r['items_moved_by_shuffle']):.2f} | "
                   f"{R.mean(d, arch, c, lambda r: r['code_quality']['usage_entropy']):.3f} | "
                   f"{R.mean(d, arch, c, lambda r: r['code_quality']['co_bought_lift_over_chance']):.1f} |")
    any_run = next(iter(R.runs[(d, arch, cs[0])].values()))
    for name, b in any_run["baselines"].items():
        out.append(f"| baseline: {name} | - | {b['all']['recall@10']:.4f} | {b['all']['ndcg@10']:.4f} | "
                   f"{b['popular']['ndcg@10']:.4f} | {b['rare']['ndcg@10']:.4f} | - | - | - |")
    return out


def rq1(R, d, arch):
    return ["### RQ1: balance or similarity?"] + HEAD + (
        R.pair(d, arch, "kmeans", "kmeans-shuffled", "similarity, unbalanced codes")
        + R.pair(d, arch, "balanced", "balanced-shuffled", "similarity, balanced codes")
        + R.pair(d, arch, "balanced", "kmeans", "balance, similar codes")
        + R.pair(d, arch, "balanced-shuffled", "kmeans-shuffled", "balance, random codes"))


def rq2(R, d, arch):
    out = ["### RQ2: at which levels do similarity and balance matter?"] + HEAD
    for base in ("kmeans", "balanced"):
        for level in (2, 3):
            out += R.pair(d, arch, base, f"{base}-shuf{level}", f"similarity from level {level} down ({base})")
    for i in range(3):               # effect of balancing level i+1, averaged over the other two levels
        terms = [(0.25 if m[i] == "1" else -0.25, c, "ndcg") for m, c in MASKS.items()]
        out += R.compare(d, arch, terms, f"balancing level {i + 1} (factorial main effect)")
    out += R.pair(d, arch, "rqvae", "rqvae-shuffled", "similarity, RQ-VAE codes")
    out += R.pair(d, arch, "kmeans", "rqvae", "residual k-means minus RQ-VAE")

    ready = {m: c for m, c in MASKS.items() if (d, arch, c) in R.runs}
    if len(ready) == 8:
        v = lambda c, g: R.mean(d, arch, c, lambda r: r["val"][g]["ndcg@10"])
        floor = 0.99 * v("kmeans", "all")
        ok = [c for c in ready.values() if v(c, "all") >= floor]
        best = max(ok, key=lambda c: v(c, "rare"))
        out += ["", f"**Level-selective balancing.** Chosen on validation only (best rare NDCG@10 while overall "
                f"stays within 1% of plain k-means): `{best}`. Test results:", ""] + HEAD
        for other in ("kmeans", "balanced"):
            if other != best:
                out += R.pair(d, arch, best, other, f"{best} minus {other}")
    return out


def rq3(R, d, arch):
    out = ["### RQ3: collisions and search"] + HEAD
    for base in ("kmeans", "balanced"):
        out += R.pair(d, arch, f"{base}R", base, f"relocate instead of extra code ({base})")
    for c in sorted(c for dd, aa, c in R.runs if (dd, aa) == (d, arch)):
        chosen = [r["rescoring"]["chosen"] for r in R.runs[(d, arch, c)].values()]
        out += R.compare(d, arch, [(1, c, "rescored_ndcg"), (-1, c, "ndcg")],
                         f"branch-size rescoring, {c} (alpha {chosen})")
    out += ["", "Share of correct items still in the beam after each code level:", "",
            "| condition | popular | rare |", "|---|---|---|"]
    for c in sorted(c for dd, aa, c in R.runs if (dd, aa) == (d, arch)):
        cell = lambda g: " / ".join(f"{x:.3f}" for x in np.mean(
            [r["survival"][g] for r in R.runs[(d, arch, c)].values()], axis=0))
        out.append(f"| {c} | {cell('popular')} | {cell('rare')} |")
    return out


def main(folder="results"):
    R = Results(folder)
    out = ["# Results", "",
           "Intervals: paired bootstrap over users on seed-averaged scores. Many comparisons are made and "
           "no correction is applied, so treat a single interval that only just excludes zero with caution.", ""]
    for d, arch in sorted({(d, a) for d, a, _ in R.runs}):
        out += [f"## {d}, {arch}", ""] + overview(R, d, arch) + [""]
        for section in (rq1, rq2, rq3):
            out += section(R, d, arch) + [""]
    text = "\n".join(out)
    open(f"{folder}/REPORT.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
