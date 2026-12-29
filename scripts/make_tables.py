"""Write the paper's LaTeX tables from results/runs/. Usage: python scripts/make_tables.py"""
import re, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analyze import MASKS, Results  # noqa: E402

R = Results(str(ROOT / "results" / "runs"))
OUT = ROOT / "paper"
D = ["beauty", "sports", "toys", "videogames"]
HEAD = ["Beauty", "Sports", "Toys", "Video Games"]


def num(x):
    return f"{x:.4f}".lstrip("0") if x else ".0000"


def results_table():
    rows = []
    groups = [("Decoder-only", "decoder", [("kmeans", "residual k-means"), ("balanced", "balanced k-means"),
               ("rqvae", "RQ-VAE"), ("kmeans-shuffled", "k-means, shuffled"), ("balanced-shuffled", "balanced, shuffled")]),
              ("Encoder-decoder", "encdec", [("kmeans", "residual k-means"), ("balanced", "balanced k-means"),
               ("kmeans-shuffled", "k-means, shuffled"), ("balanced-shuffled", "balanced, shuffled")])]
    for title, arch, conds in groups:
        rows.append(r"\multicolumn{9}{l}{\emph{%s}}\\" % title)
        for c, name in conds:
            cells = []
            for d in D:
                if (d, arch, c) not in R.runs:
                    cells += ["--", "--"]
                    continue
                for g in ("all", "rare"):
                    cells.append(num(R.mean(d, arch, c, lambda r: r["test"][g]["ndcg@10"])))
            rows.append(name + " & " + " & ".join(cells) + r"\\")
    rows.append(r"\multicolumn{9}{l}{\emph{Baselines without a model}}\\")
    for b, name in (("popularity", "popularity"), ("last-item co-occurrence", "last-item co-occurrence")):
        cells = []
        for d in D:
            r = next(iter(R.runs[(d, "decoder", "kmeans")].values()))
            cells += [num(r["baselines"][b][g]["ndcg@10"]) for g in ("all", "rare")]
        rows.append(name + " & " + " & ".join(cells) + r"\\")
    head = " & ".join(r"\multicolumn{2}{c}{%s}" % h for h in HEAD)
    return "\n".join([r"\begin{tabular}{l*{8}{r}}", r"\toprule", " & " + head + r"\\",
                      "Codes" + " & all & rare" * 4 + r"\\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def cell(d, arch, terms):
    """Difference in NDCG@10 x 1000 with its 95% paired bootstrap interval; * if the interval excludes 0."""
    if any((d, arch, c) not in R.runs for _, c, _ in terms):
        return "--"
    row = R.compare(d, arch, terms, "x")[0]
    mean, lo, hi = [float(v) for v in re.findall(r"[+-]\d+\.\d+", row.split("|")[3])]
    star = "*" if lo > 0 or hi < 0 else ""
    return f"${1000 * mean:+.1f}${star} {{\\scriptsize$[{1000 * lo:+.1f}, {1000 * hi:+.1f}]$}}"


def pair(a, b):
    return [(1, a, "ndcg"), (-1, b, "ndcg")]


def diff_table(blocks):
    rows = [r"\begin{tabular}{lcccc}", r"\toprule", "Difference & " + " & ".join(HEAD) + r"\\", r"\midrule"]
    for title, arch, items in blocks:
        rows.append(r"\multicolumn{5}{l}{\emph{%s}}\\" % title)
        for name, terms in items:
            rows.append(name + " & " + " & ".join(cell(d, arch, terms) for d in D) + r"\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}"])


core = [("similarity (k-means)", pair("kmeans", "kmeans-shuffled")),
        ("similarity (balanced)", pair("balanced", "balanced-shuffled")),
        ("balance (similar codes)", pair("balanced", "kmeans")),
        ("balance (random codes)", pair("balanced-shuffled", "kmeans-shuffled"))]
rq1 = diff_table([("Decoder-only", "decoder", core), ("Encoder-decoder", "encdec", core)])
levels = [(f"balance level {i + 1}", [(0.25 if m[i] == "1" else -0.25, c, "ndcg") for m, c in MASKS.items()])
          for i in range(3)]
other = [("RQ-VAE: similarity", pair("rqvae", "rqvae-shuffled")),
         ("k-means minus RQ-VAE", pair("kmeans", "rqvae"))]
rq2 = diff_table([("Main effect of balancing one level ($2^3$ factorial)", "decoder", levels),
                  ("RQ-VAE check", "decoder", other)])
rq3 = diff_table([("Relocation minus extra index code", "decoder",
                   [("unbalanced", pair("kmeansR", "kmeans")), ("balanced", pair("balancedR", "balanced"))])])
OUT.mkdir(parents=True, exist_ok=True)
for name, text in (("results", results_table()), ("rq1", rq1), ("rq2", rq2), ("rq3", rq3)):
    (OUT / f"{name}.tex").write_text(text + "\n")
    print("wrote", name)
