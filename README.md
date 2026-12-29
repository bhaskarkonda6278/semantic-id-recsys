# What matters in a semantic ID? Similarity, balance and collisions in generative recommendation

**Konda Sri Bala Bhaskar**, MSc Artificial Intelligence, University of Edinburgh

📄 **Paper:** [paper/paper.pdf](paper/paper.pdf) · **Full result tables:** [results/REPORT.md](results/REPORT.md) · **One row per run:** [results/runs.csv](results/runs.csv)

A generative recommender gives every item a short sequence of codes (a *semantic ID*) and predicts
the next item one code at a time, as in [TIGER](https://arxiv.org/abs/2305.05065). This project asks
which properties of those codes actually make recommendations work.

## What was done

| | |
|---|---|
| Datasets | Full 5-core Amazon Beauty, Sports, Toys (2014) and Video Games (2023). Nothing sampled away |
| Training runs | 252, each with its own saved record: 216 decoder-only and 36 encoder-decoder |
| Seeds | 3 per condition |
| Hardware | RTX 2080 Ti and H200 GPUs on a Slurm cluster |
| Metrics | Recall and NDCG at 5 and 10, for all, popular and rare target items |
| Statistics | Paired bootstrap over users on seed-averaged scores, 95% intervals |

### Experiments

| Experiment | Conditions | Question |
|---|---|---|
| Similarity x balance (2x2) | `kmeans`, `balanced`, `kmeans-shuffled`, `balanced-shuffled` | RQ1 |
| Depth-controlled shuffle | `*-shuf2`, `*-shuf3` | RQ2 |
| Per-level balancing (2^3 factorial) | `mask100` … `mask011`, plus `kmeans`, `balanced` | RQ2 |
| Tokenizer check | `rqvae`, `rqvae-shuffled` | RQ2 |
| Collision handling | `kmeansR`, `balancedR` (relocate instead of adding a code) | RQ3 |
| Branch-size rescoring, beam widths 10/20/50, per-level beam survival | every run | RQ3 |
| Baselines | popularity, last-item co-occurrence | all |

**Shuffling** permutes whole IDs between items. The code tree and its usage statistics stay exactly
the same; only the link between codes and item content is destroyed.

## Questions and conclusions

### RQ1. Is it similarity or balance?
**Similarity.** Shuffling lowers NDCG@10 by 0.009 to 0.019 on every dataset, in both architectures.
Balancing changes it by at most 0.002 for similar codes and never improves it: it hurts on Toys and
Video Games and is within noise on Beauty and Sports.

![Similarity versus balance](paper/figures/fig1_similarity_vs_balance.png)

*Possible reasons:* shared prefixes let the model pool evidence across similar items; k-means already
uses codes fairly evenly, and a capacity limit pushes some items away from their nearest code.

### RQ2. At which level does it matter?
**Mostly the first.** Shuffling only level 3 keeps 98–104% of NDCG@10, levels 2–3 keeps 86–95%, and
all levels keeps 34–66%. Balancing level 1 had a negative effect on all four datasets (only just on Beauty).

![Depth of meaning](paper/figures/fig2_depth.png)

Balancing only lower levels (chosen on validation) gave a **small** rare-item gain on 3 of 4 datasets,
which meets the success criterion fixed before the test. The evidence is weak: one Sports seed is below
plain k-means and the intervals do not include seed variance.

![Level-selective balancing](paper/figures/fig3_level_selective.png)

*Possible reasons:* level 1 holds the largest differences between items and is the first search decision;
lower levels hold fine detail, so evening them out costs little.

### RQ3. Collisions and search
* Relocating colliding items: helps once, hurts twice, otherwise within noise.
* Branch-size rescoring: no real effect (mean change 0.00002 in NDCG@10).
* Widening the beam from 10 to 50 helps only slightly.
* **Rare items are lost early:** only 57–67% survive the first code and 14–18% the second
  (popular: 62–75% and 27–42%).

![Beam survival](paper/figures/fig4_beam_survival.png)

*Possible reasons:* rare items have little training data, so their prefixes score low at the first
decisions and cannot be recovered; with 50 beams a mild pruning correction rarely changes the top 10.

> All "possible reasons" are hypotheses. The experiments measure the effects, not their causes.

## Proof of the runs

| Evidence | Where |
|---|---|
| Configuration, training log, validation and test metrics of all 252 runs | `results/runs/*.json` |
| Per-user hit and NDCG arrays behind every interval | `results/runs/*_peruser.npz` |
| Cluster job logs (GPU name printed at start; identifiers masked) | `logs/` |
| Test-suite output (13 tests) | `results/test_output.txt` |
| Numbers behind the figures | `results/figure_numbers.txt` |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q
python prepare.py --download      # raw data and text encoder
python prepare.py                 # item embeddings (GPU recommended)
python sweep.py                   # all runs; finished runs are skipped
python fix_encdec.py              # encoder-decoder runs at the gentler learning rate
cp results_encdec_lr/*.json results_encdec_lr/*.npz results/   # reruns replace the first attempt
python analyze.py results
```

One run:

```bash
python run.py --dataset beauty --condition balanced --seed 0 --arch decoder
```

On Slurm: `bash setup.sh`, then `sbatch slurm/run.sbatch` and `sbatch slurm/fix.sbatch`
(adjust the partition; `launch*.sh` are the submit-and-check helpers that were used).

Regenerate the report, figures and tables from the saved records, without a GPU:

```bash
python analyze.py results/runs    # writes results/runs/REPORT.md
python scripts/make_figures.py
python scripts/make_tables.py
```

**Note on the encoder-decoder runs.** At learning rate 1e-3, some shuffled-code runs diverged.
All 36 encoder-decoder runs were repeated at 3e-4 with 1000 warm-up steps, and only those are in
`results/runs/`. The logs keep both attempts.

## Repository map

```
semid/          code construction, RQ-VAE, models and beam search, data, metrics
run.py          train and test one condition
sweep.py        the full experiment plan, shardable across jobs
fix_encdec.py   the encoder-decoder reruns
analyze.py      bootstrap intervals and the report
tests/          unit tests
slurm/          job files
scripts/        figures and LaTeX tables from the saved records
results/        report, per-run records, CSV
logs/           cluster logs
paper/          LaTeX source, PDF and figures
```

## Limitations

* The co-occurrence baseline beats these small models in NDCG@10 on Beauty, Sports and Toys, so the
  absolute accuracy is not state of the art.
* Text is the only item signal; one model size; no SASRec baseline; no MicroLens or Yelp.
* 3 seeds; intervals are over users and are not corrected for multiple comparisons.
* 72 of 216 decoder-only runs stopped at the 200-epoch cap.
* The two architectures see different numbers of training targets, so compare them with care.
* Residual k-means and `all-mpnet-base-v2` embeddings differ from TIGER's setup.
* Raw data, embeddings, code files (`.npy`) and checkpoints are not stored here.

## References

The full list, with links, is in the [paper](paper/paper.pdf).
