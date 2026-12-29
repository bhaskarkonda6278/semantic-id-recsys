#!/bin/bash
# Run on the cluster: tests, then submit once. Running it again only reports progress.
cd ~/semid-v2 || exit 1
mkdir -p logs results
[ -e data ] || ln -s ~/semid-study/data data
[ -e .venv ] || ln -s ~/semid-study/.venv .venv
source .venv/bin/activate
ls data/*.npz

echo "===== jobs before"
squeue -u "$USER" -o "%i | %j | %T | %M | %R"
if [ -z "$(squeue -h -u "$USER" -n semid2)" ] && [ "$(ls results/*.json 2>/dev/null | wc -l)" -lt 252 ]; then
    echo "===== tests"
    python -m pytest -q -p no:cacheprovider || { echo "TESTS FAILED: nothing submitted"; exit 1; }
    echo "===== submit"
    if sbatch slurm/run.sbatch; then
        # the first job does a subset of the new runs, so stop it
        scancel -u "$USER" -n semid && echo "old 'semid' job stopped (its finished results are kept)"
    else
        echo "SUBMIT FAILED: old job left as it was"
    fi
fi
echo "===== jobs now"
squeue -u "$USER" -o "%i | %j | %T | %M | %R"
echo "===== finished runs: $(ls results/*.json 2>/dev/null | wc -l) of 252"
for f in logs/*.out; do [ -e "$f" ] && { echo "--- $f"; tail -n 6 "$f"; }; done
[ -e results/REPORT.md ] && { echo "===== REPORT"; cat results/REPORT.md; }
echo DONE
