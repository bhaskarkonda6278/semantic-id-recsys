#!/bin/bash
# Run once on an ICF head node, from the project folder:  bash setup.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p logs
python -m pytest -q
python prepare.py --download
echo "Setup finished. Now run:  sbatch slurm/run.sbatch"
