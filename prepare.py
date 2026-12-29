"""python prepare.py --download   (login node: fetch files only)
python prepare.py              (GPU job: make text embeddings)"""
import sys
from semid import data

for name in data.DATASETS:
    (data.download if "--download" in sys.argv else data.prepare)(name)
