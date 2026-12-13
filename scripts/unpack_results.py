"""Decompress results/**/*.gz next to the archives (e.g. pred_new_id.jsonl.gz -> pred_new_id.jsonl)."""
import glob
import gzip
import os
import shutil

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
n = 0
for p in glob.glob(os.path.join(root, "**", "*.gz"), recursive=True):
    out = p[:-3]
    if not os.path.exists(out):
        with gzip.open(p, "rb") as a, open(out, "wb") as b:
            shutil.copyfileobj(a, b)
        n += 1
print(f"decompressed {n} files")
