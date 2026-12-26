"""Read saved confusion matrices and recover per-class counts without refitting."""
from pathlib import Path
import re
import numpy as np


def read_pair(path):
    raw = path.read_text(encoding="utf-8-sig")
    matrices = []
    for block in re.findall(r"\[\[\s*\d+[\d\s\[\]]+?\]\]", raw):
        cells = [int(value) for value in re.findall(r"\d+", block)]
        if len(cells) == 9:
            matrices.append(np.array(cells).reshape(3, 3))
    if len(matrices) != 2:
        raise ValueError(f"Expected baseline and candidate matrices in {path.name}")
    if not np.array_equal(matrices[0].sum(axis=1), matrices[1].sum(axis=1)):
        raise ValueError("The models were evaluated on different label counts")
    return matrices


def report(path):
    base, trial = read_pair(path)
    print(f"\n{path.name} | {base.sum():,} reviews")
    for label, matrix in (("Previous", base), ("Candidate", trial)):
        neutral = matrix[1, 1]
        calls = matrix[:, 1].sum()
        precision = neutral / calls if calls else 0
        print(f"{label}: neutral precision {precision:.2%}, "
              f"neutral recall {neutral / matrix[1].sum():.2%}, "
              f"accuracy {matrix.trace()/matrix.sum():.2%}")
    for i, label in enumerate(["negative", "neutral", "positive"]):
        print(f"{label}: {trial[i,i]-base[i,i]:+d} net correct")
    print("False neutrals removed (net):", base[[0, 2], 1].sum() - trial[[0, 2], 1].sum())


if __name__ == "__main__":
    for name in ("yelp_results.txt", "malaysia_results.txt"):
        report(Path(__file__).with_name(name))
