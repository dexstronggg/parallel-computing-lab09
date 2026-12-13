import csv
from pathlib import Path

import numpy as np

from .ros import Grid, sequential


def main():
    out = Path("report")
    rows = []
    for n, cases in [(20000, ("short", "mid_m", "main")),
                     (800, ("implicit", "explicit"))]:
        fine = sequential(Grid(n, 10000))
        for case in cases:
            delta = np.abs(np.load(out / f"{case}.npy")-fine)
            assert np.isfinite(delta).all()
            rows.append([case, n, 10000, delta.max(), delta[-1].max()])
    with (out / "refine.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("case n reference_m max_diff final_diff".split())
        writer.writerows(rows)
    print(rows)


if __name__ == "__main__":
    main()
