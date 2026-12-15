"""Tabulate interval bounds for the Weyl Schur determinant on the middle branch."""
import csv
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'proof' / 'growth'))
from certify_growth import R, confirm, profile, determinant


def main():
    background = profile()
    samples = {}
    for j in range(56570, 56771, 5):
        lam = j * R("1e-14")
        det, _, _ = determinant(background, lam)
        samples[j] = 10**15 * det / lam

    for j, lo, hi in [(56600, '-19.9', '-19.5'), (56700, '8.0', '8.4')]:
        y = samples[j]
        confirm(R(lo) < y < R(hi), 'plotted sign bounds')
        print('10^10 lambda', j/10000, 'scaled E bounds', float(y.lower()), float(y.upper()))

    with (root / 'results' / 'growth_bounds.csv').open('w', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(('1e10_lambda', '1e15_E_mid', 'lower_outward', 'upper_outward'))
        for j, value in samples.items():
            rows.writerow((j/1e4, float(value.mid()),
                           np.nextafter(float(value.lower()), -np.inf),
                           np.nextafter(float(value.upper()), np.inf)))


if __name__ == '__main__':
    main()
