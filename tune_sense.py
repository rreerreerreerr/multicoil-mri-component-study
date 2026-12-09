"""Tune CNN-free CG on development slices and evaluate frozen settings."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from bench_data import dc
from benchmark import cases_mri, load_recon, metrics

FIRST = (.005, .035, .07, .25)
SECOND = (.005, .07, .22, .65)
LATE = (.015, .08, .20, .65)


def main():
    parser = argparse.ArgumentParser()
    for field in ('dev', 'test', 'weights', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--factor', type=int, choices=(4, 8), required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = load_recon(args.weights)
    combinations = list(itertools.product(FIRST, SECOND, LATE))
    grid = {key: [] for key in combinations}
    for _, index, case, ref in cases_mri(args.dev, 'CG-SENSE development', args.factor, [2, 6, 10, 14]):
        start = case.op.adj(case.y)
        for first in FIRST:
            intermediate = dc(case, start, first, 5)
            for second in SECOND:
                seed = dc(case, intermediate, second, 5)
                for late in LATE:
                    result = model.refine(case, seed, 3, gated=False, score=False, weight=late)
                    pair = np.abs(result[case.crop]) - ref/case.scale
                    grid[first, second, late].append(float(np.mean(pair**2)))
        print('Development slice', index, flush=True)
    # Reference peak-to-peak range cancels when ranking mean PSNR on the same slices.
    ranked = sorted(grid, key=lambda k: np.mean(np.log(grid[k])))
    best = ranked[0]
    print('Selected', best, flush=True)
    rows = []
    for group, index, case, ref in cases_mri(args.test, f'R{args.factor}', args.factor):
        first, second, late = best
        seed = dc(case, dc(case, case.op.adj(case.y), first, 5), second, 5)
        pred = model.refine(case, seed, 3, gated=False, score=False, weight=late)
        rows.append(dict(group=group,index=index,method='Tuned CG-SENSE',**metrics(case,pred,ref)))
        print('Test slice', index, flush=True)
    with (args.output/f'R{args.factor}_sense.csv').open('w') as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output/f'R{args.factor}_sense_grid.json').write_text(json.dumps({
        'selected':best, 'development_slices':[2,6,10,14],
        'grid':[dict(lambdas=k, slice_mse=grid[k]) for k in ranked]},indent=2))


if __name__ == '__main__':
    main()
