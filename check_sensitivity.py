"""Evaluate the supplementary development-selected setting without changing the primary comparisons."""
import argparse
import csv
import json
from pathlib import Path

import torch

from bench_data import dc
from benchmark import cases_mri, load_recon, metrics

parser = argparse.ArgumentParser()
parser.add_argument('weights', type=Path)
parser.add_argument('grid', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('volumes', type=Path, nargs='+')
args = parser.parse_args()
torch.set_num_threads(2)
model = load_recon(args.weights)
first, second, late = json.loads(args.grid.read_text())['selected']
with args.output.open('w') as stream:
    writer = None
    for volume in args.volumes:
        for _, index, case, reference in cases_mri(volume, 'R8', 8):
            initial = dc(case, case.op.adj(case.y), first, 5)
            seed = dc(case, initial, second, 5)
            image = model.refine(case, seed, 3, gated=False, score=False, weight=late)
            row = dict(volume=volume.stem, slice=index, **metrics(case, image, reference))
            if writer is None:
                writer = csv.DictWriter(stream, row.keys())
                writer.writeheader()
            writer.writerow(row)
        stream.flush()
