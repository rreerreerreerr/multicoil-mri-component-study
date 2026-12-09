"""Apply frozen FLAIR settings to one T2 repetition per independent M4Raw participant."""
import argparse
import csv
import json
from pathlib import Path

import torch

from bench_data import dc
from benchmark import cases_mri, load_recon, metrics
from controls import wavelet
from models import recon_cs_tv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--name', default='external_t2.csv')
    parser.add_argument('volumes', nargs='+', type=Path)
    args = parser.parse_args()
    if len({p.stem.split('_')[0] for p in args.volumes}) != len(args.volumes):
        raise ValueError('Use a distinct participant per volume')
    torch.set_num_threads(2)
    recon = load_recon(args.weights)
    output = args.results/args.name
    with output.open('w') as stream:
        writer = None
        for factor in (4, 8):
            group = f'R{factor}'
            first, second, late = json.loads((args.results/f'{group}_sense_grid.json').read_text())['selected']
            haar = json.loads((args.results/f'{group}_settings.json').read_text())['wavelet_best']
            for volume in args.volumes:
                for _, index, case, ref in cases_mri(volume, group, factor):
                    start = recon.initial(case,'learned',.004)
                    warm = recon.refine(case,start,3,gated=False,score=False,weight=.20)
                    seed = dc(case,dc(case,case.op.adj(case.y),first,5),second,5)
                    methods = {
                        'Warm start + CG':warm,
                        'Tuned CG-SENSE':recon.refine(case,seed,3,gated=False,score=False,weight=late),
                        'CS-TV (40)':recon_cs_tv(case.op,case.y,.004,40),
                        'Wavelet L1 (24)':wavelet(case,haar,24),
                    }
                    for method,pred in methods.items():
                        row = dict(volume=volume.stem,group=group,index=index,method=method,**metrics(case,pred,ref))
                        if writer is None:
                            writer = csv.DictWriter(stream,row.keys())
                            writer.writeheader()
                        writer.writerow(row)
                    stream.flush()
                print(factor, volume.stem, flush=True)


if __name__=='__main__':
    main()
