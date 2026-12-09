"""Randomized all-slice latency measurement for primary comparisons."""
import argparse
import json,time
from pathlib import Path
import numpy as np
import torch
from benchmark import load_recon,cases_mri
from controls import wavelet
from bench_data import dc
from models import recon_cs_tv

parser=argparse.ArgumentParser()
for name in ('test','weights','settings','tuning','output'):
    parser.add_argument(name,type=Path)
args=parser.parse_args()
torch.set_num_threads(3)
conf=json.loads(args.settings.read_text())['measured']
tuning=json.loads(args.tuning.read_text())
first,second,late=json.loads(args.tuning.with_name('R4_sense_grid.json').read_text())['selected']
model=load_recon(args.weights)
rng=np.random.default_rng(193)
rows=[]
for _,i,c,_ in cases_mri(args.test,'R4 timing',4):
    def learned(score=False):
        x=model.initial(c,'learned',conf['tv'])
        return model.refine(c,x,3,gated=False,score=score,score_strength=conf['score_gain'],weight=conf['dc']['learned'])
    def matched():
        x=dc(c,c.op.adj(c.y),.07)
        x=dc(c,x,.22)
        return model.refine(c,x,3,gated=False,score=False,weight=conf['dc']['learned'])
    def tuned():
        x=dc(c,dc(c,c.op.adj(c.y),first),second)
        return model.refine(c,x,3,gated=False,score=False,weight=late)
    methods={'Warm start + CG':learned,'Score + CG':lambda:learned(True),'Matched CG-SENSE':matched,'Tuned CG-SENSE':tuned,
             'CS-TV (40)':lambda:recon_cs_tv(c.op,c.y,conf['tv'],40),
             'Wavelet L1 (24)':lambda:wavelet(c,tuning['wavelet_best'],24)}
    if not rows:
        for f in methods.values():f()
    for name in rng.permutation(list(methods)):
        tick=time.perf_counter()
        methods[name]()
        rows.append(dict(slice=i,method=name,s=time.perf_counter()-tick))
    print(i,flush=True)
args.output.write_text(json.dumps(rows,indent=2))
