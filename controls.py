"""Matched CNN-off control and transform-sparse baselines on recorded MRI."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from benchmark import cases_mri, load_recon, metrics
from bench_data import dc
from models import recon_cs_tv

def haar(x,axis,inverse=False):
    z=np.moveaxis(x,axis,-1)
    if inverse:
        lo,hi=np.split(z,2,axis=-1)
        out=np.empty_like(z)
        out[...,::2]=(lo+hi)*.7071067811865476
        out[...,1::2]=(lo-hi)*.7071067811865476
    else:
        a,b=z[...,::2],z[...,1::2]
        out=np.concatenate(((a+b)*.7071067811865476,(a-b)*.7071067811865476),axis=-1)
    return np.moveaxis(out,-1,axis)

def prox(x,threshold):
    out=x.copy()
    h,w=out.shape
    for factor in (1,2):
        a=out[:h//factor,:w//factor]
        a[:]=haar(haar(a,0),1)
    factor=np.maximum(1-threshold/np.maximum(abs(out),1e-12),0)
    factor[:h//4,:w//4]=1
    out*=factor
    for factor in (2,1):
        a=out[:h//factor,:w//factor]
        a[:]=haar(haar(a,1,True),0,True)
    return out

def wavelet(case,lam,n_iter):
    op,y=case.op,case.y
    b=op.adj(y)
    h,w=b.shape
    pad=((0,(-h)%4),(0,(-w)%4))
    x=np.pad(b,pad); z=x.copy(); t=1.
    for _ in range(n_iter):
        gradient=np.pad(op.normal(z[:h,:w])-b,pad)
        updated=prox(z-.90*gradient,.90*lam)
        next_t=.5*(1+np.sqrt(1+4*t*t))
        z=updated+(t-1)/next_t*(updated-x)
        x,t=updated,next_t
    return x[:h,:w]

def main():
    p=argparse.ArgumentParser()
    for s in ('development','test','weights','settings','output'):p.add_argument(s,type=Path)
    p.add_argument('--factor',type=int,choices=[4,8],required=True)
    a=p.parse_args()
    torch.set_num_threads(3)
    recon=load_recon(a.weights)
    cfg=json.loads(a.settings.read_text())['measured']
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    a_label=f'R{a.factor}'
    dev=list(cases_mri(a.development,'dev',a.factor,[2,6,10,14]))
    grid=[.0005,.001,.002,.004,.008,.016]
    def psnr(pred,case,ref):return metrics(case,pred,ref)['psnr']
    tuning={lam:np.mean([psnr(wavelet(c,lam,30),c,r) for _,_,c,r in dev]) for lam in grid}
    best=max(tuning,key=tuning.get)
    rows=[]
    rg=np.random.default_rng(805+a.factor)
    cpu=next((x.split(':',1)[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),platform.processor())
    assets={}
    for g,i,c,r in cases_mri(a.test,a_label,a.factor):
        def warm(use_cnn,score=False,gate=False,extra=True):
            if use_cnn:
                seed=recon.initial(c,'learned',cfg['tv'])
            else:
                seed=dc(c,c.op.adj(c.y),.07,5)
                seed=dc(c,seed,.22,5)
            return recon.refine(c,seed,3,gated=gate,score=score,score_strength=cfg['score_gain'],
                                weight=cfg['dc']['learned']) if extra else seed
        methods={
            'Matched CG-SENSE':lambda:warm(False),
            'Warm start + CG':lambda:warm(True),
            'Initializer':lambda:warm(True,extra=False),
            'Score + CG':lambda:warm(True,score=True),
            'Warm start + gated CG':lambda:warm(True,gate=True),
            'Score + gated CG':lambda:warm(True,score=True,gate=True),
            'CS-TV (24)':lambda:recon_cs_tv(c.op,c.y,cfg['tv'],24),
            'CS-TV (40)':lambda:recon_cs_tv(c.op,c.y,cfg['tv'],40),
            'CS-TV (80)':lambda:recon_cs_tv(c.op,c.y,cfg['tv'],80),
            'Wavelet L1 (24)':lambda:wavelet(c,best,24),
            'Wavelet L1 (80)':lambda:wavelet(c,best,80),
        }
        if not rows:
            for method in methods.values():method()
            assets['ref']=(r/c.scale).astype(np.float32)
        for name in rg.permutation(list(methods)):
            start=time.perf_counter()
            x=methods[name]()
            latency=time.perf_counter()-start
            rows.append(dict(group=g,index=i,method=name,latency=latency,**metrics(c,x,r)))
            if i==2:assets[name]=abs(x[c.crop])
        with (out/(g+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,rows[0].keys());writer.writeheader();writer.writerows(rows)
        print(g,i,flush=True)
    (out/(a_label+'_settings.json')).write_text(json.dumps(dict(wavelet_grid=tuning,wavelet_best=best,cpu=cpu,threads=3),indent=2))
    np.savez_compressed(out/(a_label+'_panels.npz'),**assets)
if __name__=='__main__':main()
