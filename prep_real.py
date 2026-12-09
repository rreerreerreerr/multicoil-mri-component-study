"""Build patch pairs exclusively from fully sampled measured FLAIR k-space."""
import argparse
from pathlib import Path
import numpy as np
import torch
from bench_data import load_vol,from_measured,dc
from models import recon_cs_tv

def main(args):
    torch.set_num_threads(3)
    k,reference,contrast=load_vol(args.train_volume)
    rows,cols=reference.shape[-2:]
    h=k.shape[-2]
    readout=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k,axes=-2),axis=-2,norm='ortho'),axes=-2)
    band=readout[:,:,(h-rows)//2:(h+rows)//2,:]
    k=np.fft.fftshift(np.fft.fft(np.fft.ifftshift(band,axes=-2),axis=-2,norm='ortho'),axes=-2).astype(np.complex64)
    rng=np.random.default_rng(1972)
    inputs=[];targets=[];supports=[]
    training=[i for i in range(len(k)) if i not in (2,6,10,14)]
    repeats=(4,4,6,6,8,8)
    for i in training:
        for j,accel in enumerate(repeats):
            c=from_measured(k[i],reference[i],4000+i*13+j,accel)
            if args.tv_start:
                start=recon_cs_tv(c.op,c.y,.004,15)
            else:
                start=dc(c,c.op.adj(c.y),.07)
            x=start[c.crop]
            phase=np.angle(c.target[c.crop])
            ref=np.exp(1j*phase)*(reference[i]/c.scale)
            support=c.support[c.crop]
            for _ in range(16):
                u=int(rng.integers(0,x.shape[0]-63))
                v=int(rng.integers(0,x.shape[1]-63))
                window=np.s_[u:u+64,v:v+64]
                inputs.append(x[window]);targets.append(ref[window]);supports.append(support[window])
        print(contrast,i,len(inputs),flush=True)
    pairs=len(training)*len(repeats)
    np.savez(args.destination,input=np.asarray(inputs,np.complex64),target=np.asarray(targets,np.complex64),
             support=np.asarray(supports,np.float32),num_pairs=pairs,num_real=pairs)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('train_volume',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--tv-start',action='store_true')
    main(p.parse_args())
