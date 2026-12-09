"""Noise-conditioned refinement and comparison controls."""
import numpy as np
import torch
from bench_data import dc
from learned import channels, complex_image, noise_condition
from models import recon_cs_tv

class Recon:
    def __init__(self, initializer, score):
        self.initializer=initializer
        self.score=score

    @torch.inference_mode()
    def correct(self,model,x,condition):
        inp=channels(torch.from_numpy(x.astype(np.complex64))[None])
        correction=model(inp,condition(inp))
        return complex_image(correction)[0].numpy()

    def initial(self,case,kind,tv_weight):
        if kind=='tv':
            return recon_cs_tv(case.op,case.y,tv_weight,20)
        seed=dc(case,case.op.adj(case.y),.07)
        if kind=='sense':
            return seed
        support=torch.from_numpy(case.support)[None,None]
        proposal=seed+self.correct(self.initializer,seed,lambda x:support)
        return dc(case,proposal,.22)

    def refine(self,case,start,steps,placement='all',gated=True,score=True,weight=.75,score_strength=1.):
        x=start.copy()
        levels=np.geomspace(.060,.012,steps+1)
        for i,(s,n) in enumerate(zip(levels[:-1],levels[1:])):
            delta=score_strength*s*self.correct(self.score,x,lambda z:noise_condition(torch.tensor(s,dtype=z.dtype),z)) if score else 0.
            z=x-delta
            if placement=='all' or (placement=='final' and i+1==steps):
                fit=dc(case,z,weight*(.5+s/levels[0]),3)
                if gated:
                    fit=z+case.support*(fit-z)
            else:
                fit=z
            x=fit if i+1==steps else fit+(n/s)*(x-fit)
        return x
