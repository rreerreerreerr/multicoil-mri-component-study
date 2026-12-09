"""Measurement preparation for analytic and raw multi-coil MRI."""
from dataclasses import dataclass
import numpy as np
from mri_physics import MultiCoilOperator, ifft2c

@dataclass
class Case:
    op: MultiCoilOperator
    y: np.ndarray
    target: np.ndarray
    support: np.ndarray
    crop: tuple
    scale: float

def mask_lines(h,w,rng,accel,valid=None):
    acs=min(22, max(8, int(round(w*.08))))
    start=(w-acs+1)//2
    center=np.arange(start,start+acs)
    if valid is None:
        valid=np.arange(w)
    center=np.intersect1d(center,valid)
    available=np.setdiff1d(valid,center)
    weights=np.exp(-2*np.abs(available-w//2)/(w/2))
    count=round(len(valid)/accel)-len(center)
    if count<0: raise ValueError("ACS exceeds sample budget")
    keep=rng.choice(available,size=count,replace=False,p=weights/weights.sum())
    m=np.zeros(w,np.float32)
    m[np.r_[center,keep]]=1
    acs_mask=np.outer(np.ones(h,np.float32),np.isin(np.arange(w),center))
    return np.broadcast_to(m,(h,w)),acs_mask

def rss(coil_images):
    return np.sqrt(np.sum(abs(coil_images)**2,axis=0))

def prepare(kspace,mask,acs,reference=None):
    y=kspace*mask
    low=ifft2c(y*acs)
    calibration=rss(low)
    peak=float(np.percentile(calibration,99))
    if peak<=0: raise ValueError("No measurable center signal")
    maps=low/np.maximum(calibration,peak*.015)
    support=np.clip((calibration/peak-.045)/.13,0,1).astype(np.float32)
    crop=(slice(None),slice(None))
    if reference is not None:
        h,w=kspace.shape[-2:]
        rh,rw=reference.shape
        crop=(slice((h-rh)//2,(h+rh)//2),slice((w-rw)//2,(w+rw)//2))
    full=ifft2c(kspace)
    target=np.sum(np.conj(maps)*full,axis=0)
    scale=peak
    return Case(MultiCoilOperator(maps,mask),(y/scale).astype(np.complex64),target/scale,support,crop,scale)

def from_measured(full,reference,seed,accel):
    # Preserve the reference field of view while excluding padded columns from the mask.
    h,w=full.shape[-2:]
    valid=np.flatnonzero(np.any(full!=0,axis=(0,1)))
    mask,acs=mask_lines(h,w,np.random.default_rng(seed),accel,valid)
    if full.shape[0]>6:
        matrix=full[:,acs.astype(bool)]
        gram=matrix @ matrix.conj().T
        _,basis=np.linalg.eigh(gram)
        full=(basis[:,-6:].conj().T @ full.reshape(full.shape[0],-1)).reshape(6,h,w)
    c=prepare(full,mask,acs,reference)
    return c

def load_vol(path):
    import h5py
    with h5py.File(path) as f:
        y=f['kspace'][...].astype(np.complex64)
        ref=f['reconstruction_rss'][...].astype(np.float32)
        info=str(f.attrs.get('acquisition','unknown'))
    if y.ndim!=4 or ref.ndim!=3 or len(ref)!=len(y):
        raise ValueError("Expected a fully sampled multi-coil fastMRI file")
    return y,ref,info

def dc(case,x,lam,steps=5):
    rhs=case.op.adj(case.y)+lam*x
    return case.op.cg_solve(rhs,lam,x0=x,n_iter=steps)
