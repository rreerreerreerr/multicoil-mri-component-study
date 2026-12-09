"""Freeze settings on development cases before evaluating the held-out sets."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from bench_data import from_measured, load_vol, rss, ifft2c
from learned import ResidualCNN
from reconstruct import Recon
from models import recon_cs_tv
from mri_physics import compute_psnr, ssim_map

def metrics(case,pred,reference):
    p=np.abs(pred[case.crop])
    ref=reference/case.scale
    smap=ssim_map(p,ref)
    fg=ref>.08*np.percentile(ref,99)
    mse=(p-ref)**2
    return dict(psnr=compute_psnr(p,ref),ssim=float(smap.mean()),
        fg_ssim=float(smap[fg].mean()),bg_ssim=float(smap[~fg].mean()),
        bg_rmse=float(np.sqrt(mse[~fg].mean())),fg_rmse=float(np.sqrt(mse[fg].mean())),
        residual=float(np.linalg.norm(case.op.fwd(pred)-case.y)/np.linalg.norm(case.y)))

def cases_mri(path,group,accel,ids=None):
    k,ref,info=load_vol(path)
    h,w=k.shape[-2:]
    rh,rw=ref.shape[-2:]
    raw=rss(ifft2c(k[len(k)//2]))[(h-rh)//2:(h+rh)//2,(w-rw)//2:(w+rw)//2]
    difference=np.linalg.norm(raw-ref[len(k)//2])/np.linalg.norm(ref[len(k)//2])
    print(group,info,k.shape,ref.shape,'RSS verification relative difference',difference,flush=True)
    if difference>.015:
        raise ValueError("RSS target is not consistent with the fully sampled measurements")
    if ids is None:
        ids=np.unique(np.rint(np.linspace(2,len(k)-3,min(8,len(k)-4))).astype(int))
    # Readout is fully available at every acquired phase-encode line. Remove
    # readout oversampling in the spatial readout axis before reconstruction.
    readout=np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(k,axes=-2),axis=-2,norm='ortho'),axes=-2)
    band=readout[:,:,(h-rh)//2:(h+rh)//2,:]
    k=np.fft.fftshift(np.fft.fft(np.fft.ifftshift(band,axes=-2),axis=-2,norm='ortho'),axes=-2).astype(np.complex64)
    for j in ids:
        yield group,int(j),from_measured(k[j],ref[j],9373+int(j),accel),ref[j]

def load_recon(path):
    nets=[]
    for filename in ('initializer.pt','score.pt'):
        model=ResidualCNN(1)
        model.load_state_dict(torch.load(path/filename,map_location='cpu',weights_only=True))
        nets.append(model.eval())
    return Recon(*nets)

def select(recon,valid):
    tv_grid=[.0008,.002,.004,.008,.016]
    values={}
    for lam in tv_grid:
        values[lam]=float(np.mean([metrics(c,recon_cs_tv(c.op,c.y,lam,40),r)['psnr'] for _,_,c,r in valid]))
    best=max(values,key=values.get)
    refined={}
    for start in ['learned','tv']:
        warm=[recon.initial(c,start,best) for _,_,c,r in valid]
        for lam in [.2,.75,2.5]:
            refined[(start,lam)]=float(np.mean([
                metrics(c,recon.refine(c,x,3,weight=lam),r)['psnr']
                for (_,_,c,r),x in zip(valid,warm)]))
    pick={start:max((x for x in refined if x[0]==start),key=refined.get)[1] for start in ('learned','tv')}
    return dict(tv=best,tv_grid=values,dc=pick,refine_grid={str(k):v for k,v in refined.items()})

def methods_for(recon,c,config):
    w=config['tv']; a=config['dc']['learned']; b=config['dc']['tv']
    def learned(steps=3,placement='all',gate=True,score=True):
        return recon.refine(c,recon.initial(c,'learned',w),steps,placement,gate,score,a)
    return {
      'ZF':lambda: c.op.adj(c.y),
      'SENSE':lambda:recon.initial(c,'sense',w),
      'CS-TV':lambda:recon_cs_tv(c.op,c.y,w,40),
      'CS-TV-20':lambda:recon.initial(c,'tv',w),
      'Initializer':lambda:recon.initial(c,'learned',w),
      'PI-DiffNet':learned,
      'PI-DiffNet-1':lambda:learned(1),
      'PI-DiffNet-5':lambda:learned(5),
      'No DC':lambda:learned(placement='none'),
      'Final DC':lambda:learned(placement='final'),
      'Ungated DC':lambda:learned(gate=False),
      'CG only':lambda:learned(score=False),
      'TV + refinement':lambda:recon.refine(c,recon.initial(c,'tv',w),3,weight=b),
    }

def main(args):
    torch.set_num_threads(args.threads)
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    recon=load_recon(args.weights)
    if args.train_volume.resolve()==args.test_volume.resolve():
        raise ValueError('Separate acquisition required')
    import h5py
    with h5py.File(args.train_volume) as train, h5py.File(args.test_volume) as test_file:
        a,b=train.attrs.get('patient_id'),test_file.attrs.get('patient_id')
        if a is not None and a==b:
            raise ValueError('A patient appears in both development and external test')
    dev=list(cases_mri(args.train_volume,'development',4,[2,6,10,14]))
    setting={'measured':select(recon,dev)}
    test=list(cases_mri(args.test_volume,'R4',4))+list(cases_mri(args.test_volume,'R8',8))
    (out/'settings.json').write_text(json.dumps(setting,indent=2))
    order=np.random.default_rng(822)
    rows=[]; images={}; timing={}
    selected={}
    for group,i,c,r in test:
        domain='measured' if group.startswith('R') else 'synthetic'
        funcs=methods_for(recon,c,setting[domain])
        if group=='R8':
            keys=('ZF','SENSE','CS-TV','CS-TV-20','Initializer','PI-DiffNet',
                  'PI-DiffNet-1','PI-DiffNet-5','TV + refinement')
            funcs={key:funcs[key] for key in keys}
        first=group not in selected
        if first:
            selected[group]=i
            images[group+'/reference']=(r/c.scale).astype(np.float32)
        for method in order.permutation(list(funcs)):
            pred=funcs[method]()
            rows.append(dict(group=group,index=i,method=method,**metrics(c,pred,r)))
            if first:
                images[f'{group}/{method}']=abs(pred[c.crop]).astype(np.float32)
        if i==selected[group] and group in ('S4','R4'):
            keys=['CS-TV','CS-TV-20','Initializer','PI-DiffNet','PI-DiffNet-1','PI-DiffNet-5','TV + refinement']
            timing[group]={k:[] for k in keys}
            for rep in range(6):
                for k in order.permutation(keys):
                    t=time.perf_counter();funcs[k]();ms=(time.perf_counter()-t)*1000
                    if rep:timing[group][k].append(ms)
        print(group,i,len(rows),flush=True)
    with (out/'per_slice.csv').open('w') as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    # Public-volume measurements are not redistributed in the reproducibility archive.
    np.savez_compressed(out/'panels.npz',**images)
    timing['environment']=dict(cpu=platform.processor(),
        cpu_model=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
        threads=args.threads,torch=torch.__version__,numpy=np.__version__,platform=platform.platform())
    (out/'timing.json').write_text(json.dumps(timing,indent=2))
    (out/'panel_indices.json').write_text(json.dumps(selected,indent=2))
    _,_,check_case,_=test[0]
    check_image=check_case.op.adj(check_case.y)*(1+.3j)
    left=np.vdot(check_case.op.fwd(check_image),check_case.y)
    right=np.vdot(check_image,check_case.op.adj(check_case.y))
    error=float(abs(left-right)/max(abs(left),1e-12))
    (out/'numerics.json').write_text(json.dumps(dict(measured_adjoint_relative_error=error),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('train_volume',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--test-volume',type=Path,required=True)
    p.add_argument('--threads',type=int,default=3)
    main(p.parse_args())
