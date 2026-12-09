"""Reconstruct the central readout plane of a prospectively sampled 3D MRD scan."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET
import h5py
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from bench_data import prepare
from benchmark import methods_for,load_recon

def from_mrd(path):
    with h5py.File(path) as f:
        group=next(f[k] for k in f if isinstance(f[k],h5py.Group) and 'data' in f[k] and 'xml' in f[k])
        metadata=group['xml'][()]
        if not isinstance(metadata,(str,bytes)):
            metadata=metadata.flatten()[0]
        enc=ET.fromstring(metadata).find('{*}encoding')
        dims=enc.find('{*}encodedSpace/{*}matrixSize')
        n,w,h=[int(dims.findtext('{*}'+k)) for k in ('x','y','z')]
        limits=enc.find('{*}encodingLimits')
        def center(key,size):
            v=limits.findtext('{*}'+key+'/{*}center') if limits is not None else None
            return int(v) if v is not None else size//2
        # Siemens header reports a padded phase dimension. Use the native
        # encoded phase support declared by its acquisition loop limits.
        if limits is not None:
            lo=limits.findtext('{*}kspace_encoding_step_1/{*}minimum')
            hi=limits.findtext('{*}kspace_encoding_step_1/{*}maximum')
            if lo=='0' and hi is not None:
                w=min(w,int(hi)+1)
        y0=center('kspace_encoding_step_1',w)
        z0=center('kspace_encoding_step_2',h)
        d=group['data']
        matrix=None
        count=np.zeros((h,w),np.int16)
        for begin in range(0,len(d),384):
            records=d[begin:begin+384]
            for acq in records:
                head=acq['head'];idx=head['idx']
                if int(head['flags']) & (1<<18):
                    continue
                if any(int(idx[k]) for k in ('average','contrast','phase','repetition','set')):
                    continue
                z=int(idx['kspace_encode_step_2'])-z0+h//2
                y=int(idx['kspace_encode_step_1'])-y0+w//2
                if not (0<=z<h and 0<=y<w):
                    continue
                samples=int(head['number_of_samples']); channels=int(head['active_channels'])
                data=np.asarray(acq['data'])
                if not samples or not channels or not data.size:
                    continue
                if data.dtype.fields:
                    pair=[data[name] for name in data.dtype.names[:2]]
                    data=pair[0]+1j*pair[1]
                elif not np.iscomplexobj(data):
                    data=np.ascontiguousarray(data,np.float32).view(np.complex64)
                if data.size!=channels*samples:
                    raise ValueError('Unexpected acquisition size')
                if matrix is None:
                    matrix=np.zeros((channels,h,w),np.complex64)
                if channels!=len(matrix):
                    continue
                # A centered inverse FFT at readout coordinate zero is the sum
                # across readout samples, scaled by the unitary transform factor.
                matrix[:,z,y]+=data.reshape(channels,samples).sum(1)/np.sqrt(n)
                count[z,y]+=1
        if matrix is None or not np.any(count):
            raise ValueError('No image acquisitions read')
    matrix/=np.maximum(count,1)
    mask=count>0
    acs=np.zeros(mask.shape,bool)
    for r in range(3,13):
        region=np.s_[h//2-r:h//2+r,w//2-r:w//2+r]
        if mask[region].all():
            acs[region]=True
        else:
            break
    if acs.sum()<36:
        raise ValueError('No contiguous central calibration region found')
    channels=len(matrix)
    if channels>6:
        a=matrix[:,acs]
        _,basis=np.linalg.eigh(a@a.conj().T)
        matrix=(basis[:,-6:].conj().T@matrix.reshape(channels,-1)).reshape(6,h,w)
    c=prepare(matrix,mask,acs)
    return c,dict(phase_grid=[h,w],receiver_channels=channels,kspace_samples=int(mask.sum()),
                  calibration_samples=int(acs.sum()),nominal_grid_ratio=float(mask.size/mask.sum()))

def main():
    p=argparse.ArgumentParser()
    for k in ('source','weights','configuration','output'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    torch.set_num_threads(3)
    args.output.mkdir(parents=True,exist_ok=True)
    case,metadata=from_mrd(args.source)
    cfg=json.loads(args.configuration.read_text())['measured']
    model=load_recon(args.weights)
    methods=methods_for(model,case,cfg)
    start=model.initial(case,'learned',cfg['tv'])
    def refine(gated,score=True):
        return model.refine(case,start,3,gated=gated,score=score,
                            score_strength=cfg['score_gain'],weight=cfg['dc']['learned'])
    methods.update({'PI-DiffNet':lambda:refine(False),'Gated control':lambda:refine(True),
                    'CG-only control':lambda:refine(False,False)})
    arrays={};values={}
    names=['CS-TV','CG-only control','PI-DiffNet','Gated control']
    for k in names:
        t=perf_counter()
        pred=methods[k]()
        latency=(perf_counter()-t)*1000
        residual=float(np.linalg.norm(case.op.fwd(pred)-case.y)/np.linalg.norm(case.y))
        arrays[k]=abs(pred)
        values[k]=dict(residual=residual,latency_ms=latency)
    w=float(np.percentile(arrays['CS-TV'],99.5))
    side=338
    panel=Image.new('RGB',(4*(side+12)+14,side+90),'white')
    draw=ImageDraw.Draw(panel)
    for i,k in enumerate(names):
        x=7+i*(side+12)
        draw.text((x+side/2,26),k,font=ImageFont.truetype('DejaVuSans-Bold.ttf',28),fill='#142f43',anchor='mm')
        pix=Image.fromarray(np.uint8(np.clip(arrays[k]/w,0,1)*255))
        pix.thumbnail((side,side),Image.Resampling.NEAREST)
        panel.paste(pix,(x+(side-pix.width)//2,54+(side-pix.height)//2))
    draw.text((14,side+63),'Prospectively acquired k-space. Common magnitude window.',font=ImageFont.truetype('DejaVuSans.ttf',25),fill='#263b4a')
    panel.save(args.output/'prospective.png')
    (args.output/'prospective.json').write_text(json.dumps(dict(metadata=metadata,methods=values),indent=2))
    print(metadata,values,flush=True)
if __name__=='__main__':
    main()
