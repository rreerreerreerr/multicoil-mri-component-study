"""Check data misfit sensitivity and orientation on the native scanner mask."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as E
import h5py
import numpy as np
import torch
from benchmark import load_recon
from bench_data import dc
from models import recon_cs_tv
from PIL import Image, ImageDraw, ImageFont
from prospective import from_mrd
parser=argparse.ArgumentParser()
for name in ('input','weights','settings','output'):
    parser.add_argument(name,type=Path)
args=parser.parse_args()
p=args.input
torch.set_num_threads(3)
with h5py.File(p) as f:
 group=f['dataset']
 xml=group['xml'][()];xml=xml if isinstance(xml,bytes) else xml.flatten()[0]
 protocol=E.fromstring(xml).findtext('.//{*}protocolName')
 h=group['data'].fields('head')[1]
 directions={k:h[k].tolist() for k in ('read_dir','phase_dir','slice_dir')}
c,meta=from_mrd(p)
conf=json.loads(args.settings.read_text())['measured']
recon=load_recon(args.weights)
seed=recon.initial(c,'learned',conf['tv'])
baseline=dc(c,c.op.adj(c.y),.07)
baseline=dc(c,baseline,.22)
def residual(x):return float(np.linalg.norm(c.op.fwd(x)-c.y)/np.linalg.norm(c.y))
r={str(w):residual(recon.refine(c,seed,3,gated=False,score=False,weight=w)) for w in (.05,.20,.80)}
r['matched_CG_SENSE']=residual(recon.refine(c,baseline,3,gated=False,score=False,weight=.20))
names=['CS-TV', 'Matched CG-SENSE', 'Warm start + CG', 'Score + CG', 'Score + gated CG']
predictions=[
    recon_cs_tv(c.op,c.y,conf['tv'],40),
    recon.refine(c,baseline,3,gated=False,score=False,weight=.20),
    recon.refine(c,seed,3,gated=False,score=False,weight=.20),
    recon.refine(c,seed,3,gated=False,score=True,score_strength=conf['score_gain'],weight=.20),
    recon.refine(c,seed,3,gated=True,score=True,score_strength=conf['score_gain'],weight=.20),
]
values={name:residual(pred) for name,pred in zip(names,predictions)}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(dict(protocol=protocol,directions=directions,grid=meta,
    residuals=r,methods=values),indent=2))
side,gap,left=230,18,10
panel=Image.new('RGB',(2*left+len(names)*side+(len(names)-1)*gap,side+77),'white')
draw=ImageDraw.Draw(panel)
label=ImageFont.truetype('LiberationSerif-Bold.ttf',22)
number=ImageFont.truetype('LiberationSerif-Regular.ttf',21)
w=float(np.percentile(abs(predictions[0]),99.5))
for i,(name,pred) in enumerate(zip(names,predictions)):
    x=left+i*(side+gap)
    draw.text((x+side/2,19),name,font=label,fill='#142f43',anchor='mm')
    pix=Image.fromarray(np.uint8(np.clip(abs(pred)/w,0,1)*255))
    pix.thumbnail((side,side),Image.Resampling.NEAREST)
    panel.paste(pix,(x+(side-pix.width)//2,40+(side-pix.height)//2))
    draw.text((x+side/2,side+55),f'Residual {values[name]:.4f}',font=number,fill='#142f43',anchor='mm')
panel.save(args.output.with_name('prospective.png'))
print(protocol,directions,r,values)
