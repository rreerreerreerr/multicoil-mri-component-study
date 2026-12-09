"""Train convolutional prior and warm start with independent optimizers."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from learned import ResidualCNN,channels,loss_for

def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(8310)
    device=torch.device(args.device)
    rg=torch.Generator(device=device).manual_seed(2319)
    data=np.load(args.pairs)
    x=channels(torch.from_numpy(data['input'])).to(device)
    target=channels(torch.from_numpy(data['target'])).to(device)
    sup=torch.from_numpy(data['support'][:,None]).to(device)
    model=ResidualCNN(1).to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume,map_location=device,weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=.00025 if args.resume else .001,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00012)
    begin=time.perf_counter()
    losses=[]
    n=len(x)
    for step in range(args.steps):
        i=torch.randint(n,(args.batch,),device=device,generator=rg)
        xi,ti,si=x[i],target[i],sup[i]
        if step%2:
            xi,ti,si=xi.flip((-1,)),ti.flip((-1,)),si.flip((-1,))
        if step%4>=2:
            xi,ti,si=xi.flip((-2,)),ti.flip((-2,)),si.flip((-2,))
        opt.zero_grad(set_to_none=True)
        loss=loss_for(args.mode,model,xi,ti,si,rg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        schedule.step()
        losses.append(float(loss.detach()))
        if step==0 or (step+1)%100==0:
            print(step+1, float(np.mean(losses[-100:])),time.perf_counter()-begin,flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    torch.save(model.cpu().state_dict(),args.output/(args.mode+'.pt'))
    info=dict(steps=args.steps,batch=args.batch,params=sum(p.numel() for p in model.parameters()),
        seconds=time.perf_counter()-begin,loss=losses,device=str(device),torch=str(torch.__version__),
        patches=n,pairs=int(data['num_pairs']),real_pairs=int(data['num_real']))
    (args.output/(args.mode+'.json')).write_text(json.dumps(info))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['initializer','score'])
    p.add_argument('pairs',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--resume',type=Path)
    p.add_argument('--steps',type=int,default=1800)
    train(p.parse_args())
