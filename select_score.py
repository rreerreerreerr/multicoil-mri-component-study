import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from benchmark import cases_mri,metrics,load_recon
from learned import ResidualCNN
from reconstruct import Recon

def main():
 p=argparse.ArgumentParser()
 for key in ('development','test','base','continued','config','out'):p.add_argument(key,type=Path)
 a=p.parse_args();torch.set_num_threads(3)
 base=load_recon(a.base)
 net=ResidualCNN(1)
 net.load_state_dict(torch.load(a.continued,map_location='cpu',weights_only=True))
 extended=Recon(base.initializer,net.eval())
 cfg=json.loads(a.config.read_text())['measured']
 models={'original':base,'continued':extended}
 options=[('original',1.),('continued',1.),('original',.5),('continued',.5),('original',0.)]
 vals={opt:[] for opt in options}
 def predict(model,case,start,gain):
  return model.refine(case,start,3,gated=False,score=gain>0,score_strength=gain,weight=cfg['dc']['learned'])
 for factor in (4,8):
  for _,i,c,y in cases_mri(a.development,'dev',factor,[2,6,10,14]):
   start=base.initial(c,'learned',cfg['tv'])
   for opt in options:
    result=predict(models[opt[0]],c,start,opt[1])
    vals[opt].append(metrics(c,result,y)['psnr'])
 means={opt:float(np.mean(values)) for opt,values in vals.items()}
 choice=max(options[:-1],key=means.get)
 result={'selected':list(choice),'grid':{str(k):v for k,v in means.items()}}
 a.out.mkdir(exist_ok=True)
 (a.out/'selection.json').write_text(json.dumps(result,indent=2))
 print(result,flush=True)
 rows=[]
 for factor in (4,8):
  for g,i,c,y in cases_mri(a.test,f'R{factor}',factor):
   start=base.initial(c,'learned',cfg['tv'])
   for name,gate,gain in [('PI-DiffNet',False,choice[1]),('Gated PI-DiffNet',True,choice[1])]:
    pred=models[choice[0]].refine(c,start,3,gated=gate,score_strength=gain,weight=cfg['dc']['learned'])
    rows.append(dict(group=g,index=i,method=name,**metrics(c,pred,y)))
   if factor==4 and i==2:
    methods={'PI-DiffNet':lambda:predict(models[choice[0]],c,base.initial(c,'learned',cfg['tv']),choice[1]),
             'CG only, ungated':lambda:predict(base,c,base.initial(c,'learned',cfg['tv']),0.)}
    times={k:[] for k in methods}
    for k,fn in methods.items():
     fn()
     for _ in range(4):
      t=time.perf_counter();fn(); times[k].append((time.perf_counter()-t)*1000)
    (a.out/'timing.json').write_text(json.dumps(times,indent=2))
    np.savez_compressed(a.out/'selected_panel.npz',ungated=abs(predict(models[choice[0]],c,start,choice[1])[c.crop]),
     gated=abs(models[choice[0]].refine(c,start,3,gated=True,score_strength=choice[1],weight=cfg['dc']['learned'])[c.crop]))
   print(g,i,flush=True)
 with (a.out/'selected.csv').open('w') as f:
  wr=csv.DictWriter(f,rows[0].keys());wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
