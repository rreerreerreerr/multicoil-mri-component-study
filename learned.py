"""PyTorch artifact and noise predictors for PI-DiffNet."""
import torch
from torch import nn
from torch.nn import functional as F

class ResidualCNN(nn.Module):
    def __init__(self,condition_channels, width=24):
        super().__init__()
        self.entry=nn.Conv2d(2+condition_channels,width,3,padding=1)
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.Conv2d(width,width,3,dilation=dilation,padding=dilation),
            nn.SiLU(),nn.Conv2d(width,width,3,padding=1)) for dilation in (1,2,3))
        self.exit=nn.Conv2d(width,2,3,padding=1)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.exit.bias)

    def forward(self,image,condition):
        x=F.silu(self.entry(torch.cat((image,condition),dim=1)))
        for block in self.blocks:
            x=x+.2*block(x)
        return self.exit(x)

def channels(z):
    return torch.view_as_real(z).movedim(-1,-3).contiguous()

def complex_image(x):
    return torch.view_as_complex(x.movedim(-3,-1).contiguous())

def noise_condition(sigma,image):
    return (sigma.log()+3).expand(image.shape[0],1,*image.shape[-2:])

def loss_for(mode,model,x,target,support,rg):
    if mode=='initializer':
        pred=x+model(x,support)
        delta=pred-target
        return (delta.square().mean()+
                .15*(torch.diff(delta,dim=-1).square().mean()+torch.diff(delta,dim=-2).square().mean()))
    scale=(.008*(.18/.008)**torch.rand((len(x),1,1,1),device=x.device,generator=rg))
    eps=torch.randn(target.shape,device=x.device,generator=rg)
    estimate=model(target+scale*eps,noise_condition(scale,target))
    return (eps-estimate).square().mean()
