"""Train and evaluate a compact residual U-Net with the matched CG schedule."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import cases_mri, load_recon, metrics
from learned import channels, loss_for
from reconstruct import Recon


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU(),
    )


class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = block(3, 16)
        self.enc2 = block(16, 24)
        self.bottom = block(24, 32)
        self.dec2 = block(32 + 24, 24)
        self.dec1 = block(24 + 16, 16)
        self.exit = nn.Conv2d(16, 2, 3, padding=1)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.exit.bias)

    def forward(self, image, support):
        first = self.enc1(torch.cat((image, support), dim=1))
        second = self.enc2(F.avg_pool2d(first, 2))
        center = self.bottom(F.avg_pool2d(second, 2))
        upper = F.interpolate(center, size=second.shape[-2:], mode='bilinear', align_corners=False)
        decoded = self.dec2(torch.cat((upper, second), dim=1))
        upper = F.interpolate(decoded, size=first.shape[-2:], mode='bilinear', align_corners=False)
        return self.exit(self.dec1(torch.cat((upper, first), dim=1)))


def train(model, pairs):
    data = np.load(pairs)
    inputs = channels(torch.from_numpy(data['input']))
    targets = channels(torch.from_numpy(data['target']))
    supports = torch.from_numpy(data['support'][:, None])
    rng = torch.Generator().manual_seed(2319)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 1600, eta_min=.00012)
    for step in range(1600):
        ids = torch.randint(len(inputs), (6,), generator=rng)
        tensors = inputs[ids], targets[ids], supports[ids]
        if step % 2:
            tensors = tuple(t.flip((-1,)) for t in tensors)
        if step % 4 >= 2:
            tensors = tuple(t.flip((-2,)) for t in tensors)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for('initializer', model, *tensors, rng)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        scheduler.step()
        if (step+1) % 200 == 0:
            print('step', step+1, float(loss.detach()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ('pairs', 'test', 'weights', 'settings', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(8310)
    args.output.mkdir(parents=True, exist_ok=True)
    model = ResidualUNet()
    print('parameters', sum(p.numel() for p in model.parameters()), flush=True)
    train(model, args.pairs)
    torch.save(model.state_dict(), args.output/'unet.pt')
    conf = json.loads(args.settings.read_text())['measured']
    base = load_recon(args.weights)
    recon = Recon(model.eval(), base.score)
    rows = []
    for factor in (4, 8):
        for group, index, case, reference in cases_mri(args.test, f'R{factor}', factor):
            if not rows:
                seed = recon.initial(case, 'learned', conf['tv'])
                recon.refine(case, seed, 3, gated=False, score=False, weight=conf['dc']['learned'])
            start = time.perf_counter()
            seed = recon.initial(case, 'learned', conf['tv'])
            image = recon.refine(case, seed, 3, gated=False, score=False, weight=conf['dc']['learned'])
            rows.append(dict(group=group,index=index,method='Residual U-Net + CG',
                             latency=time.perf_counter()-start,**metrics(case,image,reference)))
            print(group,index,flush=True)
    with (args.output/'unet.csv').open('w') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
