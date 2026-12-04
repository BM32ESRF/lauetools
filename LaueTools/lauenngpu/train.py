# -*- coding: utf-8 -*-
"""
Training of LaueNN-GPU on a dataset of LaueTools.hklclassifier.simulation (the one of the 2D CNN)

Command line::

    python -m LaueTools.lauenngpu.train --arch dense --data Zr_train.h5 --val Zr_val.h5 --out Zr_dense.lauenngpu.pt

The angular distances (rho, n_nb), labels of the dataset are held on the GPU; the histograms are computed per batch,
with the augmentation of the 2D CNN training (angular jitter 0.03 deg, random removal of up to 15 % of the neighbours).
Recipes: 'dense' as LaueNN (Adam lr 1e-3, L2 1e-5, cross entropy with class weights); 'cnn1d' as the 2D CNN (AdamW
lr 2e-3, weight decay 0.05, one-cycle, label smoothing 0.05, class weights)
"""
import argparse
import json
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from LaueTools.hklclassifier.symmetry import HKLFamilies
from .features import FeatureConfig, histograms
from .models import LaueNNConv1D, LaueNNDense

RECIPES = {'dense': dict(opt='adam', lr=1e-3, weight_decay=1e-5, label_smoothing=0., schedule=None),
           'cnn1d': dict(opt='adamw', lr=2e-3, weight_decay=0.05, label_smoothing=0.05, schedule='onecycle')}


class RhoSamples:
    def __init__(self, filename: str, device, max_samples: Optional[int] = None):
        import h5py
        with h5py.File(filename, 'r') as f:
            self.families = HKLFamilies.from_dict(json.loads(f.attrs['families']))
            self.ncfg = json.loads(f.attrs['neighbourhood'])
            self.meta = {k: json.loads(f.attrs[k]) for k in ('simulation', 'geometry') if k in f.attrs}
            n = len(f['label']) if max_samples is None else min(max_samples, len(f['label']))
            self.rho = torch.from_numpy(f['rho'][:n]).to(device)                       # float16
            self.n_nb = torch.from_numpy(f['n_nb'][:n].astype(np.int64)).to(device)
            self.label = torch.from_numpy(f['label'][:n].astype(np.int64)).to(device)
        self.n = n

    def batch(self, idx, cfg: FeatureConfig, augment: bool = False):
        rho = self.rho[idx].float()
        K = rho.shape[1]
        valid = torch.arange(K, device=rho.device)[None, :] < self.n_nb[idx][:, None]
        if augment:
            rho = (rho + 0.03 * torch.randn_like(rho)).clamp(min=0)
            drop = torch.rand(len(idx), 1, device=rho.device) * 0.15
            valid = valid & (torch.rand_like(rho) >= drop)
        return histograms(rho, valid, cfg), self.label[idx]


@torch.no_grad()
def evaluate(model, data: RhoSamples, cfg, batch_size=8192, max_samples=200000):
    model.eval()
    n = min(data.n, max_samples)
    top1 = top5 = hkl_ok = n_hkl = 0
    other = data.families.other
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(n, s + batch_size), device=data.rho.device)
        x, y = data.batch(idx, cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            out = model(x)
        t5 = out.float().topk(5, -1).indices
        top1 += (t5[:, 0] == y).sum().item()
        top5 += (t5 == y[:, None]).any(1).sum().item()
        h = y != other
        hkl_ok += (t5[h, 0] == y[h]).sum().item()
        n_hkl += int(h.sum())
    model.train()
    return {'top1': top1 / n, 'top5': top5 / n, 'top1_hkl': hkl_ok / max(n_hkl, 1)}


def class_weights(labels, n_out, power=0.5, cap=10.):
    cnt = torch.bincount(labels, minlength=n_out).float().clamp(min=1)
    w = (cnt.mean() / cnt) ** power
    return (w / w.mean()).clamp(max=cap)


def train(arch: str, data_file: str, out: str, val_file: str, epochs: int = 6, batch_size: int = 1024,
          device: Optional[str] = None, max_samples: Optional[int] = None, seed: int = 0, verbose: int = 1):
    torch.manual_seed(seed)
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    t0 = time.time()
    data, val = RhoSamples(data_file, dev, max_samples), RhoSamples(val_file, dev)
    fam = data.families
    cfg = FeatureConfig(rho_max=float(data.ncfg['rho_max']), k_max=int(data.ncfg['k_max']),
                        rho_min=float(data.ncfg['rho_min']))
    n_out = fam.n_classes + 1
    model = (LaueNNDense(cfg.n_bins, n_out) if arch == 'dense' else LaueNNConv1D(cfg.n_bins, n_out)).to(dev)
    rec = RECIPES[arch]
    nparam = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f'{arch}: {data.n} samples, {n_out} classes (with other), {cfg.n_bins} bins, '
              f'{nparam / 1e6:.2f} M parameters, data loaded in {time.time() - t0:.0f} s', flush=True)
    cw = class_weights(data.label, n_out)
    Opt = torch.optim.Adam if rec['opt'] == 'adam' else torch.optim.AdamW
    opt = Opt(model.parameters(), lr=rec['lr'], weight_decay=rec['weight_decay'])
    steps = data.n // batch_size
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, rec['lr'], total_steps=epochs * steps, pct_start=0.1)
             if rec['schedule'] == 'onecycle' else None)
    history = []
    for ep in range(epochs):
        t1, tot = time.time(), 0.
        perm = torch.randperm(data.n, device=dev)
        for it in range(steps):
            x, y = data.batch(perm[it * batch_size:(it + 1) * batch_size], cfg, augment=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, weight=cw, label_smoothing=rec['label_smoothing'])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            if sched:
                sched.step()
            tot += loss.item()
        m = evaluate(model, val, cfg)
        history.append({'epoch': ep + 1, 'time': time.time() - t1, 'loss': tot / steps, **m})
        if verbose:
            print(f"epoch {ep + 1}: loss {tot / steps:.3f}  val top-1 {m['top1']:.4f}  top-5 {m['top5']:.4f}  top-1 hkl spots {m['top1_hkl']:.4f}  "
                  f"{time.time() - t1:.0f} s", flush=True)
        torch.save({'state_dict': model.state_dict(), 'hparams': model.hparams, 'features': cfg.to_dict(),
                    'families': fam.to_dict(), 'meta': data.meta, 'history': history, 'n_parameters': nparam,
                    'training_data': str(data_file)}, out)
    return model, history


def main(argv=None):
    p = argparse.ArgumentParser(description='train LaueNN-GPU (dense or cnn1d) on a hklclassifier dataset')
    p.add_argument('--arch', choices=('dense', 'cnn1d'), required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--val', required=True)
    p.add_argument('--out', required=True, help='model file <name>.lauenngpu.pt (written after each epoch)')
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--max-samples', type=int, default=None)
    a = p.parse_args(argv)
    train(a.arch, a.data, a.out, a.val, a.epochs, a.batch, max_samples=a.max_samples)


if __name__ == '__main__':
    main()
