# -*- coding: utf-8 -*-
"""
Training of the hkl neighbourhood classifier (pytorch)

Command line::

    python -m LaueTools.hklclassifier.train --data Ti_train.h5 --val Ti_val.h5 --out Ti_hklnet.pt --epochs 15

The whole dataset is loaded in memory (on the GPU if it fits: ~0.7 kB / sample) and batches are augmented on the
fly on the device: random rotation around the spot direction (circular shift of phi, psi and of the mask), random
removal of neighbours, angular jitter.
"""
import argparse
import json
import math
import time
from typing import Optional

import numpy as np
import torch

from .model import PolarHKLNet, build_input, losses, psi_from_logits
from .symmetry import HKLFamilies


def unpackbits(x: torch.Tensor, n: int) -> torch.Tensor:
    """torch equivalent of np.unpackbits(x, axis=-1)[..., :n] (uint8 -> bool)"""
    shifts = torch.arange(7, -1, -1, device=x.device, dtype=torch.uint8)
    bits = (x[..., None] >> shifts) & 1
    return bits.reshape(*x.shape[:-1], -1)[..., :n].bool()


class H5Samples:
    """samples of an HDF5 file written by simulation.generate_dataset(), held in memory on `device`"""

    def __init__(self, filename: str, device='cpu', max_samples: Optional[int] = None):
        import h5py
        with h5py.File(filename, 'r') as f:
            self.families = HKLFamilies.from_dict(json.loads(f.attrs['families']))
            self.cfg = json.loads(f.attrs['neighbourhood'])
            self.meta = {k: json.loads(f.attrs[k]) for k in ('simulation', 'geometry') if k in f.attrs}
            n = len(f['label']) if max_samples is None else min(max_samples, len(f['label']))
            arrays = {k: f[k][:n] for k in ('rho', 'phi', 'n_nb', 'same', 'mask', 'cond', 'label', 'psi')}
        self.n = n
        conv = {'rho': torch.float16, 'phi': torch.float16, 'n_nb': torch.int16, 'same': torch.uint8,
                'mask': torch.uint8, 'cond': torch.float32, 'label': torch.int64, 'psi': torch.float32}
        self.t = {k: torch.from_numpy(np.ascontiguousarray(a)).to(conv[k]).to(device) for k, a in arrays.items()}
        nf = np.concatenate((self.families.n_fold, [0]))
        self.n_fold = torch.from_numpy(nf).to(device)
        self.device = device

    def batch(self, idx: torch.Tensor, device, augment: bool = False, rng: Optional[torch.Generator] = None):
        idx = idx.to(self.device)
        g = {k: v[idx].to(device, non_blocking=True) for k, v in self.t.items()}
        cfg = self.cfg
        B, K = g['rho'].shape
        rho, phi = g['rho'].float(), g['phi'].float()
        valid = torch.arange(K, device=device)[None, :] < g['n_nb'][:, None].long()
        same = unpackbits(g['same'], K)
        mask = unpackbits(g['mask'], cfg['n_rho'] * cfg['n_phi']).view(B, cfg['n_rho'], cfg['n_phi'])
        psi = g['psi'].clone()
        if augment:
            dphi = 360. / cfg['n_phi']
            shift = torch.randint(0, cfg['n_phi'], (B,), device=device)
            phi = torch.remainder(phi + shift[:, None] * dphi + 0.03 * torch.randn_like(phi), 360.)
            rho = (rho + 0.03 * torch.randn_like(rho)).clamp(min=0)
            psi = torch.remainder(psi + shift * dphi, 360.)
            ar = torch.arange(cfg['n_phi'], device=device)
            src = torch.remainder(ar[None, :] - shift[:, None], cfg['n_phi'])            # roll by shift
            mask = mask.gather(2, src[:, None, :].expand(B, cfg['n_rho'], -1))
            drop = torch.rand(B, 1, device=device) * 0.15
            valid = valid & (torch.rand(B, K, device=device) >= drop)
        x = build_input(rho, phi, valid, mask, cfg)
        label = g['label']
        return {'x': x, 'cond': g['cond'], 'rho': rho, 'phi': phi, 'valid': valid, 'same': same,
                'label': label, 'psi': psi, 'n_fold': self.n_fold[label]}


def class_weights(labels: torch.Tensor, n_out: int, power: float = 0.5, cap: float = 10.) -> torch.Tensor:
    cnt = torch.bincount(labels.cpu(), minlength=n_out).float().clamp(min=1)
    w = (cnt.mean() / cnt) ** power
    return (w / w.mean()).clamp(max=cap)


@torch.no_grad()
def evaluate(model, data: H5Samples, device, batch_size=4096, max_samples=200000):
    model.eval()
    n = min(data.n, max_samples)
    stats = {'n': 0, 'top1': 0., 'top5': 0., 'psi_ok': 0., 'n_psi': 0, 'memb_ok': 0., 'n_memb': 0}
    n_phi = data.cfg['n_phi']
    for s in range(0, n, batch_size):
        b = data.batch(torch.arange(s, min(n, s + batch_size)), device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            cls, psi_l, memb = model(b['x'], b['cond'], b['rho'], b['phi'])
        top5 = cls.float().topk(5, -1).indices
        stats['top1'] += (top5[:, 0] == b['label']).sum().item()
        stats['top5'] += (top5 == b['label'][:, None]).any(1).sum().item()
        stats['n'] += len(b['label'])
        ok = torch.isfinite(b['psi'])
        if ok.any():
            pdeg, _ = psi_from_logits(psi_l[ok], 1)
            per = 360. / b['n_fold'][ok].clamp(min=1).float()
            d = torch.remainder(pdeg[:, 0] - b['psi'][ok], per)
            d = torch.minimum(d, per - d)
            stats['psi_ok'] += (d < 360. / n_phi).sum().item()
            stats['n_psi'] += int(ok.sum())
        v = b['valid']
        stats['memb_ok'] += ((memb.float() > 0) == b['same'])[v].sum().item()
        stats['n_memb'] += int(v.sum())
    model.train()
    return {'top1': stats['top1'] / stats['n'], 'top5': stats['top5'] / stats['n'],
            'psi_acc': stats['psi_ok'] / max(1, stats['n_psi']), 'memb_acc': stats['memb_ok'] / max(1, stats['n_memb'])}


def save_checkpoint(filename, model: PolarHKLNet, families: HKLFamilies, meta: dict, history: list):
    torch.save({'state_dict': model.state_dict(), 'hparams': model.hparams, 'cfg': model.cfg,
                'families': families.to_dict(), 'meta': meta, 'history': history}, filename)


def train(data_file: str, out: str, val_file: Optional[str] = None, epochs: int = 15, batch_size: int = 1024,
          lr: float = 2e-3, weight_decay: float = 0.05, device: Optional[str] = None, val_fraction: float = 0.03,
          widths=(32, 64, 128, 192), data_on_device: Optional[bool] = None, compile_model: bool = False,
          max_samples: Optional[int] = None, seed: int = 0, verbose: int = 1):
    torch.manual_seed(seed)
    dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if data_on_device is None:
        data_on_device = dev.type == 'cuda'
    store = dev if data_on_device else 'cpu'
    t0 = time.time()
    data = H5Samples(data_file, store, max_samples)
    fam = data.families
    if val_file:
        val = H5Samples(val_file, store)
        train_idx = torch.randperm(data.n)
    else:
        perm = torch.randperm(data.n)
        n_val = int(val_fraction * data.n)
        val, train_idx = data, perm[n_val:]
        val_idx = perm[:n_val]
    if verbose:
        print(f'{data.n} samples, {fam.n_classes} classes + other, loaded in {time.time() - t0:.0f} s on {store}; '
              f'training on {dev}', flush=True)

    model = PolarHKLNet(fam.n_classes + 1, data.cfg, widths).to(dev)
    if verbose:
        print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters', flush=True)
    fwd = torch.compile(model) if compile_model else model
    cw = class_weights(data.t['label'][train_idx.to(data.device)], fam.n_classes + 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = len(train_idx) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    history = []
    meta = dict(data.meta)

    def run_eval():
        if val_file:
            return evaluate(model, val, dev)
        sub = H5Subset(data, val_idx)
        return evaluate(model, sub, dev)

    for ep in range(epochs):
        perm = train_idx[torch.randperm(len(train_idx))]
        t1, agg = time.time(), {}
        for it in range(steps_per_epoch):
            b = data.batch(perm[it * batch_size:(it + 1) * batch_size], dev, augment=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                out_ = fwd(b['x'], b['cond'], b['rho'], b['phi'])
            loss, parts = losses(out_, b['label'], b['psi'], b['n_fold'], b['same'], b['valid'],
                                 data.cfg['n_phi'], class_weights=cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.) + v
            if verbose and (it + 1) % 250 == 0:
                el = time.time() - t1
                rate = (it + 1) * batch_size / el
                remaining = ((steps_per_epoch - it - 1) + (epochs - ep - 1) * steps_per_epoch) * batch_size / rate
                print(f'  epoch {ep + 1} step {it + 1}/{steps_per_epoch}  loss {loss.item():.3f}  '
                      f'{rate:.0f} samples/s  ETA {time.strftime("%H:%M", time.localtime(time.time() + remaining))} '
                      f'({remaining / 60:.0f} min, without validation)', flush=True)
        metrics = run_eval()
        rec = {'epoch': ep + 1, 'time': time.time() - t1, **{f'loss_{k}': v / max(1, steps_per_epoch) for k, v in agg.items()},
               **metrics}
        history.append(rec)
        if verbose:
            print(' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in rec.items()), flush=True)
        save_checkpoint(out, model, fam, meta, history)
    return model, history


class H5Subset:
    """view of a subset of H5Samples (validation split)"""

    def __init__(self, data: H5Samples, idx: torch.Tensor):
        self.data, self.idx, self.n, self.cfg = data, idx, len(idx), data.cfg

    def batch(self, local_idx, device, augment=False):
        return self.data.batch(self.idx[local_idx], device, augment)


def main(argv=None):
    p = argparse.ArgumentParser(description='train the hkl neighbourhood classifier')
    p.add_argument('--data', required=True)
    p.add_argument('--val', default=None)
    p.add_argument('--out', required=True, help='checkpoint .pt (written after each epoch)')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--device', default=None)
    p.add_argument('--widths', type=int, nargs=4, default=[32, 64, 128, 192])
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--data-on-cpu', action='store_true')
    a = p.parse_args(argv)
    train(a.data, a.out, a.val, a.epochs, a.batch, a.lr, device=a.device, widths=tuple(a.widths),
          data_on_device=False if a.data_on_cpu else None, compile_model=a.compile, max_samples=a.max_samples)


if __name__ == '__main__':
    main()
