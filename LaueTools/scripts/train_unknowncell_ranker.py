# -*- coding: utf-8 -*-
"""
Training of the ranking of the spots of LaueTools.unknowncell (probability of a spot to have Miller indices <= 2), on
patterns simulated with lauecore (random cells, crude intensities, no detector gaps): network 'random cells' of UC.RANKERS.
Needs torch. Writes LaueTools/unknowncell_ranker.npz

usage: python -m LaueTools.scripts.train_unknowncell_ranker [nb of patterns] [nb of processes]
"""
import multiprocessing as mp
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from LaueTools import unknowncell as UC

CLASSES = ['cP', 'cI', 'cF', 'dia', 'tP', 'hP', 'oP', 'mP', 'aP']
EXT = {'cI': 'bcc', 'cF': 'fcc', 'dia': 'dia'}
DET = None


def _init():
    global DET
    DET = UC.DetectorMap(**UC.EIGER4M, gaps=None)
    UC.set_num_threads(1)


def random_cell(c, rng):
    while True:
        a, b, d = rng.uniform(3, 8, 3)
        al, be, ga = rng.uniform(80, 130, 3)
        lat = {'c': [a, a, a, 90, 90, 90], 'd': [a, a, a, 90, 90, 90], 't': [a, a, d, 90, 90, 90],
               'h': [a, a, d, 90, 90, 120], 'o': [a, b, d, 90, 90, 90], 'm': [a, b, d, 90, be, 90],
               'a': [a, b, d, al, be, ga]}[c[0]]
        cs = np.cos(np.radians(lat[3:]))
        if 1 - cs @ cs + 2 * cs.prod() > .1:
            return lat


def pattern(seed, c, emax, kw):
    rng = np.random.default_rng(seed)
    lat = random_cell(c, rng)
    R = Rotation.random(random_state=int(rng.integers(1e9))).as_matrix()
    return UC.simulate(lat, R, DET, emax=emax, extinction=EXT.get(c, 'no'), protect_important=False, rng=rng,
                       intensity_model=None, **kw)


def task(k):
    rng = np.random.default_rng(10 ** 8 + k)
    kw = [dict(), dict(nb_strongest=150, missing=.2, nb_false=10), dict(nb_strongest=70, missing=.3, nb_false=15),
          dict(nb_strongest=int(rng.integers(80, 400)), missing=rng.uniform(0, .3), nb_false=int(rng.integers(0, 30)))][k % 4]
    d = pattern(2 * 10 ** 8 + k, CLASSES[k % 9], rng.uniform(15, UC.EMAX_LIMIT), dict(noise=.3, **kw))
    if len(d['q']) < 15:
        return None
    lines, neigh, border = UC.spot_features(d['q'], DET)
    h = np.abs(d['hkl'][:len(lines)]).max(1)
    return np.hstack([lines, neigh, border[:, None], ((h >= 1) & (h <= 2))[:, None], np.full((len(lines), 1), k)])


def train(X, y, seed=0, nb_epochs=25):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    mean, std = X.mean(0), X.std(0) + 1e-6
    x = torch.tensor(np.clip((X - mean) / std, -6, 6), dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 32), torch.nn.ReLU(),
                              torch.nn.Linear(32, 1))
    op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, nb_epochs)
    for _ in range(nb_epochs):
        p = torch.randperm(len(x))
        for i in range(0, len(p), 1024):
            b = p[i:i + 1024]
            op.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(x[b])[:, 0], t[b]).backward()
            op.step()
        sch.step()
    out = {'mean': mean, 'std': std}
    for i, l in enumerate([net[0], net[2], net[4]]):
        out['w%d' % i], out['b%d' % i] = l.weight.detach().numpy().T, l.bias.detach().numpy()
    return out


def main():
    nb, nproc = int(sys.argv[1]), int(sys.argv[2])
    with mp.get_context('spawn').Pool(nproc, initializer=_init) as pool:   # spawn: numba threads are not fork-safe
        D = np.concatenate([r for r in pool.imap_unordered(task, range(nb), chunksize=10) if r is not None])
    nl = UC.NB_LINE_FEATURES
    X, border, y, k = D[:, :-3], D[:, -3], D[:, -2], D[:, -1]
    test = (k // 36) % 8 == 0
    full = border >= UC.NEIGHBOURHOOD
    w = {}
    for name, cols, sel in (('lines', slice(0, nl), np.ones(len(X), bool)), ('both', slice(None), full)):
        w.update({name + '_' + key: v.astype(np.float32) for key, v in train(X[sel & ~test][:, cols], y[sel & ~test]).items()})
    np.savez(UC.RANKERS['random cells'], **w)
    print('%d spots, %.3f low' % (len(y), y.mean()))
    for name, cols in (('lines', slice(0, nl)), ('both', slice(None))):
        s, t = UC._mlp(name, X[test & full][:, cols], 'random cells'), y[test & full].astype(bool)
        r = np.argsort(np.argsort(s))
        n1 = t.sum()
        print(name, 'AUC (spots far from the border) %.3f' % ((r[t].sum() - n1 * (n1 - 1) / 2) / n1 / (~t).sum()))


if __name__ == '__main__':
    main()
