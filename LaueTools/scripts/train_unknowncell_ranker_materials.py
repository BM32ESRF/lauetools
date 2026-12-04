# -*- coding: utf-8 -*-
"""
Training of the network 'materials' of LaueTools.unknowncell.RANKERS (same architecture, features and target as 'random
cells': probability of a spot to have Miller indices <= 2) on the cells of dict_Materials (dict_LaueTools, materials.yaml)
simulated with the intensity model (LaueTools.spotintensity), all the rules of extinctions and the gaps of the EIGER_4MCdTe.
Needs torch.

Balance: materials() removes the entries which are not cells to be found (edges < 2.4 A, primitive cell < 8 or > 3000 A^3,
rules which are not a lattice) and the duplicates (same primitive lattice within 1.5 % and 0.7 deg, same rule). The others are
put in strata: order of the point group of the lattice x volume of the primitive cell. Each stratum is drawn with the same
probability, then each lattice of the stratum (slightly deformed), then the orientation and the quality of the pattern. In the
loss, each pattern has the same total weight whatever its nb of spots, and a weight per stratum.

Energy: emax of each pattern drawn in [20, 27] keV (network 'materials'), or fixed (networks 'materials 27 keV', 'materials 20
keV'). Never above UC.EMAX_LIMIT (27 keV, max. energy of the BM32 beam).

usage: python -m LaueTools.scripts.train_unknowncell_ranker_materials simulate FILE.npz [nb of patterns] [nb of processes] [emax]
       python -m LaueTools.scripts.train_unknowncell_ranker_materials train FILE.npz [name of the network in UC.RANKERS]
"""
import multiprocessing as mp
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from LaueTools import spotintensity as SI
from LaueTools import unknowncell as UC
from LaueTools.CrystalParameters import calc_B_RR
from LaueTools.scripts import train_unknowncell_ranker as TR

DET, MATERIALS, EMAX = None, None, None    # EMAX: None (drawn in [20, 27] keV) or fixed, keV
SYMMETRIES = ('low (2, 4: tri-, monoclinic)', 'medium (8, 12: ortho., rhombo.)', 'high (16 to 48: tetra., hexa., cubic)')
VOLUMES = (8., 40., 150., 500., 3000.)      # A^3, primitive cell: limits of the 4 classes


def materials():
    """list of dict: name, lattice, extinction, V (primitive cell), symmetry (0 to 2), volume (0 to 3), without duplicates"""
    from LaueTools import dict_LaueTools as DictLT
    out, keys = [], []
    for name, v in DictLT.dict_Materials.items():
        try:
            lat = [float(x) for x in v[1]]
            if UC.check_cell(lat) or min(lat[:3]) < 2.4:
                continue
            Mp = UC.primitive_reciprocal(np.asarray(calc_B_RR(lat), float), v[2])
        except (ValueError, IndexError, TypeError):
            continue
        V = 1. / abs(np.linalg.det(Mp))
        if not VOLUMES[0] <= V <= VOLUMES[-1]:
            continue
        cell = UC.conventional_cell(Mp)
        prim = np.sort(cell['primitive'][:3]), np.sort(np.abs(cell['primitive'][3:] - 90))
        if any(e == v[2] and np.abs(p[0] / prim[0] - 1).max() < .015 and np.abs(p[1] - prim[1]).max() < .7 for p, e in keys):
            continue
        keys.append((prim, v[2]))
        nsym = {'triclinic': 2, 'monoclinic': 4, 'orthorhombic': 8, 'rhombohedral': 12}.get(cell['system'], 16)
        out.append(dict(name=name, lattice=lat, extinction=v[2], V=V, system=cell['system'],
                        symmetry=0 if nsym <= 4 else 1 if nsym <= 12 else 2, volume=int(np.searchsorted(VOLUMES, V) - 1)))
    return out


def strata(mats):
    """dict (symmetry, volume) -> indices of the materials"""
    out = {}
    for i, m in enumerate(mats):
        out.setdefault((m['symmetry'], m['volume']), []).append(i)
    return out


def held_out(mats):
    """boolean: one material out of 4 of each stratum, never used for the training of the tests"""
    out = np.zeros(len(mats), bool)
    for ii in strata(mats).values():
        ii = np.random.default_rng(5).permutation(ii)
        out[ii[:len(ii) // 4]] = True
    return out


def pattern(mat, rng, detector, emax=None):
    """pattern of a material: random orientation, small deformation, quality of the pattern; emax keV (None: drawn)"""
    eps = rng.normal(0, 0.003, 6)
    lat = np.array(mat['lattice']) * np.r_[(1 + eps[:3]) * rng.uniform(.98, 1.02), np.ones(3)]
    model = dict(element=SI.ELEMENTS[rng.integers(len(SI.ELEMENTS))], depths=(0., float(np.exp(rng.uniform(0, np.log(30))))),
                 limit=float(np.exp(rng.uniform(np.log(5e-4), np.log(2e-2)))), seed=int(rng.integers(1e6)))
    R = Rotation.random(random_state=int(rng.integers(1e9))).as_matrix()
    e = rng.uniform(20, UC.EMAX_LIMIT)          # drawn even when fixed: same patterns otherwise
    return UC.simulate(lat, R, detector, emax=e if emax is None else min(float(emax), UC.EMAX_LIMIT), extinction=mat['extinction'], noise=rng.uniform(.1, .6),
                       missing=rng.choice([0., rng.uniform(0, .2)]), nb_false=int(rng.choice([0, rng.integers(0, 30)])),
                       protect_important=False, rng=rng, intensity_model=model)


def _init(emax=None):
    global DET, MATERIALS, EMAX
    EMAX = emax
    DET = UC.DetectorMap(**UC.EIGER4M)
    UC.set_num_threads(1)
    MATERIALS = materials()


def task(k):
    rng = np.random.default_rng(3 * 10 ** 8 + k)
    st = strata(MATERIALS)
    key = sorted(st)[k % len(st)]
    i = int(rng.choice(st[key]))
    d = pattern(MATERIALS[i], rng, DET, EMAX)
    if len(d['q']) < 10:
        return None
    lines, neigh, border = UC.spot_features(d['q'], DET)
    h = np.abs(d['hkl'][:len(lines)]).max(1)
    n = len(lines)
    return np.hstack([lines, neigh, border[:, None], ((h >= 1) & (h <= 2))[:, None], np.full((n, 1), k), np.full((n, 1), i)])


def train(X, y, w, seed=0, nb_epochs=25, batch=4096):
    """as TR.train(), with a weight per spot (on the GPU if there is one)"""
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    mean, std = X.mean(0), X.std(0) + 1e-6
    x = torch.tensor(np.clip((X - mean) / std, -6, 6), dtype=torch.float32, device=dev)
    t, w = (torch.tensor(v, dtype=torch.float32, device=dev) for v in (y, w / w.mean()))
    L = torch.nn.Linear
    net = torch.nn.Sequential(L(X.shape[1], 64), torch.nn.ReLU(), L(64, 32), torch.nn.ReLU(), L(32, 1)).to(dev)
    op = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, nb_epochs)
    for _ in range(nb_epochs):
        p = torch.randperm(len(x), device=dev)
        for i in range(0, len(p), batch):
            b = p[i:i + batch]
            op.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(x[b])[:, 0], t[b], weight=w[b]).backward()
            op.step()
        sch.step()
    out = {'mean': mean, 'std': std}
    for i, l in enumerate([net[0], net[2], net[4]]):
        out['w%d' % i], out['b%d' % i] = l.weight.detach().cpu().numpy().T, l.bias.detach().cpu().numpy()
    return out


def train_ranker(D, weights, filename):
    """train both networks (zone lines only; with the neighbourhood) on rows D of task() and write filename"""
    nl = UC.NB_LINE_FEATURES
    X, border, y = D[:, :-4], D[:, -4], D[:, -3]
    full = border >= UC.NEIGHBOURHOOD
    w = {}
    for name, cols, sel in (('lines', slice(0, nl), np.ones(len(X), bool)), ('both', slice(None), full)):
        w.update({name + '_' + k: v.astype(np.float32) for k, v in train(X[sel][:, cols], y[sel], weights[sel]).items()})
    np.savez(filename, **w)


def balanced_weights(D, mats, per_stratum=None):
    """weight per spot: 1 / nb of spots of the pattern x 1 / nb of patterns of the stratum x per_stratum(symmetry, volume)"""
    k, i = D[:, -2].astype(int), D[:, -1].astype(int)
    _, inv, n = np.unique(k, return_inverse=True, return_counts=True)
    s = np.array([m['symmetry'] * 10 + m['volume'] for m in mats])[i]
    nb = {v: len(np.unique(k[s == v])) for v in np.unique(s)}
    f = (lambda a, b: 1.) if per_stratum is None else per_stratum
    return np.array([f(v // 10, v % 10) / nb[v] for v in s]) / n[inv]


def main():
    mode, name = sys.argv[1:3]
    if mode == 'simulate':
        nb, nproc = int(sys.argv[3]), int(sys.argv[4])
        emax = float(sys.argv[5]) if len(sys.argv) > 5 else None
        if emax is not None and not 5 < emax <= UC.EMAX_LIMIT:
            raise ValueError('emax %s keV: must be <= %.0f keV' % (emax, UC.EMAX_LIMIT))
        with mp.get_context('spawn').Pool(nproc, initializer=_init, initargs=(emax,)) as pool:  # spawn: numba threads are not fork-safe
            D = np.concatenate([r for r in pool.imap_unordered(task, range(nb), chunksize=8) if r is not None])
        np.savez(name, D=D.astype(np.float32))
    else:
        mats = materials()
        D = np.load(name)['D'].astype(float)
        train_ranker(D, balanced_weights(D, mats), UC.RANKERS[sys.argv[3] if len(sys.argv) > 3 else 'materials'])
        print('%d spots, %d patterns, %.3f low' % (len(D), len(np.unique(D[:, -2])), D[:, -3].mean()))


if __name__ == '__main__':
    main()
