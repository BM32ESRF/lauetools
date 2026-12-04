# -*- coding: utf-8 -*-
"""
Inference with a trained hkl neighbourhood classifier: hkl class + in-plane angle of every spot, orientation
candidates, multi-grain indexing by voting, matching and refinement of the orientations.

Typical use::

    from LaueTools.hklclassifier.infer import HKLClassifier
    clf = HKLClassifier.load('Zr_hklnet.pt', geometry=DetectorGeometry(calib=[100, 1076, 1178, 0.4, 0.4],
                                                                       ccdlabel='EIGER_4MCdTe'))   # cuda if available
    pred = clf.predict(tth, chi, emin=5, emax=23)                 # per spot: top-k classes, psi peaks, ...
    grains = clf.index_pattern(tth, chi, emin=5, emax=23)         # list of dict: 'U', 'matched', 'hkl', ...

U follows the LaueTools convention q_lab ∝ U B0 hkl (UBmatrix of CrystalParameters.Prepare_Grain). It is a pure
rotation (no strain): refine it with the usual LaueTools tools (indexrefine, FitOrient) for strain.
"""
from typing import List, Optional, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .model import PolarHKLNet, build_input, psi_from_logits
from .neighbourhood import (DetectorGeometry, NeighbourhoodConfig, encode_pattern, extract_neighbours_torch,
                            select_queries, twchi_to_qunit)
from .simulation import simulate_grain, spot_intensity
from .symmetry import HKLFamilies

DEG = np.pi / 180.


def _cpu_has_bf16() -> bool:
    try:
        with open('/proc/cpuinfo') as f:
            flags = f.read(100000)
        return 'amx_bf16' in flags or 'avx512_bf16' in flags
    except OSError:
        return False


class HKLClassifier:
    def __init__(self, model: PolarHKLNet, families: HKLFamilies, geometry: DetectorGeometry, device):
        self.model = model.eval()
        self.families = families
        self.geometry = geometry
        self.device = device
        # bf16 autocast: on GPU, and on CPU with native bf16 (Intel AMX / AVX512-BF16), where it is ~x3 faster
        self.bf16 = device.type == 'cuda' or (device.type == 'cpu' and _cpu_has_bf16())
        c = model.cfg
        self.ncfg = NeighbourhoodConfig(rho_max=c['rho_max'], n_rho=c['n_rho'], n_phi=c['n_phi'],
                                        k_max=c['k_max'], rho_min=c.get('rho_min', 0.05),
                                        min_visible=c.get('min_visible', 0.9))

    @classmethod
    def load(cls, filename: str, device: Optional[str] = None, geometry: Optional[DetectorGeometry] = None):
        """load a checkpoint of train.py

        :param geometry: detector geometry of the data to analyse, e.g.
            DetectorGeometry(calib=[100, 1076, 1178, 0.4, 0.4], ccdlabel='EIGER_4MCdTe'). Default: nominal training one
        """
        dev = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ck = torch.load(filename, map_location=dev, weights_only=False)
        hp = ck['hparams']
        model = PolarHKLNet(hp['n_out'], ck['cfg'], hp['widths'], hp['n_cond'], hp['hidden']).to(dev)
        model.load_state_dict(ck['state_dict'])
        fam = HKLFamilies.from_dict(ck['families'])
        if geometry is None:
            geometry = DetectorGeometry.from_dict(ck['meta']['geometry'])
        return cls(model, fam, geometry, dev)

    # ------------------------------------------------------------------ per spot prediction
    @torch.no_grad()
    def predict(self, tth: Sequence[float], chi: Sequence[float], emin: float = 5., emax: float = 23.,
                top_k: int = 5, n_psi_peaks: int = 2, batch_size: int = 4096,
                min_visible: Optional[float] = None, fast: bool = True, with_same: bool = True,
                intensity: Optional[Sequence[float]] = None, max_queries: Optional[int] = None) -> dict:
        """hkl class probabilities and psi of the spots of a pattern (2theta, chi in deg, analysed geometry)

        Only spots whose neighbourhood disk is (almost) fully on the detector are queried
        (fraction >= min_visible, default: the one of the model config); the others are still used as neighbours.
        fast: neighbour search with torch on the device and tabulated visibility masks
        (DetectorGeometry.mask_table(), built at the first call: a few s); False: exact numpy encoding.
        with_same: also return the neighbour membership probabilities 'same' (not needed for spots set A)
        max_queries: query at most this number of spots (the most intense ones if `intensity` is given, else the
        first ones); all spots remain neighbours. Time is ~ proportional to the number of queried spots

        :return: dict of arrays over ALL N spots: 'queried' (N,) bool,
                 'cls' (N, top_k) class indices (families.other = 'other', also for not queried spots),
                 'p_cls' (N, top_k) (0 for not queried spots), 'hkl' (N, top_k, 3) canonical hkl (0 0 0 for other),
                 'psi' (N, n_psi_peaks) deg, 'p_psi' (N, n_psi_peaks), 'same' (N, K) membership probability of
                 the neighbours 'nb_idx' (N, K), 'enc' (sparse encoding of the queried spots), 'q' (N, 3)
        """
        tth, chi = np.asarray(tth, float), np.asarray(chi, float)
        N = len(tth)
        ncfg = self.ncfg if min_visible is None else NeighbourhoodConfig(**{**self.ncfg.to_dict(), 'min_visible': min_visible})
        qidx = select_queries(tth, chi, ncfg, self.geometry, use_table=fast)
        if max_queries is not None and len(qidx) > max_queries:
            if intensity is not None:
                qidx = np.sort(qidx[np.argsort(-np.asarray(intensity, float)[qidx], kind='stable')[:max_queries]])
            else:
                qidx = qidx[:max_queries]
        fam = self.families
        K = ncfg.k_max
        res = {'queried': np.zeros(N, bool), 'cls': np.full((N, top_k), fam.other, np.int64),
               'p_cls': np.zeros((N, top_k)), 'psi': np.zeros((N, n_psi_peaks)), 'p_psi': np.zeros((N, n_psi_peaks)),
               'same': np.zeros((N, K), np.float32), 'nb_idx': np.full((N, K), -1, np.int64),
               'q': twchi_to_qunit(tth, chi)}
        res['queried'][qidx] = True
        res['enc'] = None
        if len(qidx):
            dev = self.device
            if fast:        # torch neighbour search on the device + tabulated visibility masks
                q = res['q']
                enc = extract_neighbours_torch(q, ncfg, qidx, dev)
                enc['mask'] = torch.from_numpy(self.geometry.lookup_masks(tth[qidx], chi[qidx], ncfg)[0]).to(dev)
                enc.update(q=q, q0=q[qidx], tth0=tth[qidx].astype(np.float32), chi0=chi[qidx].astype(np.float32))
            else:
                enc = encode_pattern(tth, chi, ncfg, self.geometry, qidx)
                for k in ('rho', 'phi', 'nb_idx', 'mask'):
                    enc[k] = torch.from_numpy(enc[k]).to(dev)
            cfg = self.model.cfg
            cond_all = torch.tensor(np.column_stack((enc['tth0'], enc['chi0'], np.full(len(qidx), emin),
                                                     np.full(len(qidx), emax))), dtype=torch.float32, device=dev)
            outs = []
            for s in range(0, len(qidx), batch_size):
                sl = slice(s, s + batch_size)
                rho, phi = enc['rho'][sl].float(), enc['phi'][sl].float()
                valid = enc['nb_idx'][sl] >= 0
                x = build_input(rho, phi, valid, enc['mask'][sl], cfg)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.bf16):
                    cls, psi_l, memb = self.model(x, cond_all[sl], rho if with_same else None, phi)
                p = torch.softmax(cls.float(), -1).topk(top_k, -1)
                pdeg, pmass = psi_from_logits(psi_l, n_psi_peaks)
                memb = torch.sigmoid(memb.float()).masked_fill(~valid, 0) if with_same else None
                outs.append((p.indices, p.values, pdeg, pmass, memb))
            cat = lambda j: torch.cat([o[j] for o in outs]).cpu().numpy()
            res['cls'][qidx], res['p_cls'][qidx] = cat(0), cat(1)
            res['psi'][qidx], res['p_psi'][qidx] = cat(2), cat(3)
            if with_same:
                res['same'][qidx] = cat(4)
            enc['nb_idx'] = enc['nb_idx'].cpu().numpy()
            res['nb_idx'][qidx] = enc['nb_idx']
            for k in ('rho', 'phi', 'mask'):
                enc[k] = enc[k].cpu().numpy()
            res['enc'] = enc
        table = np.vstack((fam.classes, np.zeros((1, 3), np.int64)))
        res['hkl'] = table[res['cls']]
        return res

    def classes_in_lut(self, nlutmax: int) -> np.ndarray:
        """(n_classes + 1,) bool: hkl classes having a symmetry equivalent among the hkl of the angular LUT of the
        classical indexing with index nlutmax (indexingAnglesLUT.build_AnglesLUT_fromlatticeparameters: all hkl with
        |h|, |k|, |l| <= nlutmax, + the hkl added around 001 for hexagonal lattices, harmonics removed)"""
        cache = self.__dict__.setdefault('_lut_classes', {})
        if nlutmax not in cache:
            from LaueTools import generaltools as GT, CrystalParameters as CP, findorient as FindO
            fam = self.families
            hkl = np.asarray(GT.threeindices_up_to(int(nlutmax)))
            lat = fam.latticeparameters
            if CP.isHexagonal(lat):
                added = (FindO.ADDED_HKLS_HEXAGONAL_covera_1p5 if lat[2] / lat[0] < 1.7
                         else FindO.ADDED_HKLS_HEXAGONAL_covera_2p5)
                hkl = np.r_[np.asarray(added), hkl]
            hkl = np.asarray(CP.FilterHarmonics_2(hkl)).astype(np.int64)
            lab, _ = fam.labels(np.r_[hkl, -hkl])
            ok = np.zeros(fam.n_classes + 1, bool)
            ok[lab] = True
            ok[fam.other] = False
            cache[nlutmax] = ok
        return cache[nlutmax]

    def best_spots(self, pred: dict, n: int = 30, min_score: float = 0.4, max_index_sum: Optional[int] = 10,
                   nlutmax: Optional[int] = None) -> np.ndarray:
        """indices of the most confident spots (top-1 score >= min_score, not 'other'), optionally of low Miller
        indices (|h|+|k|+|l| <= max_index_sum of the predicted canonical hkl), sorted by decreasing score.
        Use them e.g. as spots set A of the classical indexing, then with nlutmax = the LUT index of the indexing
        (3 or 4): the spots of hkl absent from the LUT cannot be recognised and only cost time.
        Defaults from a Zr + Cr map (model v2, ~900 spots/image): score >= 0.4 and index sum <= 10 ->
        ~23 spots/image with 98.7 % right hkl class (the softmax scores of models trained on dense patterns are
        low: 0.4 is already reliable)"""
        score = pred['p_cls'][:, 0].copy()
        ok = (pred['cls'][:, 0] != self.families.other) & (score >= min_score)
        if max_index_sum is not None:
            ok &= np.abs(pred['hkl'][:, 0]).sum(1) <= max_index_sum
        if nlutmax is not None:     # only hkl that the angular LUT of the classical indexing can recognise
            ok &= self.classes_in_lut(nlutmax)[pred['cls'][:, 0]]
        idx = np.where(ok)[0]
        return idx[np.argsort(-score[idx])][:n]

    def spots_set_A(self, tth, chi, intensity=None, emin: float = 5., emax: float = 23., n: int = 30,
                    min_score: float = 0.4, max_index_sum: Optional[int] = 10, max_queries: Optional[int] = None,
                    min_visible: Optional[float] = None, nlutmax: Optional[int] = 4) -> dict:
        """fast hkl recognition for the classical indexing: the n spots with the most confident low index hkl class
        (nlutmax: LUT index of the classical indexing, 3 or 4: only hkl present in the LUT)

        :return: dict 'index' (n,) spot indices (in the input order, i.e. .cor / .dat order), 'hkl' (n, 3)
                 canonical hkl of the predicted class, 'score' (n,), 'n_queried', 'time' (s)
        """
        import time
        t0 = time.perf_counter()
        pred = self.predict(tth, chi, emin, emax, top_k=1, n_psi_peaks=1, with_same=False, intensity=intensity,
                            max_queries=max_queries, min_visible=min_visible)
        idx = self.best_spots(pred, n, min_score, max_index_sum, nlutmax)
        return {'index': idx, 'hkl': pred['hkl'][idx, 0], 'score': pred['p_cls'][idx, 0],
                'n_queried': int(pred['queried'].sum()), 'time': time.perf_counter() - t0}

    # ------------------------------------------------------------------ orientation candidates
    def candidates(self, pred: dict, p_min: float = 0.05, max_cls: int = 3, max_psi: int = 2) -> dict:
        """orientation candidates (spot, class, psi) with score = p_class * p_psi (queried spots only)

        :return: dict 'U' (M, 3, 3), 'score' (M,), 'spot' (M,) (index in the pattern), 'cls' (M,)
        """
        fam = self.families
        enc = pred['enc']
        Us, scores, spots, clss = [], [], [], []
        if enc is not None:
            for j, i in enumerate(enc['query_idx']):
                for c, pc in zip(pred['cls'][i, :max_cls], pred['p_cls'][i, :max_cls]):
                    if c == fam.other or pc < p_min:
                        continue
                    for ps, pp in zip(pred['psi'][i, :max_psi], pred['p_psi'][i, :max_psi]):
                        if pc * pp < p_min * 0.5:
                            continue
                        Us.append(fam.orientation_from_class_psi(int(c), float(ps), enc['q0'][j], enc['e1'][j],
                                                                 enc['e2'][j]))
                        scores.append(pc * pp); spots.append(i); clss.append(c)
        if not Us:
            return {'U': np.zeros((0, 3, 3)), 'score': np.zeros(0), 'spot': np.zeros(0, int), 'cls': np.zeros(0, int)}
        return {'U': np.array(Us), 'score': np.array(scores), 'spot': np.array(spots), 'cls': np.array(clss)}

    def neighbours_in_orientation(self, cand: dict, tol_deg: float = 2.) -> List[np.ndarray]:
        """for every candidate, indices of the candidates within tol_deg (symmetry-aware misorientation), computed
        with a KD-tree on the quaternions of all symmetric equivalents U S (S in G+) and their opposites"""
        M = len(cand['score'])
        if M == 0:
            return []
        ops = self.families.ops_cart
        eq = np.einsum('mij,sjk->msik', cand['U'], ops).reshape(-1, 3, 3)
        quat = Rotation.from_matrix(eq).as_quat()
        quat = np.vstack((quat, -quat))
        owner = np.tile(np.repeat(np.arange(M), len(ops)), 2)
        tree = cKDTree(quat)
        q0 = Rotation.from_matrix(cand['U']).as_quat()
        radius = 2 * np.sin(tol_deg * DEG / 4)
        return [np.unique(owner[nb]) for nb in tree.query_ball_point(q0, radius)]

    @staticmethod
    def support(cand: dict, neighbours: List[np.ndarray], available: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """support of every candidate = own score + sum over the OTHER available spots of the best score of their
        alive candidates in the orientation neighbourhood (each spot votes once)"""
        M = len(cand['score'])
        sup = np.full(M, -1.)
        spot, score = cand['spot'], cand['score']
        for m in np.where(alive)[0]:
            nb = neighbours[m]
            nb = nb[alive[nb] & available[spot[nb]] & (spot[nb] != spot[m])]
            if len(nb):
                order = np.argsort(-score[nb])
                _, first = np.unique(spot[nb][order], return_index=True)
                sup[m] = score[m] + score[nb][order][first].sum()
            else:
                sup[m] = score[m]
        return sup

    def vote(self, cand: dict, tol_deg: float = 2.) -> np.ndarray:
        """support of every candidate (all spots available)"""
        nbrs = self.neighbours_in_orientation(cand, tol_deg)
        n_spots = int(cand['spot'].max()) + 1 if len(cand['spot']) else 0
        return self.support(cand, nbrs, np.ones(n_spots, bool), np.ones(len(cand['score']), bool))

    # ------------------------------------------------------------------ matching and refinement
    # angular tolerances of matching are angles between scattered beam directions kf (as in LaueTools: 2theta, chi),
    # i.e. about twice the angle between the corresponding q directions
    @staticmethod
    def qunit_to_kf(q: np.ndarray) -> np.ndarray:
        """unit kf (N, 3) from unit q (N, 3): q // kf - ki with ki = x and |q| = 2 sin(theta) = -2 q_x"""
        return np.array([1., 0, 0]) - 2 * q[:, :1] * q

    def match(self, U: np.ndarray, q_exp: np.ndarray, emin: float, emax: float, ang_tol: float = 0.25,
              available: Optional[np.ndarray] = None, kf_exp: Optional[np.ndarray] = None):
        """match simulated spots of orientation U with experimental spots of unit q (N, 3), within ang_tol (deg)
        between kf directions

        :return: indices of matched experimental spots, their hkl (theoretical), nb of theoretical spots
        """
        fam = self.families
        tth, chi, hkl, _, _, en = simulate_grain(fam.key_material, U, emin, emax, self.geometry,
                                                 dictmaterials=fam.material_dict(), return_energy=True)
        allowed = spot_intensity(fam.key_material, hkl, en, fam.B0, emin, emax, fam.extinction) > 0  # not extinct
        tth, chi, hkl = tth[allowed], chi[allowed], hkl[allowed]
        if len(tth) == 0:
            return np.zeros(0, int), np.zeros((0, 3), int), 0
        kf_exp = self.qunit_to_kf(q_exp) if kf_exp is None else kf_exp
        kft = self.qunit_to_kf(twchi_to_qunit(tth, chi))
        cosang = kf_exp @ kft.T
        if available is not None:
            cosang[~available] = -2
        best_t = np.argmax(cosang, axis=1)
        ok = cosang[np.arange(len(q_exp)), best_t] > np.cos(ang_tol * DEG)
        exp_idx = np.where(ok)[0]
        # one experimental spot per theoretical spot (keep the closest)
        order = np.argsort(-cosang[exp_idx, best_t[exp_idx]])
        _, first = np.unique(best_t[exp_idx][order], return_index=True)
        exp_idx = exp_idx[order][first]
        return exp_idx, hkl[best_t[exp_idx]], len(tth)

    def refine(self, U: np.ndarray, q_exp: np.ndarray, emin, emax, ang_tol=0.25,
               tol_schedule: Sequence[float] = (2., 1., 0.5), available=None):
        """matching + Kabsch fit of the orientation (rotation only) on the matched spots with decreasing matching
        tolerances (tol_schedule then ang_tol twice, deg between kf): the orientation of a single-spot candidate can
        be wrong by a few deg far from the spot (psi resolution). Returns U, matched spot indices, their hkl,
        nb of theo spots"""
        B0 = self.families.B0
        kf_exp = self.qunit_to_kf(q_exp)
        for tol in list(tol_schedule) + [ang_tol, ang_tol]:
            idx, hkl, n_theo = self.match(U, q_exp, emin, emax, tol, available, kf_exp)
            if len(idx) < 3:
                return U, np.zeros(0, int), np.zeros((0, 3), int), n_theo
            gc = (B0 @ hkl.T).T
            gc /= np.linalg.norm(gc, axis=1)[:, None]
            H = gc.T @ q_exp[idx]                      # Kabsch: q = U gc
            u, _, vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(vt.T @ u.T))
            U = vt.T @ np.diag([1, 1, d]) @ u.T
        idx, hkl, n_theo = self.match(U, q_exp, emin, emax, ang_tol, available, kf_exp)
        return U, idx, hkl, n_theo

    def chance_rate(self, q_exp: np.ndarray, emin: float, emax: float, ang_tol: float = 0.25,
                    available: Optional[np.ndarray] = None, n_random: int = 8, seed: int = 0) -> float:
        """fraction of the simulated spots of a RANDOM orientation matched by chance with the experimental spots
        (dense patterns: several 10 %), estimated with n_random random orientations refined like a candidate"""
        rates = []
        for U in Rotation.random(n_random, random_state=seed).as_matrix():
            _, idx, _, n_theo = self.refine(U, q_exp, emin, emax, ang_tol, available=available)
            rates.append(len(idx) / max(1, n_theo))
        return float(np.mean(rates))

    def _misorientations(self, U: np.ndarray, Us: np.ndarray) -> np.ndarray:
        """(M,) symmetry-aware misorientation angles (deg) between U and Us (M, 3, 3)"""
        M = np.einsum('ji,mjk->mik', U, Us)                             # U^T Us
        tr = np.einsum('mij,sji->ms', M, self.families.ops_cart)          # trace(U^T Us S)
        return np.degrees(np.arccos(np.clip((tr.max(1) - 1) / 2, -1, 1)))

    def index_pattern(self, tth, chi, emin: float = 5., emax: float = 23., max_grains: int = 10,
                      min_matched: int = 10, min_matching_rate: float = 0.2, ang_tol: float = 0.25,
                      vote_tol: float = 2., max_failures: int = 20, min_significance: float = 6.,
                      verbose: int = 0) -> List[dict]:
        """multi-grain indexing: predict, build orientation candidates, then repeatedly take the candidate with the
        highest support (recomputed on the spots not yet indexed), refine it and accept it if it matches enough spots

        Acceptance: matched >= min_matched, matching rate >= min_matching_rate, and significance
        (matched - r0 n_theo) / sqrt(r0 (1 - r0) n_theo) >= min_significance, where r0 = chance_rate() is the rate
        of random orientations (estimated once per pattern: dense patterns match many spots by chance)
        ang_tol: deg between kf directions (as LaueTools matching tolerance)

        :return: list of grains (dict 'U', 'matched' (spot indices), 'hkl', 'n_theo', 'matching_rate', 'support',
                 'significance', 'chance_rate')
        """
        tth, chi = np.asarray(tth, float), np.asarray(chi, float)
        pred = self.predict(tth, chi, emin, emax)
        cand = self.candidates(pred)
        q_exp = pred['q']
        available = np.ones(len(tth), bool)
        alive = np.ones(len(cand['score']), bool)
        nbrs = self.neighbours_in_orientation(cand, vote_tol)
        support = self.support(cand, nbrs, available, alive)
        r0 = self.chance_rate(q_exp, emin, emax, ang_tol) if min_significance else 0.
        if verbose:
            print(f'{len(tth)} spots, {pred["queried"].sum()} queried, {len(cand["score"])} candidates, '
                  f'chance matching rate {100 * r0:.1f} %')
        grains: List[dict] = []
        failures = 0
        while len(grains) < max_grains and alive.any() and failures < max_failures:
            m = int(np.argmax(np.where(alive, support, -np.inf)))
            alive[m] = False
            U, idx, hkl, n_theo = self.refine(cand['U'][m], q_exp, emin, emax, ang_tol, available=available)
            rate = len(idx) / max(1, n_theo)
            signif = (len(idx) - r0 * n_theo) / np.sqrt(max(r0 * (1 - r0) * n_theo, 1.))
            accepted = len(idx) >= min_matched and rate >= min_matching_rate and signif >= min_significance
            if verbose:
                print(f"{'ACCEPTED' if accepted else 'rejected'}: spot {cand['spot'][m]} class "
                      f"{self.families.class_name(cand['cls'][m])} support {support[m]:.2f} -> {len(idx)} matched / "
                      f"{n_theo} ({100 * rate:.0f} %, significance {signif:.1f})")
            if not accepted:
                failures += 1
                continue
            grains.append({'U': U, 'matched': idx, 'hkl': hkl, 'n_theo': n_theo, 'matching_rate': rate,
                           'support': float(support[m]), 'significance': float(signif), 'chance_rate': r0})
            available[idx] = False
            # candidates of indexed spots or of the new grain are no more needed; recompute the support
            alive &= available[cand['spot']]
            if alive.any():
                alive[alive] &= self._misorientations(U, cand['U'][alive]) >= vote_tol
            support = self.support(cand, nbrs, available, alive)
        return grains
