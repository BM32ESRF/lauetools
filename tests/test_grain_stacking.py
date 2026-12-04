"""tests of LaueTools/grain_stacking.py that do not need data files"""
import numpy as np

import LaueTools.grain_stacking as GS


def test_geometry_shear():
    g = GS.StackingGeometry(nrows=20, ncols=10, step_slow=3., step_fast=2., tilt=40., beam_axis='slow', depth_max=30.)
    assert np.isclose(g.dz, 3. * np.tan(40 * np.pi / 180))
    a = np.arange(200).reshape(20, 10)
    for axis in ('slow', 'fast'):
        for sign in (1, -1):
            g2 = GS.StackingGeometry(20, 10, beam_axis=axis, beam_sign=sign)
            assert np.array_equal(g2.to_map(g2.to_uv(a)), a)


def test_attenuation_mgo():
    mu = GS.attenuation_coefficient('MgO', [5., 10., 20.])   # 1/micron
    assert np.all(np.diff(mu) < 0)
    assert 15 < 1 / mu[0] < 40 and 120 < 1 / mu[1] < 300      # attenuation lengths (micron)


def test_rocksalt_structure_factor():
    s = np.array([0.2, 0.2])
    f2 = GS.structure_factor2('MgO', [2, 1], [0, 1], [0, 1], s)   # all even (strong), all odd (weak)
    assert f2[0] > 10 * f2[1]


def test_exit_cosine():
    assert np.isclose(GS.exit_cosine(90., 0., 40.), np.cos(40 * np.pi / 180))


def test_synthetic_stacking_fit():
    g = GS.StackingGeometry(nrows=25, ncols=25, step_slow=3., step_fast=3., depth_max=30.)
    truth = GS.synthetic_stacking(g, nb_grains=6, seed=2, radius=(8., 15.))
    keep = truth['masks'].sum(axis=(1, 2)) > 5
    st = GS.fit_stacking(truth['masks'][keep], g, z_rel=truth['z_mean'][keep], n_sweeps=4, verbose=False)
    assert st.seeds['IoU'].mean() > 0.6
    r, c = np.argwhere(truth['masks'][keep].any(axis=0))[0]
    assert all(z_in <= z_out for _, z_in, z_out in st.stack_at(r, c))
