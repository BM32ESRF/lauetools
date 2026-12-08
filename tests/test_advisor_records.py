# -*- coding: utf-8 -*-
"""
records of the indexing advisor (LaueTools/advisor_records.yaml): valid file, anonymized records, and advice built from
them (no simulation, no files written outside tmp_path)
"""
import pytest

from LaueTools import indexing_advisor as ADV


@pytest.fixture(autouse=True)
def only_packaged_records(monkeypatch, tmp_path):
    """the personal and team files of the machine are not read"""
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('LAUETOOLS_ADVISOR_DB', '')


def test_packaged_records_valid():
    assert ADV.check_db(ADV.PACKAGED_DB) == []


def test_record_privacy_check():
    rec = {'id': 'x', 'materials': ['Cu'], 'method': 'lut_intense', 'outcome': 'good'}
    assert ADV.check_record(rec) == []
    assert ADV.check_record({**rec, 'description': 'sample of ' + 'ma' + '0000'})   # looks like a proposal id
    assert ADV.check_record({**rec, 'comment': '/data/visitor/x'})
    assert ADV.check_record({**rec, 'unknown_field': 1})


def test_records_change_the_advice():
    # MgO, 5 grains per image, a classifier model: the rules say hklclassifier, the records say lut_intense
    adv = ADV.advise(['MgO'], grains_per_image=5, nb_points=100, classifier_models=['MgO'], simulate=False)
    assert 'most intense' in adv.method
    adv = ADV.advise(['MgO'], grains_per_image=5, nb_points=100, classifier_models=['MgO'], simulate=False,
                     use_records=False)
    assert 'hklclassifier' in adv.method


def test_personal_records_roundtrip(tmp_path):
    path = str(tmp_path / 'records.yaml')
    rec = {'id': 'cu-test', 'materials': ['Cu'], 'method': 'lut_intense', 'outcome': 'good', 'grains_per_image': 1}
    ADV.add_record(rec, path=path)
    assert ADV.update_record('cu-test', path=path, outcome='failed')['outcome'] == 'failed'
    assert ADV.check_db(path) == []
    team = str(tmp_path / 'team.yaml')
    assert ADV.merge_records(path, team)['added'] == ['cu-test']
    ADV.remove_record('cu-test', path=path)
    with pytest.raises(PermissionError):
        ADV.add_record(rec, path=ADV.PACKAGED_DB)


def test_rules_from_records(tmp_path, monkeypatch):
    adv = ADV.advise(['Cu'], grains_per_image=5, nb_points=100, spots_per_image=200, simulate=False)
    assert 'zones' in adv.method            # 5 grains per image: crowded
    team = tmp_path / 'team.yaml'
    team.write_text('version: 1\nrules: {crowded_grains_per_image: 10}\n')
    monkeypatch.setenv('LAUETOOLS_ADVISOR_DB', str(team))
    adv = ADV.advise(['Cu'], grains_per_image=5, nb_points=100, spots_per_image=200, simulate=False)
    assert 'most intense' in adv.method     # not crowded any more with the tuned rule


def _computer(profile, cpus=16, gpu=False, slurm=None):
    """a detection (detect_resources) of a fictitious computer"""
    return {'hostname': 'testpc', 'cpus': cpus, 'cpus_usable': cpus, 'memory_gb': 64., 'container': None,
            'jupyter_slurm_session': False, 'groups_staff': [], 'esrf': profile != 'A', 'profile': profile,
            'profile_reason': 'test', 'gpu': {'available': gpu, 'name': 'GPU'} if gpu else {'available': False},
            'slurm': slurm or {'access': None, 'partitions': {}}, 'speed': {'speed_factor': 1.}}


def test_detect_resources_runs():
    d = ADV.detect_resources(probe_slurm=False, benchmark=False, refresh=True)
    assert d['profile'] in ADV.PROFILES and d['cpus'] >= 1 and 'local' in d['resources']
    assert 'profile' in ADV.format_detection(d)


def test_profiles_rule_the_resources():
    slurm = {'access': 'sbatch', 'partitions': {
        'nice': {'cpus': 128, 'nodes': 40, 'gres': [], 'features': [], 'up': True, 'allowed': True},
        'magnifix': {'cpus': 192, 'nodes': 3, 'gres': ['gpu:nvidia_h200:4'], 'features': [], 'up': True,
                     'allowed': True}}}
    assert ADV.resources_from_detection(_computer('A', gpu=True))[0] == ['local', 'local_gpu']
    res_b = ADV.resources_from_detection(_computer('B', slurm=slurm))[0]
    assert 'nice' in res_b and not any(r.startswith('magnifix') or r == 'workstation' for r in res_b)
    res_c = ADV.resources_from_detection(_computer('C', slurm=slurm))[0]
    assert {'magnifix3', 'magnifix-h200', 'workstation'} <= set(res_c)
    # a big two-phase map: on the cpus of a home computer, on SLURM for an ESRF user
    kw = dict(materials=['Zr', 'Cr'], grains_per_image=6, nb_points=10201, simulate=False)
    a = ADV.advise(detect=_computer('A'), **kw)
    assert a.profile == 'A' and a.execution.get('EXECUTION') == 'local' and a.execution['NB_CPUS'] == 16
    b = ADV.advise(detect=_computer('B', cpus=64, slurm=slurm), **kw)
    assert b.execution.get('EXECUTION') == 'slurm' and not b.resource.startswith('magnifix')
    # a resource not open to the profile is dropped
    b2 = ADV.advise(profile='B', resources=['local', 'magnifix', 'jupyter-slurm'], **kw)
    assert b2.resource != 'magnifix' and any('not open to profile B' in w for w in b2.warnings)
