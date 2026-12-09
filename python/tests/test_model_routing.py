"""The public bridge retains conditioning and selects each port's own protocol."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphafold3.common.folding_input import Input, ProteinChain
from localfold import annotated_cif as bridge


@pytest.mark.parametrize('cutoff', [None, date(2020, 1, 1)])
def test_fold_template_cutoff(tmp_path, monkeypatch, cutoff):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model = 'alphafold3'
    calls = []
    monkeypatch.setattr(bridge, 'annotated_cif_to_input', lambda *a, **kw: calls.append(kw))
    monkeypatch.setattr(runner, 'predict', lambda *a, **kw: None)
    runner.fold('input.cif', tmp_path, **({} if cutoff is None else {'max_template_date': cutoff}))
    assert calls[0]['max_template_date'] == (cutoff or date(2021, 9, 30))


@pytest.mark.parametrize('seed', [None, 17])
def test_fold_json_preserves_request_and_seed(tmp_path, monkeypatch, seed):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model = 'alphafold3'
    inp = Input(name='json_request', rng_seeds=(9,), chains=[ProteinChain(id='A', sequence='AKAAK', ptms=(),
        unpaired_msa='>query\nAKAAK\n>hit\nAGAAK\n', paired_msa='', templates=())])
    path = tmp_path / 'job.json'
    path.write_text(inp.to_json())
    calls = []
    monkeypatch.setattr(runner, 'predict', lambda value, *_a, **_kw: calls.append(value))
    runner.fold(path, tmp_path / 'out', seed=seed)
    assert calls[0].rng_seeds == ((17,) if seed else (9,))
    assert calls[0].protein_chains[0].unpaired_msa == inp.protein_chains[0].unpaired_msa


def test_pending_search_refused_before_native_export(tmp_path):
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    inp = Input(name='search', rng_seeds=(9,), chains=[ProteinChain(id='A', sequence='AKAAK', ptms=())])
    with pytest.raises(ValueError, match='missing unpaired MSA'):
        runner._predict(inp, tmp_path)


@pytest.mark.parametrize('model,port,companion', [
    ('af3', 'af3', None), ('chai1', 'af3', 'esm2'),
    ('esmfold2_1', 'ef2', 'esmc'), ('esmfold2_lm600m', 'ef2', 'esmc_600m'),
    ('esmfold2_lm300m', 'ef2', 'esmc_300m'), ('bioemu2', 'bioemu2', None),
    ('af2_ptm', 'af2', None), ('af2_multimer', 'af2', None),
])
def test_native_port_protocol(tmp_path, monkeypatch, model, port, companion):
    weights = tmp_path / model
    weights.mkdir()
    (weights / 'model.idx').write_text('')
    if companion:
        (tmp_path / companion).mkdir()
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', lambda _: tmp_path)
    monkeypatch.setattr(bridge.runtime, 'ccd_path', lambda _: tmp_path / 'components.cif')
    monkeypatch.setattr(bridge.runtime, 'featurisers', lambda *_: tmp_path)
    monkeypatch.setattr(bridge.ModelRunner, '_wait', lambda *_: None)
    calls = []
    def spawn(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(bridge.subprocess, 'Popen', spawn)
    with bridge.ModelRunner(model, weights, num_recycles=None) as runner:
        assert Path(calls[0][0]).name == f'cf-{port}'
        if companion:
            assert any(str(tmp_path / companion) in flag for flag in calls[0])
        if port in {'af2', 'bioemu2'}:
            assert '--no-fp8' not in calls[0]
            assert not any(flag.startswith('--msa-draw=') for flag in calls[0])
        if model == 'chai1':
            assert '--chai-second-order' in calls[0]
            assert f'--recycles={runner.num_recycles + 1}' in calls[0]
        assert runner.num_recycles is not None
        if port != 'af2':
            expected = getattr(bridge.model_registry.get(model), 'sampler', {}).get('steps', 200)
            assert f'--steps={expected}' in calls[0]


def test_af2_msa_forwarding(tmp_path, monkeypatch):
    chains = [ProteinChain(id=chain, sequence='AG', ptms=(),
                           unpaired_msa=f'>query\nAG\n>{chain}\nA-\n', paired_msa='', templates=())
              for chain in ['A', 'B']]
    inp = Input(name='msa', chains=chains, rng_seeds=(7,),
                residue_numbering={'A': (3, 6), 'B': (9, 12)},
                model_residue_numbering={'A': (1, 2), 'B': (1, 5)})
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.port, runner.esm = 'af2_ptm', 'af2', False
    runner.bin_dir = runner.featurise_dir = runner.weights = tmp_path
    runner.ccd = tmp_path / 'components.cif'
    runner.timeout, runner.num_recycles, runner.environment = 1, 3, {}
    class StopAfterFeaturisation(Exception):
        pass
    commands = []
    def stop(command, **kwargs):
        commands.append(command)
        raise StopAfterFeaturisation
    monkeypatch.setattr(bridge.subprocess, 'run', stop)
    with pytest.raises(StopAfterFeaturisation):
        runner._predict(inp, tmp_path / 'result')
    command, = commands
    paths = next(flag.split('=', 1)[1].split(',') for flag in command if flag.startswith('--a3m='))
    assert [Path(path).read_text() for path in paths] == [chain.unpaired_msa for chain in chains]
    assert '--recycles=3' in command
    payload = json.loads((tmp_path / 'result/native_input/job.json').read_text())
    assert payload['residueNumbering'] == {'A': [3, 6], 'B': [9, 12]}
    assert payload['modelResidueNumbering'] == {'A': [1, 2], 'B': [1, 5]}
    assert all('unpairedMsa' not in entry['protein'] for entry in payload['sequences'])


def test_jax_only_model_refused_before_native_start(monkeypatch):
    def forbidden(*_):
        raise AssertionError('A JAX-only model must not inspect or launch a native runtime')
    monkeypatch.setattr(bridge.runtime, 'runtime_directory', forbidden)
    with pytest.raises(ValueError, match='no native CUDA port'):
        bridge.ModelRunner('openfold3', '/unused')


@pytest.mark.parametrize('case,model,message', [
    ('mse', 'alphafold3', 'MSE-as-modification'),
    ('msa', 'esmfold2', 'supplied MSA'),
    ('bond', 'af2_ptm', 'protein-only'),
    ('coordination', 'alphafold3', 'coordination'),
    ('seeds', 'alphafold3', 'one seed'),
])
def test_native_refusals_precede_featurisation(tmp_path, monkeypatch, case, model, message):
    chain = ProteinChain(id='A', sequence='AMAAA',
        ptms=[('MSE', 2)] if case == 'mse' else (),
        unpaired_msa='>q\nAMAAA\n' if case == 'msa' else '', paired_msa='', templates=())
    bond = ((('A', 1, 'N'), ('A', 2, 'C')),) if case in ('bond', 'coordination') else None
    inp = Input(name='refusal', chains=[chain], rng_seeds=(1, 2) if case == 'seeds' else (1,),
                bonded_atom_pairs=bond, bonded_atom_types=('metalc',) if case == 'coordination' else None)
    runner = bridge.ModelRunner.__new__(bridge.ModelRunner)
    runner.model, runner.esm = model, model == 'esmfold2'
    def unexpected(*args, **kwargs):
        raise AssertionError('Unsupported input reached a native subprocess')
    monkeypatch.setattr(bridge.subprocess, 'run', unexpected)
    with pytest.raises(ValueError, match=message):
        runner._predict(inp, tmp_path / 'out')
