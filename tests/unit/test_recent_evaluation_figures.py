"""Evidence-preserving reproduction of the newly added evaluation assets."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments'))
from recent_evaluation_figures import paired_differences, overview_tex, healthy_epoch_table_tex
from build_matched_figures import build


def test_paired_means_keep_signed_values_and_require_complete_seed_pairs() -> None:
    rows = [dict(protocol=p, seed=str(s), cohort=c,
                 submission_to_finality_mean_s=str(100*(s+1)+offset))
            for p, offset in [('b0', 0), ('torch', -0.025), ('finality-gated', 2.5)]
            for s in range(3) for c in ('during_stall', 'first_recovery')]
    values = paired_differences(rows)
    assert values['torch'] == pytest.approx([-0.025, -0.025])
    assert values['finality-gated'] == pytest.approx([2.5, 2.5])
    with pytest.raises(ValueError, match='incomplete'):
        paired_differences(rows[1:])
    with pytest.raises(ValueError, match='duplicate'):
        paired_differences(rows+[rows[0]])


def test_overview_reproduces_signed_qc_finality_evidence() -> None:
    tex = overview_tex(ROOT/'results/prolonged_epoch_100')
    assert '(0,-0.015239548326)' in tex
    assert '(1,-0.024334833734)' in tex
    assert '(0,2.469679537574)' in tex
    assert '(1,2.941974516592)' in tex
    assert 'Finality-gated: 0' not in tex
    with pytest.raises(ValueError, match='100-block'):
        overview_tex(ROOT/'results/prolonged_throughput')


def test_epoch_table_recomputes_percentiles_and_rejects_missing_seeds(tmp_path: Path) -> None:
    sources = {m: ROOT/f'results/healthy_finality_{m}' for m in (100, 1000)}
    tex = healthy_epoch_table_tex(sources)
    assert '100&200&100&482&586&616&623&861&897&487&588&609' in tex
    assert '1000&200&100&488&589&611&485&585&606&484&586&609' in tex
    assert sum(line.endswith(r'\\\hline') and line[0].isdigit() for line in tex.splitlines()) == 32
    target = tmp_path/'incomplete'; target.mkdir()
    shutil.copyfile(sources[100]/'metadata.json', target/'metadata.json')
    with (sources[100]/'runs.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    with (target/'runs.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows[1:])
    with pytest.raises(ValueError, match='incomplete seed'):
        healthy_epoch_table_tex({**sources, 100: target})


def test_full_builder_includes_new_outputs_and_traceable_inputs(tmp_path: Path) -> None:
    source = ROOT/'results/matched_handoff'
    build(source, tmp_path, False)
    manifest = json.loads((tmp_path/'figure_manifest.json').read_text())
    for folder in ('prolonged_epoch_100', 'healthy_finality_100', 'healthy_finality_1000'):
        for name in ('runs.csv', 'metadata.json'):
            key = '../'+folder+'/'+name
            assert manifest['inputs'][key] == hashlib.sha256((source/key).read_bytes()).hexdigest()
    document = (tmp_path/'simulation_figures.tex').read_text()
    for name in ('fig_main_overview', 'table_healthy_long_epochs'):
        path = tmp_path/(name+'.tex')
        assert '\\input{'+name+'}' in document
        assert manifest['generated_outputs'][path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
