"""Archival selection, aggregation and runtime network provenance."""
from pathlib import Path
import json
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from derive_cloudping_matrix import aggregate
from torchsim.run import Config, make_delay
from torchsim.sim.wan import CLOUDPING_MATRIX_PATH, AWS_8_RTT_MS, RegionDelay


def snapshot(aa: float, ab: float, ba: float, bb: float) -> object:
    return [{'region':'a','averages':[{'regionTo':'a','average':aa},{'regionTo':'b','average':ab}]},
            {'region':'b','averages':[{'regionTo':'a','average':ba},{'regionTo':'b','average':bb}]}]


def test_archive_aggregation_uses_complete_snapshots_and_separates_symmetry_assumption() -> None:
    data=[('cloudping_20230101_000000.json',snapshot(2,10,14,4)),
          ('cloudping_20230102_000000.json',snapshot(3,20,24,5)),
          ('cloudping_20230103_000000.json',snapshot(10,30,34,6)),
          ('cloudping_20230104_000000.json',[{'region':'a','averages':[{'regionTo':'b','average':99999}]}]),
          ('cloudping_20220101_000000.json',snapshot(2,99999,99999,4))]
    result=aggregate(data,('a','b'))
    assert result['snapshots_used']==3
    assert result['snapshots_rejected_incomplete_or_invalid']==1
    assert result['snapshots_outside_window_or_unrecognised_name']==1
    assert result['reported_latency_medians_ms']['a']['b']==20
    assert result['reported_latency_medians_ms']['b']['a']==24
    assert result['rtt_model_ms']['a']['b']==result['rtt_model_ms']['b']['a']==22
    assert result['rtt_model_ms']['a']['a']==3
    assert result['rtt_model_ms']['b']['b']==5


def test_archive_rejects_an_empty_usable_dataset() -> None:
    with pytest.raises(ValueError,match='no complete'):
        aggregate([('cloudping_20230101_000000.json',snapshot(2,0,14,4))],('a','b'))


def test_config_uses_archive_matrix_instead_of_legacy_constants() -> None:
    network,bound=make_delay(Config('torch',16,minlen=20,delay_mode='cloudping_archive'))
    assert isinstance(network,RegionDelay)
    data=json.loads(CLOUDPING_MATRIX_PATH.read_text())
    assert data['archive_sha256']=='d31eb29504aeb4053f5cb972ba4cd2d833ad7f0248c71e9ad4945569c74c74c2'
    assert bound==network.max_delay
    assert network.rtt_ms['us-east-1','eu-west-1']==data['rtt_model_ms']['us-east-1']['eu-west-1']
    assert network.rtt_ms['us-east-1','eu-west-1']!=AWS_8_RTT_MS['us-east-1','eu-west-1']
