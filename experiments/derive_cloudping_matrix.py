"""Derive the eight-region simulation matrix from a pinned public CloudPing archive.

The archive is not bundled. --download retrieves the versioned file and verifies
its SHA-256. No simulator or figure output is needed to choose the aggregation.
"""
from __future__ import annotations
import argparse
from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tarfile
from typing import Any
import urllib.request

SIM=Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0,str(SIM))
from torchsim.sim.wan import AWS_8_REGIONS

URL='https://zenodo.org/records/11457020/files/cloudping_jan23_apr24.tgz?download=1'
SHA256='d31eb29504aeb4053f5cb972ba4cd2d833ad7f0248c71e9ad4945569c74c74c2'
PATTERN=re.compile(r'cloudping_(\d{8})_(\d{6})\.json$')


def aggregate(snapshots: Iterable[tuple[str,object]], regions: tuple[str,...]) -> dict[str,Any]:
    values: dict[tuple[str,str],list[float]]={(a,b):[] for a in regions for b in regions}
    selected=[]
    incomplete=outside=0
    for name,data in snapshots:
        match=PATTERN.fullmatch(Path(name).name)
        if match is None or not '20230101' <= match[1] < '20240501':
            outside+=1
            continue
        pairs: dict[tuple[str,str],float]={}
        invalid=False
        if not isinstance(data,list):
            incomplete+=1
            continue
        for record in data:
            if not isinstance(record,dict) or record.get('region') not in regions:
                continue
            source=record['region']
            entries=record.get('averages',[])
            if not isinstance(entries,list):
                invalid=True
                break
            for item in entries:
                if not isinstance(item,dict) or item.get('regionTo') not in regions:
                    continue
                key=(source,item['regionTo'])
                try:
                    latency=float(item['average'])
                except (ValueError,TypeError,KeyError):
                    invalid=True
                    break
                if key in pairs or not math.isfinite(latency) or latency<=0:
                    invalid=True
                    break
                pairs[key]=latency
        if invalid or set(pairs)!=set(values):
            incomplete+=1
            continue
        selected.append(Path(name).name)
        for key,latency in pairs.items():
            values[key].append(latency)
    if not selected:
        raise ValueError('no complete positive-latency snapshots in the selected window')
    directed={a:{b:statistics.median(values[a,b]) for b in regions} for a in regions}
    symmetric={a:{b:(directed[a][b]+directed[b][a])/2 for b in regions} for a in regions}
    return {'regions':regions,'reported_latency_medians_ms':directed,'rtt_model_ms':symmetric,
            'snapshots_used':len(selected),'snapshots_rejected_incomplete_or_invalid':incomplete,
            'snapshots_outside_window_or_unrecognised_name':outside,
            'first_snapshot':min(selected),'last_snapshot':max(selected),
            'selected_filenames_sha256':hashlib.sha256(('\n'.join(sorted(selected))+'\n').encode()).hexdigest(),
            'window':'2023-01-01 inclusive to 2024-05-01 exclusive, by filename date',
            'timestamp_timezone':'not specified by archive; selection uses filename calendar dates',
            'aggregation':'median of the reported snapshot averages per directed pair, using only snapshots complete for all selected pairs',
            'symmetrisation':'arithmetic mean of the two directed medians; diagonal retains its measured median',
            'one_way_model':'half of symmetric latency parameter',
            'jitter_model':'independent per-message uniform +/-10%; a modeling assumption, not inferred from the archived snapshot averages',
            'missing_data':'reject incomplete/invalid snapshots; do not fill temporal gaps or impute values'}


def derive(archive: Path, out: Path) -> None:
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=SHA256:
        raise ValueError('archive SHA-256 does not match the pinned Zenodo file')
    with tarfile.open(archive,'r:gz') as tf:
        def snapshots() -> Iterable[tuple[str,object]]:
            for member in tf:
                if member.isfile() and member.name.endswith('.json'):
                    stream=tf.extractfile(member)
                    assert stream is not None
                    try:
                        data=json.load(stream)
                    except (ValueError,UnicodeDecodeError):
                        data=None
                    yield member.name,data
        matrix=aggregate(snapshots(),AWS_8_REGIONS)
    matrix|={'dataset_title':'AWS All-Regions Ping dataset','creator':'Valerio Schiavoni',
             'doi':'10.5281/zenodo.11457020','version':'v1 (published 2024-06-03)',
             'record_url':'https://zenodo.org/records/11457020','archive_url':URL,
             'archive_sha256':digest,'archive_md5':'a247ed7595581c82e73322a3a7db1b2d',
             'archive_bytes':archive.stat().st_size,
             'measurement':'region-to-region reported latency averages in milliseconds from the CloudPing archive; not one-way packet-delay samples',
             'extraction_script':'sim/experiments/derive_cloudping_matrix.py'}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(matrix,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:matrix[k] for k in ('snapshots_used','snapshots_rejected_incomplete_or_invalid','first_snapshot','last_snapshot')}))


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--out',type=Path,default=SIM/'data/cloudping_v1_matrix.json')
    args=parser.parse_args()
    if args.download and not args.archive.exists():
        args.archive.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve(URL,args.archive)
    derive(args.archive,args.out)


if __name__=='__main__':main()
