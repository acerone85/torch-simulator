"""CSV compression preserves trace values and avoids identifying gzip headers."""
from dataclasses import dataclass
import gzip
from pathlib import Path

import pytest

from torchsim.sim.traces import read_csv, write_csv


@dataclass(frozen=True)
class Row:
    name: str
    optional: str | None


@pytest.mark.parametrize('rows', [
    [{'name': 'α,β\nsecond line', 'optional': None}],
    [Row('quoted "text", with comma', None)],
    [],
])
def test_plain_and_compressed_csv_preserve_identical_bytes(rows: list[object], tmp_path: Path) -> None:
    plain = tmp_path/'events.csv'
    compressed = tmp_path/'events.csv.gz'
    write_csv(plain, rows)
    write_csv(compressed, rows)
    assert gzip.decompress(compressed.read_bytes()) == plain.read_bytes()
    assert read_csv(compressed) == read_csv(plain)
    if rows:
        assert read_csv(compressed)[0]['optional'] == ''
    else:
        assert read_csv(compressed) == []


def test_gzip_bytes_are_reproducible_without_filename_or_timestamp(tmp_path: Path) -> None:
    first = tmp_path/'first.csv.gz'
    second = tmp_path/'different-name.csv.gz'
    rows = [{'first_tx': 1, 'last_tx': 100, 'final_s': 12.5}]
    write_csv(first, rows)
    write_csv(second, rows)
    assert first.read_bytes() == second.read_bytes()
    header = first.read_bytes()[:10]
    assert header[:2] == b'\x1f\x8b'
    assert header[3] & 0x08 == 0  # No filename field.
    assert header[4:8] == b'\0\0\0\0'


def test_reader_accepts_existing_gzip_with_quoted_multiline_values(tmp_path: Path) -> None:
    path = tmp_path/'external.csv.gz'
    path.write_bytes(gzip.compress(b'key,value\r\none,"a,b"\r\ntwo,"line1\nline2"\r\n', mtime=0))
    assert read_csv(path) == [{'key': 'one', 'value': 'a,b'}, {'key': 'two', 'value': 'line1\nline2'}]
