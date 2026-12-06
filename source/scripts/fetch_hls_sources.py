"""Optionally retrieve the official full HLS sources into a separate data directory."""
import argparse
import csv
import hashlib
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
import requests

ROOT=Path(__file__).resolve().parents[1]

def fetch(record,destination,session):
    url=record['source']
    assert urlsplit(url).scheme=='https' and urlsplit(url).hostname=='data.lpdaac.earthdatacloud.nasa.gov'
    relative=Path(record['file'])
    output=(destination/relative).resolve()
    assert output.is_relative_to(destination) and not relative.is_absolute()
    if output.is_file():
        with output.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==record['sha256']:return
        raise ValueError('Existing file has a different checksum: '+str(output))
    output.parent.mkdir(parents=True,exist_ok=True)
    with session.get(url,timeout=(15,90),stream=True) as response:
        response.raise_for_status()
        if 'html' in response.headers.get('Content-Type',''):
            raise RuntimeError('Earthdata Login is required. Configure this machine for authenticated NASA Earthdata downloads first.')
        digest=hashlib.sha256();tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
                tmp=Path(f.name)
                for data in response.iter_content(2**20):
                    f.write(data);digest.update(data)
            assert tmp.stat().st_size==int(record['bytes']) and digest.hexdigest()==record['sha256'],output.name
            tmp.replace(output)
        finally:
            if tmp is not None and tmp.exists():tmp.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--area')
    p.add_argument('--date')
    config=p.parse_args()
    records=list(csv.DictReader((ROOT/'data_manifest/official_HLS_full_granules.csv').open(encoding='utf-8-sig')))
    with requests.Session() as session:
        for row in records:
            if config.area and row['area']!=config.area:continue
            if config.date and row['day']!=config.date:continue
            fetch(row,config.destination.resolve(),session)
