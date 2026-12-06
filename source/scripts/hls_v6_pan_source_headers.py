"""Normalize equivalent UTM metadata without moving or changing measured pixels."""

import argparse
from pathlib import Path
import json
import shutil

import numpy as np
import rasterio

from hls_v5_products import checksum
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


def equal_header(asset, template, folder):
    original = ROOT/asset["path"]
    verify_source(original,asset["sha256"])
    dimensions,transform,crs = template
    with rasterio.open(original) as image:
        if image.shape!=dimensions or not image.transform.almost_equals(transform,precision=1e-7):
            raise ValueError(f"Changed pixel coordinates in {original.name}")
        if image.crs==crs and image.transform==transform:
            return asset
        if image.crs!=crs and not same_projected_mapping(image.crs.to_wkt(),crs.to_wkt()):
            raise ValueError(f"Different mathematical projection in {original.name}")
        raw=image.read()
        profile=image.profile | {"crs":crs,"transform":transform}
        extra=image.crs.to_wkt()
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/original.name
    pending=path.with_suffix(".part.tif")
    with rasterio.open(pending,"w",**profile) as out:
        out.write(raw)
    with rasterio.open(pending) as test:
        if not np.array_equal(raw,test.read(),equal_nan=True):
            raise AssertionError(f"Header normalization changed values in {original.name}")
    pending.replace(path)
    return asset | {"path":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size,"sha256":checksum(path),
                    "original_grid_file_with_equivalent_wgs84":asset["path"],
                    "original_grid_file_sha256":asset["sha256"],"original_projection_name":extra}


def normalize(receipt, dest, *, keep_original=False):
    manifest=json.loads(receipt.read_bytes())
    if keep_original:
        pending=receipt.with_name(receipt.stem+"_ORIGINAL_HEADERS.json")
        if not pending.is_file():
            shutil.copyfile(receipt,pending)
    for scene in manifest["dates"]:
        if scene["status"]!="ok":
            continue
        source=next(x for x in scene["layers"] if x["side"]=="l" and x["band"]=="B04")
        verify_source(ROOT/source["path"],source["sha256"])
        with rasterio.open(ROOT/source["path"]) as image:
            key=image.shape,image.transform,image.crs
        scene["layers"]=[equal_header(a,key,dest/"hls") for a in scene["layers"]]
        alt=scene["alternate"]
        alt["layers"]=[equal_header(b,key,dest/"sen2cor") for b in alt["layers"]]
    write_json(receipt,manifest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt",type=Path)
    cli.add_argument("directory",type=Path)
    options=cli.parse_args()
    normalize(options.receipt.resolve(),options.directory.resolve(),keep_original=True)
