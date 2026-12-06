"""Use published same-day PAN and MSI pixels to test an extra geometry observation."""

import argparse
import csv
from hashlib import sha256
from io import BufferedReader
import json
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage, optimize

from acquire_goes_albedo import SceneRanges
from hls_v5_bandpass import ndvi
from hls_v6_inputs import R6, RESULTS, ROOT, available_pairs, get_catalogue, write_json
from hls_v6_spatial_response import remap
from scientific_replay import verify_source


URL = "https://zenodo.org/records/15471890/files/test_31TCJ_12.zip?download=1"
ARCHIVE_SIZE = 582_480_169
PUBLISHED_MD5 = "ec2f85f15ad57fbd8f2f2c50dee0c409"
MAX_RANGE_BYTES = 50_000_000
RAW = R6/"pan_sample_ls2s2"
RECEIPTS = RAW/"selected_observation_receipt.json"
EXPANDED_RECEIPTS = RAW/"development_all_dates_receipt.json"
OUT = RESULTS/"actual_pan_registration_probe.json"


class BoundedZipRanges(SceneRanges):
    def block(self, index):
        if index not in self.receipts and (1+len(self.receipts))*self.block_size > MAX_RANGE_BYTES:
            raise OSError("Mechanism check reached the bounded archive-read budget")
        return super().block(index)


def index_rows(raw):
    return {r["acquisition_date"]: r for r in csv.DictReader(raw.decode("utf8").splitlines(), delimiter="\t")
            if r["valid"].lower() == "true"}


def collect(all_dates=False):
    RAW.mkdir(exist_ok=True)
    assets = {}
    with BoundedZipRanges(URL, "*", ARCHIVE_SIZE) as ranged, ZipFile(BufferedReader(ranged)) as data:
        wanted = {"l": "landsat/index.csv", "p": "landsat/index_pan.csv", "s": "sentinel2/index.csv"}
        names = data.namelist()
        records = {key: next(z for z in names if z.endswith("/"+member)) for key, member in wanted.items()}
        area_source = next(z for z in names if z.endswith("/31TCJ_12.json"))
        area = json.loads(data.read(area_source))
        x0, y0, x1, y1 = area["aoi"]
        point = Transformer.from_crs(area["crs"], 4326, always_xy=True).transform((x0+x1)*.5, (y0+y1)*.5)
        catalogs = get_catalogue("ls2s2_31tcj12", region=(point, ("2022-01-01", "2022-12-31")), branch="pan_probe")
        exact = available_pairs(catalogs, "ls2s2_31tcj12", location=point)
        originals = {key: data.read(n) for key, n in records.items()}
        common = {k: index_rows(v) for k, v in originals.items()}
        simultaneously_archive = sorted(set.intersection(*map(set, common.values())))
        joint = sorted(set(simultaneously_archive) & exact.keys(),
                       key=lambda d: (-min(float(v[d]["clear_pixel_rate"]) for v in common.values()), d))
        if not all_dates:
            joint = joint[:2]
        print("Source paired dates", simultaneously_archive, "HLS-qualified dates", joint, flush=True)
        if not joint:
            raise ValueError("No public archived date also has matching Landsat and Sentinel HLS metadata")
        for date in joint:
            assets[date] = {}
            for side, pairs in common.items():
                if all_dates and side != "p":
                    continue
                parent = records[side].rsplit("/", 1)[0]+"/"
                for label in ("bands", "mask"):
                    item = parent+pairs[date][label]
                    path = RAW/item.rsplit("/", 1)[1]
                    if not path.is_file():
                        raw = data.read(item)
                        path.write_bytes(raw)
                    fingerprint = sha256(path.read_bytes()).hexdigest()
                    assets[date][side+"_"+label] = {"path": path.relative_to(ROOT).as_posix(), "source_member": item,
                                                      "uncompressed_bytes": path.stat().st_size, "sha256": fingerprint}
        write_json(EXPANDED_RECEIPTS if all_dates else RECEIPTS,
                   {"source": URL, "archive_size": ARCHIVE_SIZE, "archive_md5_published": PUBLISHED_MD5,
                              "study_area": area, "area_publisher_member": area_source, "catalog_point": point,
                              "sources": assets, "published_joint_days": simultaneously_archive,
                              "paired_hls": {d: {"l": exact[d][1][2]["id"], "s": exact[d][1][3]["id"],
                                                  "reported_catalogue_gap_minutes": exact[d][1][1]} for d in joint},
                              "range_sha256": ranged.receipts,
                              "original_index_sha256": {records[k]: sha256(v).hexdigest() for k, v in originals.items()}})


def open_raster(receipt, key, bands):
    r = receipt[key]
    path = ROOT/r["path"]
    verify_source(path, r["sha256"])
    with rasterio.open(path) as fp:
        v = fp.read(bands).astype(float)
        return v, (fp.shape, fp.transform, fp.crs)


def hp(x):
    m = np.isfinite(x)
    smoothed = ndimage.gaussian_filter(np.where(m, x, 0), 2)
    fraction = ndimage.gaussian_filter(m.astype(float), 2)
    return x - np.divide(smoothed, fraction, out=np.full_like(x, np.nan), where=fraction >= .985)


def fit_shift(target, source, learning):
    y, x = np.indices(target.shape, dtype=float)
    train = learning & np.isfinite(target) & np.isfinite(source)
    content = target[train]
    if len(content) < 4000:
        raise ValueError("Too little independent PAN and MSI support in the calibration half")

    def statistic(delta):
        coords = np.stack((y[train] - delta[0], x[train] - delta[1]))
        moved = ndimage.map_coordinates(source, coords, order=1, mode="constant", cval=np.nan)
        good = np.isfinite(moved)
        return -float(np.corrcoef(moved[good], content[good])[0, 1]) if good.sum() >= .9*len(content) else 1.

    optimum = optimize.minimize(statistic, np.zeros(2), method="Powell", bounds=[(-1.3, 1.3)]*2,
                                options={"xtol": .01, "ftol": .00001, "maxiter": 12})
    return optimum.x, -statistic([0, 0]), -statistic(optimum.x)


def raw_case(item):
    pan, pgrid = open_raster(item, "p_bands", 1)
    pmask, _ = open_raster(item, "p_mask", 1)
    source, sgrid = open_raster(item, "s_bands", [2, 3, 8])
    smask, _ = open_raster(item, "s_mask", 1)
    landsat, lgrid = open_raster(item, "l_bands", [4, 5])
    lmask, _ = open_raster(item, "l_mask", 1)
    source = np.where((smask == 0) & (source > -10000), source*.0001, np.nan)
    pan = np.where((pmask == 0) & (pan > -10000), pan*.0001, np.nan)
    landsat = np.where((lmask == 0) & (landsat > -10000), landsat*.0001, np.nan)
    proxy = .48*source[0] + .52*source[1]
    p = hp(pan)
    q = hp(remap(proxy, sgrid[1], sgrid[2], *pgrid, Resampling.average))
    y, x = np.indices(p.shape)
    inside = (y > 20) & (x > 20) & (y < p.shape[0]-20) & (x < p.shape[1]-20)
    reports = []
    for half in (0, 1):
        learning = inside & ((y < p.shape[0]//2) == bool(half))
        independent = inside & ~learning
        shift, before, after = fit_shift(p, q, learning)
        shifted = ndimage.shift(q, shift, order=1, mode="constant", cval=np.nan, prefilter=False)
        m = independent & np.isfinite(p) & np.isfinite(q) & np.isfinite(shifted)
        correlation = [float(np.corrcoef(p[m], z[m])[0, 1]) for z in (q, shifted)]
        signed = shift * pgrid[1].a
        offset = sgrid[1] * rasterio.Affine.translation(signed[1]/sgrid[1].a, signed[0]/sgrid[1].a)
        initial = [remap(b, sgrid[1], sgrid[2], *lgrid, Resampling.average) for b in source[1:]]
        fixed = [remap(b, offset, sgrid[2], *lgrid, Resampling.average) for b in source[1:]]
        yy, _ = np.indices(lgrid[0])
        common = ((yy < lgrid[0][0]//2) != bool(half)) & np.logical_and.reduce(
            [np.isfinite(b) & (b > 0) for b in (*initial, *fixed, *landsat)])
        ref = ndvi(*landsat)[common]
        results = {str(index): {"ndvi_mae": float(np.mean(abs(ndvi(*b)[common]-ref))),
                                "red_mae": float(np.mean(abs(b[0][common]-landsat[0][common])))}
                   for index, b in enumerate((initial, fixed))}
        reports.append({"panchromatic_support_count": int(m.sum()), "red_nir_reference_pixels": int(common.sum()),
                        "measurement_shift_row_col_metres": signed.tolist(), "pan_fitted_correlation": [before, after],
                        "pan_withheld_correlation_unshifted_shifted": correlation,
                        "independent_land_cross_sensor_error": results})
    return reports


def score():
    trial = json.loads(RECEIPTS.read_bytes())
    r = {d: raw_case(data) for d, data in trial["sources"].items()}
    report = {"areas": [trial["study_area"]], "source": trial["source"], "paired_hls_metadata": trial["paired_hls"],
              "scope": "method development on pre-paired independent location, USGS/ESA source rasters maintained by LS2S2",
              "publication_derivation": "PAN is real 15 m TOA, MSI 20 m bands in this source are already bicubic to 10 m",
              "folds": r}
    write_json(OUT, report)
    print(r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "score"))
    parser.add_argument("--all-dates", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase == "collect":
        collect(arguments.all_dates)
    else:
        score()
