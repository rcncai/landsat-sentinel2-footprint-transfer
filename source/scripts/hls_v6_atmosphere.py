"""Compare HLS LaSRC and matched Sen2Cor on identical MSI acquisitions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit
from xml.etree import ElementTree
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds, Window
import requests
from shapely.geometry import Point, shape

from hls_v5_bandpass import SHIFTS, ndvi
from hls_v5_products import GREEN_SHIFT, checksum
from hls_v6_inputs import CANDIDATES, R6, RESULTS, ROOT, STAC, write_json
from hls_v6_multiband import core_support, read_native
from scientific_replay import verify_source


ALTROOT = R6 / "sen2cor"
CODES = ("B02", "B03", "B04", "B8A", "AOT", "SCL")
BAND_IDS = {"B02": 1, "B03": 2, "B04": 3, "B8A": 8}
BLUE_COEF = (.9778, -.004)
BRDF = {
    "B02": (.0774, .0079, .0372), "B03": (.1306, .0178, .0580),
    "B04": (.1690, .0227, .0574), "B8A": (.3093, .0330, .1535),
}
SAT = {"sentinel-2a": "Sentinel-2A", "sentinel-2b": "Sentinel-2B"}


def scene_inputs():
    base = json.loads((RESULTS / "extended_real_multiband_residuals.json").read_bytes())
    eligible = {(row["area"], row["day"]) for row in base["cases"] if row["status"] == "scored"}
    for phase in ("original", "expanded"):
        manifest = json.loads((RESULTS / f"{phase}_native_manifest.json").read_bytes())
        for pair in manifest["pairs"]:
            if (pair["area"], pair["day"]) in eligible:
                yield pair


def path_for(p, suffix, directory=ALTROOT):
    return directory / f"{p['area']}_{p['day']}_{suffix}"


def find_original(p, *, center=None, directory=ALTROOT):
    saved = path_for(p, "stac.json",directory)
    if saved.is_file():
        return json.loads(saved.read_bytes())
    longitude, latitude = CANDIDATES[p["area"]][0] if center is None else center
    point = Point(longitude, latitude)
    day = p["day"]
    q = {"collections": "sentinel-2-l2a", "limit": 35,
         "bbox": f"{longitude-.03},{latitude-.03},{longitude+.03},{latitude+.03}",
         "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z"}
    space, when = p["sentinel"].split(".")[2:4]
    target = pd.to_datetime(when, format="%Y%jT%H%M%S", utc=True)
    with requests.get(STAC, params=q, timeout=(9, 24)) as response:
        response.raise_for_status()
        proposals = response.json()["features"]
    suitable = [item for item in proposals if item["properties"]["s2:mgrs_tile"]==space[1:]
                and item["properties"]["platform"].lower()==p["sentinel_platform"]
                and abs((pd.Timestamp(item["properties"]["datetime"])-target).total_seconds()) < 1
                and shape(item["geometry"]).covers(point) and set(CODES+("product-metadata",)) <= item["assets"].keys()]
    if not suitable:
        return None
    best = max(suitable, key=lambda item: (item["properties"]["s2:processing_baseline"], item["id"]))
    write_json(saved, best)
    return best


def tokens(items):
    credentials = {}
    for item in items:
        for name in (*CODES, "product-metadata"):
            src = urlsplit(item["assets"][name]["href"])
            root = src.netloc.split(".")[0], src.path.split("/")[1]
            if root not in credentials:
                address = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{root[0]}/{root[1]}"
                with requests.get(address, timeout=(9, 16)) as response:
                    response.raise_for_status()
                    credentials[root] = response.json()["token"]
    return credentials


def signed(url, credentials):
    src = urlsplit(url)
    return f"{url}?{credentials[src.netloc.split('.')[0],src.path.split('/')[1]]}"


def quantification(path):
    xml = ElementTree.parse(path).getroot()
    tag = lambda node: node.tag.rsplit("}", 1)[-1]
    params = {tag(x): float(x.text.strip()) for x in xml.iter() if tag(x) in ("AOT_QUANTIFICATION_VALUE", "BOA_QUANTIFICATION_VALUE")}
    offset = {int(x.attrib["band_id"]): float(x.text.strip()) for x in xml.iter() if tag(x) == "BOA_ADD_OFFSET"}
    return {"reflectance": params["BOA_QUANTIFICATION_VALUE"], "aot": params["AOT_QUANTIFICATION_VALUE"],
            "offsets": {code: offset[idx] for code, idx in BAND_IDS.items()}}


def tile(path, uri, key, grid, credentials, q):
    if path.is_file():
        return {"band": key, "path": path.relative_to(ROOT).as_posix(), "source": uri, "sha256": checksum(path),
                "bytes": path.stat().st_size, "status": "ok"}
    dimensions, out_transform, crs = grid
    bbox = array_bounds(*dimensions, out_transform)
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="22",
                          GDAL_HTTP_CONNECTTIMEOUT="9", GDAL_HTTP_MAX_RETRY="1", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
            with rasterio.open(signed(uri, credentials)) as source:
                bounds = transform_bounds(crs, source.crs, *bbox)
                w = from_bounds(*bounds, transform=source.transform)
                col, row = int(np.floor(w.col_off))-1, int(np.floor(w.row_off))-1
                width, height = int(np.ceil(w.col_off+w.width))+1-col, int(np.ceil(w.row_off+w.height))+1-row
                window = Window(col, row, width, height).intersection(Window(0, 0, source.width, source.height))
                z = source.read(1, window=window).astype(np.float32)
                keep = (z != 0) & (z != source.nodata)
                if key == "SCL":
                    z = ((z == 4) | (z == 5)).astype(np.float32)
                elif key == "AOT":
                    z /= q["aot"]
                else:
                    z = (z+q["offsets"][key])/q["reflectance"]
                z[~keep] = -9999
                out = np.full(dimensions, -9999, dtype=np.float32)
                reproject(z, out, src_transform=source.window_transform(window), src_crs=source.crs,
                          src_nodata=-9999, dst_transform=out_transform, dst_crs=crs, dst_nodata=-9999,
                          resampling=Resampling.average)
        temporary = path.with_suffix(".part.tif")
        with rasterio.open(temporary, "w", driver="GTiff", height=dimensions[0], width=dimensions[1], count=1, crs=crs,
                           transform=out_transform, dtype="float32", nodata=-9999, compress="deflate") as out_file:
            out_file.write(out, 1)
        temporary.replace(path)
        return {"band": key, "path": path.relative_to(ROOT).as_posix(), "source": uri, "sha256": checksum(path),
                "bytes": path.stat().st_size, "status": "ok"}
    except (OSError, ValueError, rasterio.errors.RasterioError) as error:
        return {"band": key, "source": uri, "status": "unavailable", "error": type(error).__name__}


def collect():
    ALTROOT.mkdir(exist_ok=True)
    scenes = list(scene_inputs())
    with ThreadPoolExecutor(max_workers=6) as pool:
        matches = list(pool.map(find_original, scenes))
    credentials = tokens([item for item in matches if item is not None])
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = []
        for p, item in zip(scenes, matches, strict=True):
            row = {key:p[key] for key in ("area", "day", "sentinel", "landsat")}
            if item is None:
                rows.append(row | {"status": "no_exact_match"})
                print(p["area"], p["day"], "no exact match", flush=True)
                continue
            uri = item["assets"]["product-metadata"]["href"]
            xml = path_for(p, "metadata.xml")
            if not xml.is_file():
                with requests.get(signed(uri, credentials), timeout=(9, 18), stream=True) as input:
                    input.raise_for_status()
                    raw = input.raw.read(2_000_001)
                    if len(raw) > 2_000_000:
                        raise IOError("Unexpected oversized native metadata XML")
                    xml.write_bytes(raw)
            q = quantification(xml)
            origin = next(item for item in p["layers"] if item["side"]=="s" and item["band"]=="B04")
            with rasterio.open(ROOT / origin["path"]) as reference:
                grid = reference.shape, reference.transform, reference.crs
            row |= {"metadata": xml.relative_to(ROOT).as_posix(), "xml_sha256": checksum(xml),
                    "metadata_source": uri, "alt_sentinel": item["id"], "native_scale": q}
            wait = [pool.submit(tile, path_for(p, key+".tif"), item["assets"][key]["href"], key, grid, credentials, q)
                    for key in CODES]
            jobs.append((row, wait))
        for row, wait in jobs:
            captured = [pending.result() for pending in wait]
            row["layers"] = captured
            row["status"] = "ok" if all(s["status"]=="ok" for s in captured) else "some_missing"
            rows.append(row)
            print(row["area"], row["day"], row["status"], flush=True)
            write_json(RESULTS / "same_msi_alternate_atmosphere_receipts.json", {"pairs": rows})


def kernels(sza, vza, raa):
    sun, sensor, phi = np.deg2rad(sza), np.deg2rad(vza), np.deg2rad(raa)
    ss, sv, cs, cv, cp = np.sin(sun), np.sin(sensor), np.cos(sun), np.cos(sensor), np.cos(phi)
    phase = np.clip(cs*cv+ss*sv*cp, -1, 1)
    xi = np.arccos(phase)
    ross = ((np.pi/2-xi)*phase+np.sin(xi))/(cs+cv)-np.pi/4
    ts, tv = np.tan(sun), np.tan(sensor)
    secant = 1/cs + 1/cv
    distance = np.sqrt(np.maximum(ts**2+tv**2-2*ts*tv*cp, 0) + (ts*tv*np.sin(phi))**2)
    t = np.arccos(np.clip(2*distance/secant, -1, 1))
    overlap = (t-np.sin(t)*np.cos(t))*secant/np.pi
    li = overlap-secant+(.5*(1+phase))/(cs*cv)
    return li, ross


def normal_factor(a, code):
    z = a["s", "SZA"]
    v = a["s", "VZA"]
    azimuth = a["s", "SAA"]-a["s", "VAA"]
    mixed_sun = .5*(z+a["l", "SZA"])
    c0, c1, c2 = BRDF[code]
    ge, vo = kernels(z, v, azimuth)
    gt, vt = kernels(mixed_sun, 0, 0)
    return (c0+c1*gt+c2*vt)/(c0+c1*ge+c2*vo)


def prepared_alternative(match, scene):
    source, grid, missing = read_native(scene)
    if missing:
        raise ValueError(f"Incomplete HLS source input {scene['day']}")
    alt = {}
    for layer in match["layers"]:
        path = ROOT / layer["path"]
        verify_source(path, layer["sha256"])
        with rasterio.open(path) as raster:
            assert (raster.shape, raster.transform, raster.crs) == grid
            data = raster.read(1)
            alt[layer["band"]] = np.where(data != raster.nodata, data, np.nan)
    keep, qa_s, qa_l = core_support(source)
    keep &= (alt["SCL"] >= .9999) & np.logical_and.reduce([np.isfinite(alt[b]) for b in CODES])
    family = SAT[scene["sentinel_platform"]]
    coeffs = dict(zip(("B04", "B8A"), SHIFTS[family], strict=True)) | dict(B02=BLUE_COEF, B03=GREEN_SHIFT[family])
    mapped = {band: scale*alt[band]*normal_factor(source, band)+offset for band,(scale,offset) in coeffs.items()}
    return source, alt, mapped, keep, qa_s, qa_l, family


def score():
    match = json.loads((RESULTS / "same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]
    dep = {(p["area"], p["day"]):p for p in scene_inputs()}
    assert len(match) == len(dep)
    output, saved = [], []
    for m in match:
        scene = dep[m["area"],m["day"]]
        row = {key:m[key] for key in ("area","day","sentinel","landsat","status")}
        if m["status"]!="ok":
            output.append(row)
            continue
        row["alt_sentinel"] = m["alt_sentinel"]
        source, compare, alt, keep, qa_s, qa_l, family = prepared_alternative(m, scene)
        if keep.sum() < 100:
            output.append(row | {"status": "insufficient_shared_support", "shared_pixels": int(keep.sum())})
            continue
        coeffs = dict(zip(("B04", "B8A"), SHIFTS[family], strict=True)) | dict(B02=BLUE_COEF, B03=GREEN_SHIFT[family])
        official_r, official_n = (source["s", b] for b in ("B04","B8A"))
        l_r, l_n = (source["l", b] for b in ("B04","B05"))
        official = ndvi(official_r, official_n)
        reference = ndvi(l_r, l_n)
        brightness = np.divide(official_n, alt["B8A"], out=np.full_like(official_n, np.nan), where=alt["B8A"] > .03)
        normalized_alt = alt["B04"]*brightness
        ratio = lambda wave: (wave/.55)**-1.3 - (.865/.55)**-1.3
        path_estimates = np.array([(alt[code]*brightness-source["s",code])*ratio(.665)/ratio(wave)
                                   for code, wave in (("B02", .49), ("B03", .56), ("B04", .665))])
        path_step = np.median(path_estimates, axis=0)
        path_step = np.where(np.all(path_estimates*path_step[None,:,:] >= 0, axis=0), path_step, 0.)
        projected = official_r+np.clip(path_step, -.015, .015)
        blended = .5*(official_r+normalized_alt)
        lower = np.minimum(official_r, normalized_alt)
        upper = np.maximum(official_r, normalized_alt)
        oracle_needed_r = np.divide(official_n*(1-reference), 1+reference, out=np.full_like(reference, np.nan),
                                    where=np.isfinite(reference) & (reference > -1))
        upper_bound = np.clip(oracle_needed_r, lower, upper)
        alternatives = {"official": official, "alternate_red_only": ndvi(alt["B04"], official_n),
                        "alternate_red_nir": ndvi(alt["B04"], alt["B8A"]),
                        "alternate_red_without_BRDF": ndvi(coeffs["B04"][0]*compare["B04"]+coeffs["B04"][1], official_n),
                        "mean_brightness_adjusted": ndvi(blended, official_n),
                        "projected_visible_aerosol_shape": ndvi(projected, official_n),
                        "reference_informed_blend_bound": ndvi(upper_bound, official_n)}
        keep &= np.logical_and.reduce([np.isfinite(v) for v in alternatives.values()])
        if keep.sum() < 100:
            output.append(row | {"status": "insufficient_shared_support", "shared_pixels": int(keep.sum())})
            continue
        groups = {"shared": keep, "s30_medium_l30_low": keep & (qa_s==2)&(qa_l==1), "both_low": keep & (qa_s<2)&(qa_l<2)}
        data = {}
        for label, support in groups.items():
            if support.sum() < 100:
                continue
            d0, d1 = (r[support]-l_r[support] for r in (official_r, alt["B04"]))
            target = (l_r-official_r)[support]
            anomaly = (alt["B04"]-official_r)[support]
            data[label] = {"pixels": int(support.sum()), "aot_alternate_median": float(np.median(compare["AOT"][support])),
                           "red_mae_official": float(np.abs(d0).mean()), "red_mae_alt": float(np.abs(d1).mean()),
                           "red_mae_projected": float(np.abs((projected-l_r)[support]).mean()),
                           "red_change_to_nir_change_correlation": float(np.corrcoef(anomaly, (alt["B8A"]-official_n)[support])[0,1]),
                           "red_bias_official": float(d0.mean()), "red_bias_alt": float(d1.mean()),
                           "red_alternate_change_correlation_to_needed": float(np.corrcoef(anomaly, target)[0, 1]),
                           "ndvi_mae": {k: float(np.abs(v[support]-reference[support]).mean()) for k,v in alternatives.items()}}
        out = row | {"status": "scored", "strata": data}
        output.append(out)
        saved.append({"area":row["area"],"day":row["day"],**data["shared"]["ndvi_mae"]})
        print(row["area"], row["day"], data["shared"]["pixels"],
              {k: round(v,6) for k,v in data["shared"]["ndvi_mae"].items()}, flush=True)
    write_json(RESULTS / "same_msi_alternate_atmosphere_results.json",
               {"scope": "same Sentinel-2 observations, independent processing, HLS grid and QA support",
                "solar_normalization": "local mean observed Landsat and Sentinel solar zenith approximates operational prescribed location",
                "note": "the convex blend bound uses the Landsat reference for each pixel and is diagnostic only",
                "visible_projection": "align brightness by narrow NIR, then check common sign across the visible bands and use a fixed Angstrom-shaped perturbation",
                "pairs": output})
    pd.DataFrame(saved).to_csv(RESULTS / "same_msi_alternate_atmosphere_dates.csv", index=False,
                               float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "score"))
    collect() if parser.parse_args().mode=="collect" else score()
