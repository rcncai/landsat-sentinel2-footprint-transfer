"""Screen exact future HLS pairs using the official quality and angle rasters only."""

from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import rasterio
from scipy import ndimage

import hls_v6_area_2026_geometry_qualification as recent
import hls_v6_area_pan_panel as candidates
import hls_v6_area_temporal_coverage as earlier
from hls_v5_products import SIDE, checksum, credentials, crop
from hls_v6_external_geometry_recovery import same_projected_mapping
from hls_v6_inputs import R6, RESULTS, ROOT, write_json
from hls_v6_overlap_transfer import thin
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_PROSPECTIVE_FMASK_COVERAGE.json"
DATA = R6 / "prospective_geometry_qualification"
ANCILLARY = ("Fmask","VZA","SZA")
SOURCE_SCENE_FILES = (earlier.LANDSAT_INDEX, candidates.PAN_IDENTITY, recent.OUT)
ANGLE_FILES = (earlier.ANGLE_INDEX, candidates.ANGLES, recent.ANGLE_INDEX)


def source_rows():
    local, has_sources = {}, {}
    scenarios = {}
    for archive in ANGLE_FILES:
        document = json.loads(archive.read_bytes())
        for name,digest in document["hls_sources"].items():
            if any(name.endswith(f"_{area}.json") for area in recent.AREAS):
                path = ROOT/name
                verify_source(path,digest)
                has_sources[name] = digest
                local.update((r["id"],r) for r in json.loads(path.read_bytes())["records"])
        for area, rows in document["qualified_without_pan_pixels"].items():
            if area in recent.AREAS:
                scenarios.update(((area,r["day"]),r) for r in rows)
    pairs = {}
    for archive in SOURCE_SCENE_FILES:
        document = json.loads(archive.read_bytes())
        entries = document.get("level1_catalogue_candidates",document.get("source_checks"))
        for r in entries:
            key = r["area"],r["day"]
            if key[0] not in recent.AREAS or not r["level1_candidates"]:
                continue
            conditions = scenarios[key]
            if (conditions["landsat"], conditions["sentinel"]) != (r["hls_l30"],r["hls_s30"]):
                raise ValueError(f"The source and angle surveys nominated different pairs at {key}")
            scene = r["level1_candidates"][0]["level1_scene"]
            if not scene.endswith("_T1") or key in pairs:
                raise ValueError(f"An optical platform, quality tier, or date is duplicated at {key}")
            pairs[key] = (conditions | {"landsat_level1_scene":scene},
                          local[r["hls_l30"]], local[r["hls_s30"]])
    return pairs, has_sources


def coverage(record):
    missing = [r["side"]+"/"+r["band"] for r in record["layers"] if r["status"]!="ok"]
    if missing:
        return {"status":"missing_ancillary","missing":missing}
    source, grid, equivalent_headers = {}, None, 0
    for layer in sorted(record["layers"],key=lambda r:r["side"]!="s"):
        path = ROOT/layer["path"]
        verify_source(path,layer["sha256"])
        key = layer["side"],layer["band"]
        with rasterio.open(path) as raster:
            candidate = raster.shape,raster.transform,raster.crs
            if grid is None:
                grid = candidate
            if candidate[:2]!=grid[:2]:
                raise ValueError("Official masks or angles are not on the same pixel grid")
            if candidate[2]!=grid[2]:
                if not same_projected_mapping(candidate[2].to_wkt(),grid[2].to_wkt()):
                    raise ValueError("The two original projections are mathematically different")
                equivalent_headers += 1
            data = raster.read(1)
            source[key] = data if key[1]=="Fmask" else np.where(data!=raster.nodata,data*.01,np.nan)
    s,l = source["s","Fmask"],source["l","Fmask"]
    clear = ((s&63)==0)&((l&63)==0)&((s>>6)<=2)&((l>>6)<=2)
    vs,vl = source["s","VZA"],source["l","VZA"]
    ss,sl = source["s","SZA"],source["l","SZA"]
    match = (vs<=12)&(vl<=12)&(abs(vs-vl)<=6)&(abs(ss-sl)<=6)
    usable = clear&match
    epsg = grid[2].to_epsg()
    if epsg is None:
        tile = record["sentinel"].split(".")[2]
        nominal = (32600 if tile[3]>="N" else 32700)+int(tile[1:3])
        canonical = rasterio.crs.CRS.from_epsg(nominal)
        if not same_projected_mapping(grid[2].to_wkt(),canonical.to_wkt()):
            raise ValueError("The ancillary raster does not use its nominal MGRS UTM projection")
        epsg = nominal
    rr,cc = np.indices(usable.shape)
    q = 2*(rr>=usable.shape[0]//2)+(cc>=usable.shape[1]//2)
    folds = []
    for k in range(4):
        quadrant = q==k
        donors = usable & (ndimage.distance_transform_edt(~quadrant,sampling=30.)>=600.)
        count = int((usable&quadrant).sum())
        source_count = int(len(thin(donors,8)[0])) if donors.any() else 0
        folds.append({"quadrant":k,"receivers_max":count,"donors_max":source_count,
                      "passes_necessary_sample_counts":count>=100 and source_count>=32})
    return {"status":"ok","joint_clear_area_fraction":float(clear.mean()),
            "joint_clear_angle_area_fraction":float(usable.mean()),
            "possible_held_quadrants":sum(r["passes_necessary_sample_counts"] for r in folds),
            "max_receivers_total":int(usable.sum()),"fold_upper_bounds":folds,
            "hls_grid_epsg":epsg,"hls_grid_affine":list(grid[1])[:6],
            "source_headers_with_equivalent_projection":equivalent_headers}


def evaluate_record(row):
    try:
        return coverage(row)
    except ValueError as cause:
        return {"status":"incompatible_native_geometry","detail":str(cause)}


def collect(item, tokens):
    info,l30,s30 = item
    area,day = info["area"],info["day"]
    layers = [crop(area,day,side,band,asset,tokens,destination=DATA,center=recent.AREAS[area],path_root=ROOT)
              for side,asset in (("l",l30),("s",s30)) for band in ANCILLARY]
    row = info | {"layers":layers}
    observed = evaluate_record(row)
    print(area,day,observed["status"],observed.get("possible_held_quadrants"),flush=True)
    return row | {"ancillary_qualification":observed}


def summarize(rows):
    ready = {}
    for area in recent.AREAS:
        examples = [r for r in rows if r["area"]==area]
        qualified = [r for r in examples if r["ancillary_qualification"].get("possible_held_quadrants",0)>0]
        ready[area] = {"registered_metadata_candidates":len(examples),
                       "ancillary_layers_successfully_read_on_dates":sum(r["ancillary_qualification"]["status"]=="ok" for r in examples),
                       "dates_passing_necessary_masks_and_angles":len(qualified),
                       "dates":sorted(r["day"] for r in qualified),
                       "possible_clear_nonoverlapping_intervals":earlier.chronological([r["day"] for r in qualified])}
    return ready


def run(summary_only=False):
    agenda, hashes = source_rows()
    existing = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if summary_only:
        if existing is None:
            raise FileNotFoundError(OUT)
        rows = [r | {"ancillary_qualification":evaluate_record(r)} for r in existing["records"]]
        if rows!=existing["records"] or summarize(rows)!=existing["summary"]:
            raise ValueError("Stored original masks and angles differ from the coverage report")
        print(existing["summary"],flush=True)
        return
    plans = {(r["area"],r["day"]):(r["landsat"],r["sentinel"],r["landsat_level1_scene"])
             for r,_,_ in agenda.values()}
    received = ({(r["area"],r["day"]):(r["landsat"],r["sentinel"],r["landsat_level1_scene"])
                 for r in existing["records"]} if existing else {})
    if existing and received==plans and all(a["status"]=="ok" and (ROOT/a["path"]).is_file()
                                            for r in existing["records"] for a in r["layers"]):
        rows = [r | {"ancillary_qualification":evaluate_record(r)} for r in existing["records"]]
    else:
        DATA.mkdir(parents=True,exist_ok=True)
        work = [agenda[key] for key in sorted(agenda)]
        tokens = credentials([(r["day"],r["nominated_gap_minutes"],l,s) for r,l,s in work])
        with ThreadPoolExecutor(max_workers=9) as pool:
            jobs = [pool.submit(collect, item, tokens) for item in work]
            rows = [job.result() for job in jobs]
    counts = summarize(rows)
    write_json(OUT,{"scope":"exact new regions and dates; only the original Fmask, VZA and SZA were cropped",
                    "pan_pixels_opened":0,"target_reflectance_pixels_opened":0,"original_window_pixels_per_side":SIDE,
                    "upper_bounds_ignore_reflectance_vegetation_and_pan_availability":True,"centers":recent.AREAS,
                    "eligibility_manifest_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in (*SOURCE_SCENE_FILES,*ANGLE_FILES)},
                    "source_metadata_sha256":hashes, "summary":counts,"records":rows})
    print(counts,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only",action="store_true")
    run(parser.parse_args().summary_only)
