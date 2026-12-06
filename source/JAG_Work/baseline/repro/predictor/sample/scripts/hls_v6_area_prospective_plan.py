"""Sign the quality-qualified HLS method and scene list before opening target imagery."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json

from pyproj import Transformer

import hls_v6_area_external as earlier
import hls_v6_area_pan_panel as panel
import hls_v6_area_pan_registered as previous
import hls_v6_area_swir_geometry_weights as geometry
import hls_v6_blend_external as common
import hls_v6_prospective_quality as quality
from hls_v5_products import checksum
from hls_v6_inputs import RESULTS, ROOT, write_json
from scientific_replay import verify_source


OUT = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PLAN.json"
CSV = RESULTS / "PAN_AREA_PROSPECTIVE_PAN_REQUEST.csv"
PROTOCOL = RESULTS / "PAN_AREA_PROSPECTIVE_GEOMETRY_PROTOCOL.md"
ALGORITHM_FILES = (
    "hls_v6_area_average_attribution.py","hls_v6_area_swir_geometry_weights.py","hls_v6_prospective_quality.py",
    "hls_v6_area_pan_scope.py","hls_v6_area_pan_sparse.py","hls_v6_area_pan_common_gain.py",
    "hls_v6_area_geometry_temporal.py","hls_v6_area_prospective_plan.py","hls_v6_area_2026_geometry_qualification.py",
)


def geographic_separation(centers):
    old = panel.known_centers() | json.loads(previous.LOCK.read_bytes())["centers"]
    distances = {a:min(common.GEODESIC.inv(*point,*q)[2]/1000. for q in old.values()) for a,point in centers.items()}
    first,second = centers.values()
    between = common.GEODESIC.inv(*first,*second)[2]/1000.
    if min(distances.values())<150 or between<500:
        raise ValueError("The new geography does not meet the original separation rules")
    return distances,between


def planned_scene(row, center):
    scene = row["landsat_level1_scene"]
    spacecraft, level, wrs, stamp, _, collection, tier = scene.split("_")
    if (spacecraft not in ("LC08","LC09") or (level,collection,tier)!=("L1TP","02","T1")
            or row["day"].replace("-","")!=stamp):
        raise ValueError(f"Not the exact official Landsat C2 Tier 1 source at {row['day']}")
    epsg = int(row["ancillary_qualification"]["hls_grid_epsg"])
    x,y = Transformer.from_crs(4326,epsg,always_xy=True).transform(*center)
    x,y = round(x/15.)*15,round(y/15.)*15
    pan_core = [x-4950,y-4950,x+4950,y+4950]
    take = [x-5100,y-5100,x+5100,y+5100]
    folder = f"https://landsatlook.usgs.gov/data/collection02/level-1/standard/oli-tirs/{stamp[:4]}/{wrs[:3]}/{wrs[3:]}/{scene}/"
    return {k:row[k] for k in ("area","day","landsat","sentinel","landsat_platform","sentinel_platform",
                               "landsat_level1_scene","nominated_gap_minutes")} | {
        "center_lon_lat":center,"pan_epsg":epsg,"pan_bbox":pan_core,"source_clip_bbox":take,
        "b8_expected_filename":scene+"_B8.TIF","mtl_expected_filename":scene+"_MTL.txt",
        "b8_supplier_path":folder+scene+"_B8.TIF","mtl_supplier_path":folder+scene+"_MTL.txt",
        "possible_quadrants_before_reflectance_checks":row["ancillary_qualification"]["possible_held_quadrants"],
        "qa_angle_support_fraction":row["ancillary_qualification"]["joint_clear_angle_area_fraction"],
    }


def make_plan():
    data = json.loads(quality.OUT.read_bytes())
    for name,digest in (data["source_metadata_sha256"] | data["eligibility_manifest_sha256"]).items():
        verify_source(ROOT/name,digest)
    if data["pan_pixels_opened"] or data["target_reflectance_pixels_opened"]:
        raise ValueError("Scene selection must remain blinded")
    ranked = sorted(data["summary"],key=lambda a:(-data["summary"][a]["dates_passing_necessary_masks_and_angles"],a))
    centers = {a:data["centers"][a] for a in ranked[:2]}
    distances,between = geographic_separation(centers)
    before = json.loads(earlier.LOCK.read_bytes())
    brightness = json.loads(previous.LOCK.read_bytes())
    sites = {a:[planned_scene(row,p) for row in data["records"]
                if row["area"]==a and row["ancillary_qualification"].get("possible_held_quadrants",0)>0]
             for a,p in centers.items()}
    if any(len(p)<before["desired_dates_per_region"] for p in sites.values()):
        raise ValueError("The initial mask support must be adequate before choosing the new two regions")
    original_inputs = {a["path"]:a["sha256"] for r in data["records"] for a in r["layers"] if a["status"]=="ok"}
    for path,digest in original_inputs.items():
        verify_source(ROOT/path,digest)
    methodological = ({PROTOCOL.relative_to(ROOT).as_posix():checksum(PROTOCOL)} |
                     {p.relative_to(ROOT).as_posix():checksum(p) for p in (ROOT/"scripts"/n for n in ALGORITHM_FILES)})
    fixed = {k:before[k] for k in ("min_dates_per_region","desired_dates_per_region","donor_budget",
                                   "ndvi_gain_over_official","ndvi_noninferiority_margin","nir_date_win_fraction")}
    controls = sorted(set(brightness["brightness_controls"])| {"published_red", geometry.NEUTRAL,
                      geometry.GEOMETRY_HALF, geometry.ORDINARY, earlier.CANDIDATE})
    return fixed | {"state":"method_and_scene_preregistered_before_pan_and_target_optical_access",
                    "candidate":geometry.PHYSICAL,"centers":centers,"sites":sites,
                    "highest_quality_limited_candidate_dates":{a:len(v) for a,v in sites.items()},
                    "baseline_official":"official", "strongest_same_information_controls":controls,
                    "strongest_control_selected_by_paired_mean_mae_for_each_metric":True,
                    "same_day_downstream_metric":"NIRv","maximum_gap_days_for_temporal_application":60,
                    "pan_photometric_input_trigger":brightness["threshold_before_opening_receiver_labels"],
                    "possible_nonoverlapping_intervals_from_quality_only":{
                        a:data["summary"][a]["possible_clear_nonoverlapping_intervals"] for a in centers},
                    "nearest_used_geography_km":distances,"between_new_geographies_km":between,
                    "raw_pan_and_target_optical_sha256":"pending actual acquisition",
                    "script_and_protocol_sha256":before["script_and_protocol_sha256"]|methodological,
                    "fmask_and_angles_original_crops_sha256":original_inputs,
                    "study_records_sha256":{p.relative_to(ROOT).as_posix():checksum(p) for p in (quality.OUT,earlier.LOCK,previous.LOCK)}}


def csv_fields(row):
    center, bbox = row["center_lon_lat"],row["source_clip_bbox"]
    return { "area":row["area"],"day":row["day"],"landsat_product_id":row["landsat_level1_scene"],
            "hls_l30":row["landsat"],"hls_s30":row["sentinel"],
            "longitude":center[0],"latitude":center[1],"crop_epsg":row["pan_epsg"],
            "crop_left":bbox[0],"crop_bottom":bbox[1],"crop_right":bbox[2],"crop_top":bbox[3],
            "b8_filename":row["b8_expected_filename"],"mtl_filename":row["mtl_expected_filename"],
            "usgs_b8_path":row["b8_supplier_path"],"usgs_mtl_path":row["mtl_supplier_path"]}


def run(verify):
    planned = make_plan()
    records = [csv_fields(row) for region in planned["sites"].values() for row in region]
    contents = StringIO(newline="")
    output = csv.DictWriter(contents,fieldnames=records[0])
    output.writeheader()
    output.writerows(records)
    request = contents.getvalue().encode("utf-8-sig")
    planned["scene_request_csv_sha256"] = sha256(request).hexdigest()
    if verify:
        previous = json.loads(OUT.read_bytes())
        previous.pop("created_in_utc")
        if previous!=planned or CSV.read_bytes()!=request:
            raise ValueError("The original preregistration changed")
        for name,digest in planned["script_and_protocol_sha256"].items():
            verify_source(ROOT/name,digest)
    else:
        if OUT.exists() or (CSV.exists() and CSV.read_bytes()!=request):
            raise FileExistsError("The existing pre-registered scene list is immutable")
        planned["created_in_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = CSV.with_suffix(".part")
        temporary.write_bytes(request)
        temporary.replace(CSV)
        write_json(OUT,planned)
    print(planned["highest_quality_limited_candidate_dates"],checksum(OUT),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
