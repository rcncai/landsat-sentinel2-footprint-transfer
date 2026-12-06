"""Audit the new terrain and viewing-geometry results from retained source arrays."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from hls_v5_products import checksum
from hls_v6_airborne_response_score import index_values, integrate, load_airborne, overlap_matrix
from hls_v6_bioscape_geometry_attribution import OUTPUT as ATTRIBUTION, PIXELS, PROTOCOL
from hls_v6_bioscape_hls_witness import read
from hls_v6_bioscape_observables import OBS, OUT
from hls_v6_bioscape_terrain_transfer import OUTPUT as TERRAIN, TERRAIN as DEM_MANIFEST
from hls_v6_inputs import ROOT, write_json
from hls_v6_pareto_case import asset
from hls_v6_shift_multidate_witness import RAW, RESULT, evaluation
from scientific_replay import verify_source


AUDIT = OUT/"BIOSCAPE_AND_SHIFT_RELIEF_REPLAY.json"


def angle_sources():
    rows = {}
    for r in read(OBS)["records"]:
        path = ROOT/r["path"]
        verify_source(path,r["sha256"])
        with np.load(path,allow_pickle=False) as frame:
            az = np.deg2rad(frame["aspect"])
            sl = np.deg2rad(frame["slope"])
            va = np.deg2rad(frame["to_sun_azimuth"])
            ve = np.deg2rad(frame["to_sun_zenith"])
            surface = np.stack((np.sin(az)*np.sin(sl),np.cos(az)*np.sin(sl),np.cos(sl)))
            beam = np.stack((np.sin(va)*np.sin(ve),np.cos(va)*np.sin(ve),np.cos(ve)))
            cos_sourced = frame["cosine_i"]
            np.testing.assert_allclose(np.sum(surface*beam,axis=0),cos_sourced,rtol=0,atol=3e-7,equal_nan=True)
            direct = (frame["line"]>0)&(frame["sample"]>0)
            assert direct.sum()==r["direct_glt_pixels"]
        rows[r["identifier"]] = int(direct.sum())
    return rows


def attribution_check():
    report = read(ATTRIBUTION)
    verify_source(PROTOCOL,report["protocol_sha256"])
    verify_source(PIXELS,report["table"]["sha256"])
    tab = pd.read_csv(PIXELS)
    recomputed = 0
    for item in report["cases"]:
        case = tab[tab.case==item["identifier"]]
        assert len(case)==item["n_common"] and not case.duplicated(["row","column"]).any()
        score_check = {"all":np.full(len(case),True),"vegetation":case.vegetation==1,"slope20":case.slope_deg>=20}
        for product,values in item["metrics"].items():
            current = index_values(case[f"{product}_red"].to_numpy(),case[f"{product}_nir"].to_numpy())
            for k,hold in score_check.items():
                for method,expected in values[k].items():
                    reference = index_values(case[f"{product}_{method}_red"].to_numpy(),case[f"{product}_{method}_nir"].to_numpy())
                    d = (current-reference)[hold]
                    assert len(d)==expected["n"]
                    if len(d):
                        np.testing.assert_allclose(np.mean(abs(d),axis=0),[expected[b]["mae"] for b in ("red","nir","ndvi","nirv")],atol=1e-12,rtol=0.)
                    recomputed += 1
    return tab,recomputed


def terrain_check(tab):
    configs = read(TERRAIN)
    verify_source(DEM_MANIFEST,configs["source_manifest_sha256"])
    updated = 0
    for item in configs["cases"]:
        reference = ROOT/item["raster"]["path"]
        verify_source(reference,item["raster"]["sha256"])
        with rasterio.open(reference) as f:
            slope, factor, l, air, raw, detail, terrain, joined = f.read(masked=True).filled(np.nan)
        visible = np.isfinite(factor)
        assert visible.sum()==item["common_valid_cells"]
        np.testing.assert_allclose(terrain[visible],(raw*factor)[visible],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(joined[visible],(detail*factor)[visible],atol=1e-12,rtol=0.)
        case = tab[tab.case==item["identifier"]]
        veg = np.zeros(visible.shape,dtype=bool)
        veg[case.row.to_numpy(),case.column.to_numpy()] = case.vegetation.to_numpy()==1
        for name,ref in (("l30",l),("independent_airborne_reference",air)):
            for method,layer in (("official_s30",raw),("b08_detail",detail),("terrain_transfer_only",terrain),("b08_detail_plus_terrain_transfer",joined)):
                for subgroup,selected in (("all",visible),("vegetation",visible&veg),("steep_vegetation",visible&veg&(slope>=20.))):
                    q = item["scores"][name][method][subgroup]
                    assert q["n"]==selected.sum()
                    if selected.any():
                        np.testing.assert_allclose(np.mean(abs(layer[selected]-ref[selected])),q["nir"]["mae"],atol=1e-12,rtol=0.)
                    updated += 1
    return updated


def shift_check():
    prepared = read(RESULT)
    verify_source(RAW,prepared["raw_receipt_sha256"])
    reported = {r["identifier"]:r for r in prepared["cases"]}
    classes = {}
    for record in read(RAW)["records"]:
        outcome = evaluation(record)
        key = record["case"]["identifier"]
        assert outcome==reported[key]
        source = record["satellite"]
        qa,grid = asset(source["layers"],source["side"],"Fmask")
        spectral,air = load_airborne(record["airborne"])
        source_valid = np.isfinite(integrate(overlap_matrix(air,grid),spectral["Landsat-8:B5"],grid[0]))
        flags = np.nan_to_num(qa,nan=255).astype(int)[source_valid].tolist()
        classes[key] = {"observed_aircraft_pixels":int(source_valid.sum()),"observed_fmask_values":dict(Counter(flags)),
                        "observed_common_clear_pixels":outcome["all"]["n"]}
    return classes


def run():
    direct = angle_sources()
    cells, geometry_scores = attribution_check()
    geotiff_scores = terrain_check(cells)
    timeframe = shift_check()
    write_json(AUDIT,{"scope":"Independent technical replay of the new atmospheric and spatial reanalysis only",
                      "measured_direct_angle_pixels":direct,"recomputed_geometry_metric_groups":geometry_scores,
                      "recomputed_terrain_geotiff_metric_groups":geotiff_scores,"confirmed_same_day_shift_observations":timeframe,
                      "code_sha256":checksum(Path(__file__)),"input_sha256":{p.name:checksum(p) for p in (OBS,ATTRIBUTION,TERRAIN,RESULT)}})
    print("Verified",sum(direct.values()),"original observed angle pixels,",geometry_scores,"geometry groups and",geotiff_scores,"terrain groups",flush=True)


if __name__=="__main__":
    run()
