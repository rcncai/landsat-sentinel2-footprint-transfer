"""Check exact Landsat sampling against a shifted control on development data."""

import json
from statistics import fmean

import pandas as pd

from hls_v6_atmosphere import scene_inputs
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_joint_sampling import EXPANDED,score_case


SHIFTS_M={"actual_wrs":(0,0),"east_half_landsat_pixel":(15,0),"north_half_landsat_pixel":(0,15),
          "east_and_north_half_landsat_pixel":(15,15)}


def main():
    raw=json.loads(EXPANDED.read_bytes())["dates"]
    source={(p["area"],p["day"]):p for p in scene_inputs()}
    alt={(v["area"],v["day"]):v for v in json.loads(
        (RESULTS/"same_msi_alternate_atmosphere_receipts.json").read_bytes())["pairs"]}
    prior=pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    rows=[]
    for r in raw:
        k=r["area"],r["day"]
        models={}
        for name,(dx,dy) in SHIFTS_M.items():
            a=list(r["original_wrs"]["native_wrs_transform"])
            a[2]+=dx
            a[5]+=dy
            candidate=r["original_wrs"]|{"native_wrs_transform":a}
            res=score_case(r,candidate,alt[k],source[k],prior,False)
            models[name]={"n":res["n"],"ndvi_mae":res["direct"]["native_two_band_with_b8a_conserved"]["ndvi_mae"],
                          "red_mae":res["direct"]["native_two_band_with_b8a_conserved"]["red_mae"],
                          "official_for_own_valid_support":res["direct"]["official"]["ndvi_mae"]}
        rows.append({"area":k[0],"date":k[1],"sources":models})
        print(k,{n:round(x["ndvi_mae"],6) for n,x in models.items()},flush=True)
    summary={name:{metric:fmean(r["sources"][name][metric] for r in rows)
                   for metric in ("ndvi_mae","red_mae","official_for_own_valid_support")}
             for name in SHIFTS_M}
    write_json(RESULTS/"native_geometry_shifted_controls.json",
               {"scope":"development geography; no retraining or geographic external scene opened by this script",
                "known_stages":"fixed original WRS position vs 15 meter offsets; no donor fitting",
                "model_shift_xy_m":SHIFTS_M,"all_dates":rows,"mean":summary})
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
