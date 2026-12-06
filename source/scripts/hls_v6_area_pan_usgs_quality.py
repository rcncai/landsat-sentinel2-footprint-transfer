"""Read independent USGS Level-2 QA at major and quiet HLS residual examples."""

from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import urlsplit

import requests

import hls_v6_area_external as area
import hls_v6_blend_external as blend
from hls_v5_products import crop, checksum
from hls_v6_inputs import R6, RESULTS, ROOT, write_json


OUT=RESULTS/"PAN_AREA_PAN_USGS_L2_AUDIT_INPUTS.json"
DEST=R6/"pan_area_usgs_qa"
NAMED={
    (blend.EXT,blend.LOCK,blend.HLS):[
        ("iowa_corn_belt","2024-07-04"),("iowa_corn_belt","2024-09-07"),
        ("lublin_upland","2024-08-23"),("lublin_upland","2024-09-07")],
    (area.EXT,area.LOCK,area.HLS):[
        ("hokkaido_tokachi","2023-06-01"),("hokkaido_tokachi","2023-06-26"),
        ("sacramento_valley","2024-05-08"),("sacramento_valley","2024-09-05")],
}
ASSETS=("qa_pixel","qa_aerosol","nir08")
DOCUMENTATION="https://www.usgs.gov/landsat-missions/landsat-collection-2-quality-assessment-bands"


def run():
    DEST.mkdir(exist_ok=True)
    cases=[]
    for (folder,freeze,manifest),expected in NAMED.items():
        register=json.loads(freeze.read_bytes())
        origins=json.loads(manifest.read_bytes())
        if origins["freeze_sha256"]!=checksum(freeze):
            raise ValueError("Different primary sources in the high-residual audit")
        for k,d in expected:
            match=next(r for r in origins["dates"] if r["area"]==k and r["day"]==d)
            static=folder/"spatial"/f"{k}_{d}_landsat_stac.json"
            original=json.loads(static.read_bytes())
            if original["id"]!=match["wrs"]["landsat_c2"]:
                raise ValueError("A matching acquisition must use the actual native Landsat Level-2 source")
            cases.append((k,d,original,register["centers"][k],match["true_granule_gap_minutes"],checksum(static)))
    accounts={}
    for k,d,x,center,t,h in cases:
        for name in ASSETS:
            u=urlsplit(x["assets"][name]["href"])
            account=(u.netloc.split(".")[0],u.path.split("/")[1])
            if account not in accounts:
                endpoint="https://planetarycomputer.microsoft.com/api/sas/v1/token/"+"/".join(account)
                with requests.get(endpoint,timeout=(8,15)) as req:
                    req.raise_for_status()
                    accounts[account]=req.json()["token"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        tasks=[(k,d,x,t,h,[pool.submit(crop,k,d,"l",b,x,accounts,destination=DEST,center=center,path_root=ROOT,
                                        window_size=192) for b in ASSETS])
               for k,d,x,center,t,h in cases]
        sample=[]
        for k,d,entry,gap,h,receipt in tasks:
            output=[r.result() for r in receipt]
            print(k,d, {r["band"]:r["status"] for r in output},flush=True)
            sample.append({"area":k,"day":d,"native_l2_scene":entry["id"],"minutes_from_sentinel":gap,
                           "native_l2_source_stac_sha256":h,"sources":output})
    write_json(OUT,{"scope":"eight previously scored scenes; diagnostics of alternative processing, not the independent HLS reference",
                   "source_doc":DOCUMENTATION,"examples":sample})


if __name__=="__main__":
    run()
