"""Audit short cross-sensor HLS jumps with independent PhenoCam observations."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date
from urllib.parse import urlsplit
import json

import numpy as np
import pandas as pd
import rasterio
import requests
from shapely.geometry import Point,shape

from hls_v5_bandpass import SHIFTS,ndvi
from hls_v5_observable_test import closest_published
from hls_v5_products import checksum,crop
from hls_v6_inputs import HLS,R6,RESULTS,ROOT,write_json
from scientific_replay import verify_source


SITES = {"konz":("NEON.D06.KONZ.DP1.00042","GR",(-96.56309,39.10077)),
         "cper":("NEON.D10.CPER.DP1.00033","GR",(-104.74560,40.81553)),
         "harv":("harvard","DB",(-72.17150,42.53780))}
CORE = {"l":("B04","B05","Fmask"),"s":("B04","B8A","Fmask")}
RAW = R6/"phenocam_application"
PLAN = RESULTS/"phenology_application_selection.json"


def camera_download():
    RAW.mkdir(exist_ok=True)
    receipts = []
    for area,(site,cover,location) in SITES.items():
        name = f"{site}_{cover}_1000_1day.csv"
        address = f"https://phenocam.nau.edu/data/archive/{site}/ROI/{name}"
        path = RAW/name
        if not path.is_file():
            with requests.get(address,timeout=(8,20),stream=True) as reply:
                reply.raise_for_status()
                data = reply.raw.read(3_000_001)
            if len(data)>3_000_000 or not data.startswith(b"#"):
                raise ValueError(f"{site}: unexpected camera daily product")
            path.write_bytes(data)
        header = path.read_text(encoding="utf8").splitlines()[:13]
        coords = {key:float(line.removeprefix(f"# {key}: ").strip()) for key in ("Lat","Lon")
                  for line in header if line.startswith(f"# {key}: ")}
        if not np.allclose([coords["Lon"],coords["Lat"]],location,atol=1e-6,rtol=0):
            raise ValueError(f"{site}: source camera coordinates changed")
        tab = pd.read_csv(path,comment="#")
        receipts.append({"area":area,"site":site,"cover":cover,"coords":location,
                         "path":path.relative_to(ROOT).as_posix(),"sha256":checksum(path),"source":address,
                         "columns":list(tab.columns),"source_date_min":str(tab["date"].min()),
                         "source_date_max":str(tab["date"].max()),"daily_rows":len(tab)})
        print(site,len(tab),tab["date"].min(),tab["date"].max(),flush=True)
    write_json(RESULTS/"phenology_independent_camera_receipts.json",{"cameras":receipts})


def index_products(area):
    records = json.loads((R6/f"stac_dev_{area}.json").read_bytes())["records"]
    center = Point(*SITES[area][2])
    sources = {}
    for item in records:
        if item["collection"] not in HLS or not item["id"].endswith(".v2.0"):
            continue
        props = item["properties"]
        side = "l" if item["collection"]==HLS[0] else "s"
        if side=="s" and props["platform"] not in ("sentinel-2a","sentinel-2b"):
            continue
        timestamp = props["datetime"]
        day = date.fromisoformat(timestamp[:10])
        cloud = props.get("eo:cloud_cover")
        if (cloud is None or not 0 <= cloud <= 70 or day.year not in (2023,2024)
                or not 4 <= day.month <= 10 or set(CORE[side])-item["assets"].keys()
                or not shape(item["geometry"]).covers(center)):
            continue
        key = day,side
        if key not in sources or (cloud,item["id"]) < (sources[key]["properties"]["eo:cloud_cover"],sources[key]["id"]):
            sources[key] = item
    return sources


def selection():
    if PLAN.is_file():
        selected = json.loads(PLAN.read_bytes())
        print({area:(len(v["triplets"]),len(v["scenes"])) for area,v in selected["sites"].items()})
        return selected
    allsites = {}
    for area in SITES:
        index = index_products(area)
        by_side = {s:sorted(k for k in index if k[1]==s) for s in CORE}
        pool = defaultdict(list)
        for day,side in sorted(index):
            ref = "s" if side=="l" else "l"
            left = max((key for key in by_side[ref] if 1 <= (day-key[0]).days <= 6),default=None)
            right = min((key for key in by_side[ref] if 1 <= (key[0]-day).days <= 6),default=None)
            if not left or not right:
                continue
            triple = left,(day,side),right
            clouds = [index[k]["properties"]["eo:cloud_cover"] for k in triple]
            priority = (max(clouds),sum(clouds),(right[0]-left[0]).days,index[day,side]["id"])
            pool[day.year,day.month,side].append((priority,triple))
        chosen = [triple for candidates in pool.values() for _,triple in sorted(candidates)[:2]]
        included = set(k for triple in chosen for k in triple)
        match = [d for d,s in sorted(index) if s=="l" and (d,"s") in index]
        for day in match:
            other = [index[day,side] for side in CORE]
            when = [pd.Timestamp(x["properties"]["datetime"]) for x in other]
            if abs((when[0]-when[1]).total_seconds()) <= 2700:
                included.update((day,side) for side in CORE)
        allsites[area] = {"triplets":[[[str(d),s] for d,s in tri] for tri in sorted(chosen)],
                         "scenes":[[str(d),s,index[d,s]["id"]] for d,s in sorted(included)],
                         "optical_candidates":len(index),
                         "primary_coord":SITES[area][2]}
    selected = {"protocol_sha256":checksum(RESULTS/"PHENOLOGY_APPLICATION_PROTOCOL.md"),
                "selection_rule":"two per calendar month, year and middle sensor; rank by lowest worst and sum of three scene cloud percentages",
                "sites":allsites}
    write_json(PLAN,selected)
    print({area:(len(v["triplets"]),len(v["scenes"])) for area,v in allsites.items()})
    return selected


def get_tokens(scenes):
    credentials = {}
    for _,_,side,item in scenes:
        for band in CORE[side]:
            address = urlsplit(item["assets"][band]["href"])
            key = address.netloc.split(".")[0],address.path.split("/")[1]
            if key not in credentials:
                with requests.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{key[0]}/{key[1]}",
                                  timeout=(8,15)) as response:
                    response.raise_for_status()
                    credentials[key] = response.json()["token"]
    return credentials


def collect():
    RAW.mkdir(exist_ok=True)
    selection_data = selection()
    scenes = []
    for area, planned in selection_data["sites"].items():
        index = index_products(area)
        for date_text,side,item_id in planned["scenes"]:
            item = index[date.fromisoformat(date_text),side]
            if item["id"] != item_id:
                raise ValueError("Source selection changed after manifest freeze")
            scenes.append((area,date_text,side,item))
    access = get_tokens(scenes)

    def read_scene(scene):
        area,day,side,item = scene
        layers = [crop(area,day,side,b,item,access,destination=RAW,center=SITES[area][2],
                       path_root=ROOT,window_size=5) for b in CORE[side]]
        return {"area":area,"day":day,"side":side,"item":item["id"],"platform":item["properties"]["platform"],
                "utc":item["properties"]["datetime"],"layers":layers,
                "status":"ok" if all(x["status"]=="ok" for x in layers) else "incomplete"}

    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        pending = [pool.submit(read_scene,args) for args in scenes]
        for f in as_completed(pending):
            rows.append(f.result())
            if len(rows)%12 == 0:
                print("Scenes complete",len(rows),"/",len(scenes),
                      "valid",sum(x["status"]=="ok" for x in rows),flush=True)
                write_json(RESULTS/"phenology_hls_scenes_receipts.json",
                           {"scenes":sorted(rows,key=lambda x:(x["area"],x["day"],x["side"]))})
    write_json(RESULTS/"phenology_hls_scenes_receipts.json",
               {"scenes":sorted(rows,key=lambda x:(x["area"],x["day"],x["side"]))})


def circle(row, radius):
    values, grid = {}, None
    for layer in row["layers"]:
        local = ROOT/layer["path"]
        verify_source(local,layer["sha256"])
        with rasterio.open(local) as r:
            current = r.shape,r.transform,r.crs
            if grid is not None and current != grid:
                raise ValueError("Remote HLS layers do not use identical footprints")
            grid = current
            data = r.read(1)
            mid = data.shape[0]//2
            cut = slice(mid-radius,mid+radius+1)
            values[layer["band"]] = data[cut,cut]
    red,nir,quality = (values[b] for b in CORE[row["side"]])
    valid = ((quality&63)==0)&((quality>>6)<=2)&(red>0)&(nir>0)&(red<=10000)&(nir<=10000)
    count = int(valid.sum())
    if count < (5 if radius==1 else 13):
        return None
    r,n = np.median(red[valid])*.0001,np.median(nir[valid])*.0001
    return float(r),float(n),count


def camera_source(record):
    original = ROOT/record["path"]
    if original.is_file():
        verify_source(original, record["sha256"])
        return original
    index = json.loads((RAW/"REVIEW_CAMERA_CROPS.json").read_bytes())
    receipt = index[original.name]
    if receipt["original_sha256"] != record["sha256"] or receipt["dates"] != ["2023-01-01", "2024-12-31"]:
        raise ValueError("Camera review crop is not anchored to the original source and fixed years")
    path = RAW/receipt["path"]
    verify_source(path, receipt["sha256"])
    return path


def daily_gcc(references):
    result = {}
    for x in references:
        frame = pd.read_csv(camera_source(x),comment="#")
        frame.columns = frame.columns.str.strip()
        flagged = (frame["outlierflag_gcc_90"].eq(1) | frame["snow_flag"].eq(1))
        ok = frame["image_count"].ge(6)&frame["gcc_90"].between(.15,.68)&~flagged
        result[x["area"]] = frame.loc[ok].set_index("date")["gcc_90"].to_dict()
    return result


def current_series(items, radius, prior):
    allrows = defaultdict(dict)
    for row in items:
        if row["status"]!="ok":
            continue
        observations = circle(row,radius)
        if observations is None:
            continue
        r,n,support = observations
        vi = float(ndvi(r,n))
        alternate = vi
        native = r,n
        if row["side"] == "s":
            if row["platform"] not in ("sentinel-2a","sentinel-2b"):
                raise ValueError(f"Unsupported historical Sentinel family {row['platform']}")
            label = "Sentinel-2A" if row["platform"].endswith("2a") else "Sentinel-2B"
            (ar,br),(an,bn) = SHIFTS[label]
            rr,nn = (r-br)/ar,(n-bn)/an
            native = rr,nn
            target = pd.DataFrame({"msi_red":[rr],"msi_nir":[nn],"hls_nir":[n],"msi_ndvi":[float(ndvi(rr,nn))]})
            _,prediction,*_ = closest_published(prior[prior.sensor.eq(label)],target)
            alternate = float(np.asarray(prediction)[0])
        allrows[row["area"]][row["day"],row["side"]] = {
            "vi":vi,"published":alternate,"n":support,"utc":row["utc"],
            "red_nir":[r,n],"nadir_native_red_nir":list(native)}
    return allrows


def tra_past_only(group, cutoff, event, current):
    history = {side:sorted((date.fromisoformat(d),v) for (d,s),v in group.items()
                           if s==side and 0 < (event-date.fromisoformat(d)).days <= cutoff)
               for side in CORE}
    measured, synthetic = [],[]
    dates_l = [day for day,_ in history["l"]]
    for day,s in history["s"]:
        index = bisect_left(dates_l,day)
        neighbors = [history["l"][idx] for idx in range(max(index-1,0),min(index+2,len(dates_l)))]
        closest = min(neighbors,key=lambda r:abs((r[0]-day).days),default=None)
        if closest and abs((closest[0]-day).days)<=1:
            measured.append((s["nadir_native_red_nir"],closest[1]["red_nir"]))
        elif 0<index<len(dates_l):
            left,right = dates_l[index-1],dates_l[index]
            p,q = (day-left).days,(right-day).days
            if p<=16 and q<=16:
                left_z = np.array(history["l"][index-1][1]["red_nir"])
                right_z = np.array(history["l"][index][1]["red_nir"])
                synthetic.append((s["nadir_native_red_nir"],(q*left_z+p*right_z)/(q+p)))
    samples = measured if len(measured)>=4 else measured+synthetic
    if len(samples)<4:
        return current["vi"],len(measured),len(synthetic),False
    source,target = (np.array(x) for x in zip(*samples,strict=True))
    estimates = []
    for b,u in enumerate(current["nadir_native_red_nir"]):
        if np.ptp(source[:,b]) <= .001:
            estimates.append(current["red_nir"][b])
            continue
        slope,offset = np.polyfit(source[:,b],target[:,b],1)
        scaled = u*slope+offset
        estimates.append(scaled if 0 < scaled <= 1 else current["red_nir"][b])
    return float(ndvi(*estimates)),len(measured),len(synthetic),True


def observed_false_alert(estimate,left,right):
    offsets = estimate-left,estimate-right
    return bool(abs(right-left)<=.03 and (min(offsets)>=.03 or max(offsets)<=-.03))


def counters(group, triplets, camera):
    history = []
    for d,side in sorted(group):
        if side=="l" and (d,"s") in group:
            l,s = group[d,"l"],group[d,"s"]
            minutes = abs((pd.Timestamp(l["utc"])-pd.Timestamp(s["utc"])).total_seconds())/60
            if minutes <= 45:
                history.append((date.fromisoformat(d),l["vi"]-s["vi"]))
    done = []
    for dates in triplets:
        keys = [tuple(x) for x in dates]
        if any(k not in group or k[0] not in camera for k in keys):
            continue
        g = [camera[d] for d,_ in keys]
        actual = [group[k] for k in keys]
        t = date.fromisoformat(keys[1][0])
        side = keys[1][1]
        prior = [z for z in history if 0 < (t-z[0]).days <= 240]
        history_offset = float(np.median([delta for _,delta in prior])) if prior else 0.
        before = [(date.fromisoformat(d),v["vi"]) for (d,s),v in group.items() if s==side
                  and 1 <= (t-date.fromisoformat(d)).days <= 16]
        earlier = sorted(before)[-2:]
        o = actual[1]["vi"]
        trajectory = o
        if earlier:
            distance = (t-earlier[-1][0]).days
            trend = 0.
            if len(earlier)>1:
                elapsed = (earlier[-1][0]-earlier[-2][0]).days
                trend = np.clip((earlier[-1][1]-earlier[-2][1])/elapsed,-.025,.025)
            trajectory = float(np.clip(earlier[-1][1]+distance*trend,-1,1))
        cross = o + history_offset if side=="s" else o
        advanced = tra_past_only(group,730,t,actual[1]) if side=="s" else (o,0,0,False)
        alternatives = {"official":o,"published_refitted":actual[1]["published"],
                        "causal_same_family_extrapolation":trajectory,
                        "causal_paired_offset":cross,"causal_half_smoothing":.5*(o+trajectory),
                        "causal_roi_tra_adaptation":advanced[0]}
        left,right = actual[0]["vi"],actual[2]["vi"]
        if max(g)-min(g)<=.008:
            phase = "stable"
        elif ((g[0]<=g[1]<=g[2]) or (g[2]<=g[1]<=g[0])) and abs(g[2]-g[0])>=.012:
            phase = "changing"
        else:
            continue
        peer = group.get((keys[1][0],keys[0][1]))
        record = {"dates":keys,"camera_gcc":g,"status":phase,"past_same_day_pairs":len(prior),
                  "past_same_family_visits":len(earlier),"raw_hls":[v["vi"] for v in actual],
                  "causal_tra_previous_observed_and_interpolated":[advanced[1],advanced[2]],
                  "causal_tra_fitted":advanced[3],"prediction":{}}
        if peer is not None and abs((pd.Timestamp(peer["utc"])-pd.Timestamp(actual[1]["utc"])).total_seconds()) <= 2700:
            record["same_day_same_family_center"] = peer["vi"]
        for name,estimate in alternatives.items():
            to_left = estimate-left
            record["prediction"][name] = {"middle_ndvi":estimate,
                                          "stable_false_alert":observed_false_alert(estimate,left,right),
                                          "true_change_direction":bool(np.sign(estimate-left)==np.sign(g[2]-g[0])),
                                          "true_change_alert":bool(np.sign(to_left)==np.sign(g[2]-g[0]) and abs(to_left)>=.03)}
        done.append(record)
    return done


def negative_control(scenes,camera):
    unchanged = []
    for side in CORE:
        days = sorted(d for d,s in scenes if s==side and d in camera)
        for left,mid,right in zip(days,days[1:],days[2:]):
            gaps = [(date.fromisoformat(b)-date.fromisoformat(a)).days for a,b in ((left,mid),(mid,right))]
            if max(gaps)>6 or max(camera[d] for d in (left,mid,right))-min(camera[d] for d in (left,mid,right))>.008:
                continue
            values = [scenes[d,side]["vi"] for d in (left,mid,right)]
            unchanged.append({"side":side,"center":mid,"n":len(values),
                              "false_alert":observed_false_alert(values[1],values[0],values[2])})
    return unchanged


def summarize(events):
    run = {}
    for phase,values in (("stable",("stable_false_alert",)),("changing",("true_change_direction","true_change_alert"))):
        count = [r for r in events if r["status"]==phase]
        baseline = next((r["prediction"] for r in count),{})
        run[phase] = {"n":len(count),"methods":{m:{key:sum(r["prediction"][m][key] for r in count)
                                                  for key in values} for m in baseline}}
    return run


def score():
    selected = selection()
    cameras = daily_gcc(json.loads((RESULTS/"phenology_independent_camera_receipts.json").read_bytes())["cameras"])
    source = json.loads((RESULTS/"phenology_hls_scenes_receipts.json").read_bytes())["scenes"]
    if len(source) != sum(len(v["scenes"]) for v in selected["sites"].values()):
        raise ValueError("Wait for all fixed optical scene requests to return before calculating formal diagnostic")
    prior = pd.read_csv(ROOT/"results/hls_bandpass_v5/grassland_paired_spectra.csv")
    dimensions = {}
    for radius in (1,2):
        data = current_series(source,radius,prior)
        parts = {}
        for area,plan in selected["sites"].items():
            events = counters(data[area],plan["triplets"],cameras[area])
            parts[area] = {"n_clear_satellite_observations":len(data[area]),"result":summarize(events),
                           "score_by_year":{y:summarize([e for e in events if e["dates"][1][0][:4]==y]) for y in ("2023","2024")},
                           "same_sensor_negative_control":negative_control(data[area],cameras[area]),
                           "events":events}
        dimensions[f"{2*radius+1}x{2*radius+1}"] = parts
    write_json(RESULTS/"phenology_real_application_diagnostic.json",
               {"stage":"independent camera diagnostic and ordinary methods on development sites only",
                "camera_quality":"Provisional sources supply NA snow and outlier flags. Uses the prespecified six-image minimum, finite GCC and HLS Fmask.",
                "tra_comparator":"Causal ROI-scale adaptation of Shang and Zhu (2019); no future data or 3x3 temporal-pixel fallback.",
                "supports":dimensions})
    print(json.dumps({k:{area:r["result"] for area,r in part.items()} for k,part in dimensions.items()},
                     indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("camera","plan","collect","score"))
    setting = parser.parse_args()
    {"camera":camera_download,"plan":selection,"collect":collect,"score":score}[setting.action]()
