"""Issue dated NIRv GeoTIFFs and compare the prior threshold against identical inputs."""

import json
from unittest.mock import patch

from affine import Affine
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.crs import CRS

import hls_v6_area_nirv_component_experiment as components
import hls_v6_area_pan_common_gain as common
import hls_v6_area_pan_scope as scope
import hls_v6_area_temporal_headroom as evidence
import hls_v6_area_temporal_pan_trigger as trigger
import hls_v6_paired_native_statistics as stats
from hls_v6_inputs import RESULTS,ROOT,write_json
from hls_v6_pareto_case import write_raster


OUTPUT = RESULTS / "PAN_AREA_TEMPORAL_PRODUCT_EVIDENCE.json"
MAPS = RESULTS / "pan_area_temporal_products"
FIGURE = RESULTS / "figures" / "area_pan_temporal_nirv_changes.png"
SCENES = (("hokkaido_tokachi","2023-06-01","2023-06-26"),("iowa_corn_belt","2024-07-04","2024-07-12"))
LABELS = ("Actual Landsat change","Official HLS","Frozen area method","Area + triggered PAN","Error reduction vs area")
METRICS = ("mae","direction_disagreement_fraction")
NAMES = {"hokkaido_tokachi":"Tokachi","iowa_corn_belt":"Iowa"}


def paired_statistics():
    diag=json.loads(evidence.OUT.read_bytes())
    flagged=json.loads(trigger.OUT.read_bytes())
    variants=json.loads(components.OUT.read_bytes())
    key=lambda r:(r["area"],*r["dates"])
    valid={tuple(k) for k in diag["disjoint_keys"]}
    base={key(r):r["estimates"]["all"]["scores"] for r in variants["paired"]}
    table=[]
    for r in flagged["comparisons"]:
        date_key=key(r)
        if date_key not in valid:
            continue
        methods=base[date_key] | {k:{m:r[k][m] for m in METRICS} for k in trigger.CANDIDATES}
        methods["frozen_area"]={m:r["area_before_extra_gain"][m] for m in METRICS}
        anchor=methods[common.RAW]
        methods={k:{m:anchor[m] if abs(v[m]-anchor[m])<=1e-12 else v[m] for m in METRICS}
                 for k,v in methods.items()}
        table.append({"area":r["area"],"dates":r["dates"],"scores":methods})
    with patch.multiple(stats,CANDIDATE=common.RAW,METRICS=METRICS):
        paired=stats.robust_summary(table)
    return table,paired


def original_sources():
    report=json.loads(scope.OUT.read_bytes())
    witness={(r["area"],r["day"]):r for r in report["rows"]}
    required={(a,d) for a,d1,d2 in SCENES for d in (d1,d2)}
    records={}
    for _,_,cases,geo,rows in evidence.panels():
        for row in rows:
            k=row["area"],row["day"]
            if k not in required:
                continue
            source=row["site"],row["day"]
            tag=":".join(source)
            prep={"directions":geo["measured"][tag],"pan":geo["source_crops"][tag],"green":geo["green"][tag]}
            raw=evidence.scene(cases[source],row,prep["directions"])
            altered=raw
            if witness[k]["relative_discrepancy_scope_indicator"]>report["prior_hls_nominal_relative_difference"]:
                altered=trigger.transfer(cases[source],row,prep,witness[k],raw)[common.RAW]
            records[k]=raw,altered
    return records


def product(site,d1,d2,inputs):
    (first,corrected1),(second,corrected2)=(inputs[site,d] for d in (d1,d2))
    a,b,uid,count=evidence.aggregate(first,second)
    c,d,upper,count2=evidence.aggregate(corrected1,corrected2)
    np.testing.assert_array_equal(uid,upper)
    assert count==count2
    changes=b-a
    improved=(d-c)[:,2]
    references,official,area=changes[:,:3].T
    fields=np.column_stack((references,official,area,improved,abs(area-references)-abs(improved-references)))
    x,y=uid//1_000_000,uid%1_000_000
    width,height=int(np.ptp(x))+1,int(np.ptp(y))+1
    template=np.full((len(LABELS),height,width),-9999.,dtype=float)
    template[:,y.max()-y,x-x.min()]=fields.T
    frame=Affine(90,0,int(x.min())*90,0,-90,(int(y.max())+1)*90)
    receipt=write_raster(MAPS/f"{site}_{d1}_{d2}_NIRv_change.tif",
                         ((height,width),frame,CRS.from_wkt(first["crs"])),template,LABELS)
    gains={name:float(np.mean(abs(data-references)))
           for name,data in (("official",official),("area",area),("area_with_pan_trigger",improved))}
    return {"area":site,"dates":[d1,d2],"90m_cells":len(uid),"same_date_pixels":count,
            "source":"native two-epoch satellite products and archived receiving support","scored_maes":gains,"raster":receipt}


def figure(products):
    canvas,axes=plt.subplots(len(products),len(LABELS),figsize=(12,6.6),layout="constrained",squeeze=False)
    for i,r in enumerate(products):
        with rasterio.open(ROOT/r["raster"]["path"]) as source:
            pixels=source.read(masked=True)
        for j,(panel,values) in enumerate(zip(axes[i],pixels,strict=True)):
            colour=plt.get_cmap("PRGn" if j<4 else "RdBu").with_extremes(bad="#e7e9eb")
            bound=.18 if j<4 else .05
            im=panel.imshow(values,cmap=colour,vmin=-bound,vmax=bound,interpolation="nearest")
            panel.set_xticks([])
            panel.set_yticks([])
            if i==0:
                panel.set_title(LABELS[j],fontsize=9)
            if j==0:
                panel.set_ylabel(NAMES[r["area"]]+"\n"+" to ".join(r["dates"]),fontsize=8)
                spectrum=im
    canvas.colorbar(spectrum,ax=axes[:,:4],orientation="horizontal",shrink=.62,pad=.025,label="Change in NIRv")
    canvas.colorbar(im,ax=axes[:,4],orientation="horizontal",shrink=.93,pad=.025,label="Absolute-error reduction",extend="both",ticks=(-.05,0.,.05))
    canvas.suptitle("Paired observations on common 90 m support",fontsize=13)
    canvas.savefig(FIGURE,dpi=182)
    plt.close(canvas)


def run():
    rows,paired=paired_statistics()
    sources=original_sources()
    products=[product(*keys,sources) for keys in SCENES]
    figure(products)
    write_json(OUTPUT,{"scope":"two predefined, previously disclosed severe-discrepancy intervals for mechanism display",
                        "paired_all_disjoint_regions":paired,"interval_score_table":rows,"representative_real_change_products":products})
    for r in products:
        print(r["area"],r["scored_maes"],flush=True)


if __name__=="__main__":
    run()
