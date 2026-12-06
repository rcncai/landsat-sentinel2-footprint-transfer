"""Independently recompute the airborne comparison from fixed inputs and saved rasters."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

import hls_v6_airborne_response_score as panel
from hls_v5_products import checksum
from hls_v6_bioscape_hls_witness import AIRBORNE, VEGETATION_FILES, read, receipt
from hls_v6_bioscape_native_transfer import SCORES
from hls_v6_inputs import ROOT, write_json
from scientific_replay import compare_scientific_result, verify_source


OUT = panel.OUT
NEON = OUT / "NEON_SJER_1M_SPATIAL_HEADROOM.json"
EXTRACT = ROOT / "data/raw/hls_v6/airborne_response_witness/sjer_2024_four_instrument_bands.npz"
EXTRACT_RECEIPT = OUT / "NEON_SJER_COMPACT_INPUT_RECEIPT.json"
AUDIT = OUT / "BIOSCAPE_INDEPENDENT_WITNESS_REPLAY.json"
ART = OUT / "bioscape_vegetation_native_transfer.png"
NEON_BANDS = ("Landsat-9:B4", "Landsat-9:B5", "Sentinel-2B:B08", "Sentinel-2B:B8A")


def measured_extraction():
    source = read(OUT / "sjer_2024_spectral_window_receipt.json")
    path = ROOT/source["path"]
    verify_source(path, source["sha256"])
    with np.load(path, allow_pickle=False) as spectra:
        names = list(spectra["band_names"])
        bands = spectra["bands"][..., [names.index(n) for n in NEON_BANDS]]
        np.savez_compressed(EXTRACT, bands=bands, band_names=np.asarray(NEON_BANDS),
                            transform=spectra["transform"], crs_wkt=spectra["crs_wkt"])
    write_json(EXTRACT_RECEIPT, receipt(EXTRACT) | {"full_original_wavelength_window_sha256": source["sha256"],
                                                  "saved_band_bytes_sha256": sha256(bands.tobytes()).hexdigest(),
                                                  "bands": NEON_BANDS})


def fresh_measured_bands(record):
    original = ROOT/record["path"]
    verify_source(original, record["sha256"])
    with np.load(original, allow_pickle=False) as fields:
        raw = fields["raw"]
        numeric = raw.astype(np.float32)*fields["scale"].item()+fields["offset"].item()
        good = np.isfinite(numeric) & (raw != fields["ignore_value"]) & (numeric >= 0.) & (numeric <= 1.2)
        w = fields["integration_weights"]
        np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-12, rtol=0.)
        obs = np.einsum("ijk,bk->ijb", np.where(good,numeric,0.), w)
        avail = np.einsum("ijk,bk->ijb", good.astype(float), w)
        rebuilt = np.divide(obs,avail,out=np.full_like(obs,np.nan),where=avail>=.999)
        np.testing.assert_allclose(rebuilt,fields["bands"],atol=5e-8,rtol=0.)
        return len(w)


def verify_metric(observed, expected):
    if len(observed) != expected["n"]:
        raise AssertionError("The independent replay changed the sample size")
    if not len(observed):
        return
    for i,k in enumerate(panel.METRICS):
        err = observed[:,i]
        metric = (np.sum(abs(err))/len(err), np.sum(err)/len(err), np.sqrt(err@err/len(err)))
        np.testing.assert_allclose(metric, [expected[k][m] for m in ("mae","bias","rmse")],atol=1e-12,rtol=0.)


def independently_index(red, nir):
    ndvi = np.divide(nir-red,nir+red)
    return np.column_stack([red,nir,ndvi,nir*ndvi])


def check_panel(product):
    expected = read(product)
    verify_source(ROOT/expected["pixel_output"]["path"],expected["pixel_output"]["sha256"])
    cells = pd.read_csv(ROOT/expected["pixel_output"]["path"])
    counts = {}
    for s in expected["sites"]:
        g = cells[cells.site==s["identifier"]]
        if g.duplicated(["row","column"]).any():
            raise AssertionError("Repeated 30 m reference pixel")
        pair = {}
        for name in ("airborne_oli2","hls_l30","hls_s30"):
            pair[name] = independently_index(g[f"{name}_red"].to_numpy(),g[f"{name}_nir"].to_numpy())
        verify_source(ROOT/s["reflectance_and_index_raster"]["path"], s["reflectance_and_index_raster"]["sha256"])
        with rasterio.open(ROOT/s["reflectance_and_index_raster"]["path"]) as image:
            original = image.read()
            raster_cells = original[:,g.row.to_numpy(),g.column.to_numpy()].T
            np.testing.assert_allclose(raster_cells,np.column_stack(list(pair.values())),atol=1e-12,rtol=0.)
        veg = g.vegetation.to_numpy()==1
        for key, (a,b) in {"l30_vs_airborne":("hls_l30","airborne_oli2"),"s30_vs_airborne":("hls_s30","airborne_oli2"),
                           "s30_vs_l30":("hls_s30","hls_l30")}.items():
            delta = pair[a]-pair[b]
            verify_metric(delta,s["metrics"][key]["all"])
            verify_metric(delta[veg],s["metrics"][key]["vegetation"])
        counts[s["identifier"]] = {"all":len(g),"vegetation":int(veg.sum())}
    return cells, counts


def check_transfers(pixels):
    for report in read(SCORES)["records"]:
        saved = report["saved_nir_raster"]
        verify_source(ROOT/saved["path"],saved["sha256"])
        here = pixels[pixels.site==report["identifier"]]
        y, x = here.row.to_numpy(), here.column.to_numpy()
        with rasterio.open(ROOT/saved["path"]) as file:
            uv = dict(zip(file.descriptions,file.read()[:,y,x],strict=True))
        truth = {"airborne":independently_index(here.airborne_oli2_red.to_numpy(),uv["Airborne directional OLI2"]),
                 "hls_l30":independently_index(here.hls_l30_red.to_numpy(),uv["HLS L30"])}
        for key, results in report["scores"].items():
            candidate = independently_index(here.hls_s30_red.to_numpy(),uv[key])
            for k, ref in truth.items():
                error = candidate-ref
                verify_metric(error,results[f"{k}_all"])
                verify_metric(error[here.vegetation.to_numpy()==1],results[f"{k}_vegetation"])
        c = report["native_20m_conservation"]
        assert c["issued_10m_cells"]==4*c["complete_native_20m_support_cells"]
        assert c["max_20m_recombination_error"]<=1e-7


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = next(r for r in read(SCORES)["records"] if "vegetation" in r["identifier"])
    with rasterio.open(ROOT/selected["saved_nir_raster"]["path"]) as source:
        wet = dict(zip(source.descriptions,source.read(masked=True).filled(np.nan),strict=True))
    ref, l30, official, trial = [wet[n] for n in ("Airborne directional OLI2","HLS L30","hls_s30","s30_add_only_observed_10m_detail")]
    row, col = np.where(np.isfinite(ref))
    window = np.s_[row.min():row.max()+1,col.min():col.max()+1]
    lo, hi = np.nanquantile(np.concatenate([a.ravel() for a in (ref,l30,official,trial)]),[.01,.99])
    fig, ax = plt.subplots(1,5,figsize=(12,3.15),layout="constrained")
    headings = ("AVIRIS-NG / OLI-2", "Official HLS L30", "Official HLS S30", "S30 + B08 detail", "S30 change")
    for a, title, values in zip(ax,headings,(ref,l30,official,trial,trial-official),strict=True):
        last = title == headings[-1]
        lim = .01 if last else None
        image = a.imshow(values[window],cmap="RdBu_r" if last else "cividis",vmin=-lim if last else lo,
                         vmax=lim if last else hi,interpolation="none")
        a.set_title(title,fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
        if last:
            fig.colorbar(image,ax=a,shrink=.7,label="Reflectance change",extend="both")
        else:
            color = image
    fig.colorbar(color,ax=ax[:4],shrink=.7,label="Narrow-NIR reflectance",extend="both")
    fig.suptitle("Southern Cape vegetation window | 15 Nov 2023 | Common 30 m support",fontsize=12)
    fig.savefig(ART,dpi=210,facecolor="white")
    plt.close(fig)


def run():
    sources = [r for f in (AIRBORNE,VEGETATION_FILES[1]) for r in read(f)["records"]]
    responses = {r["identifier"]:fresh_measured_bands(r) for r in sources}
    initial, original_counts = check_panel(panel.RESULT)
    plants, vegetation_counts = check_panel(OUT/"BIOSCAPE_VEGETATION_INDEPENDENT_RESULTS.json")
    check_transfers(pd.concat([initial,plants],ignore_index=True))
    bands, grid = panel.load_airborne(read(EXTRACT_RECEIPT))
    predicted = panel.headroom(bands,grid,"Landsat-9:B5")
    from json import dumps
    compare_scientific_result(".json",dumps(read(NEON)["physical_nir_headroom"]).encode(),dumps(predicted).encode())
    make_figure()
    write_json(AUDIT,{"scope":"independent numerical replay of this exploratory study only", "reconstructed_airborne_instrument_band_counts":responses,
                      "replayed_30m_support_and_all_index_scores":original_counts | vegetation_counts,
                      "replayed_real_native_lattice_transfer_endpoint_scores":True,"four_10m_cells_and_exact_native_mean_verified":True,
                      "neon_all_16_sampling_phases_replayed":True,"input_sha256":{f.name:checksum(f) for f in (panel.RESULT,SCORES,NEON,EXTRACT_RECEIPT)},
                      "image":receipt(ART),"run_code_sha256":checksum(Path(__file__))})
    print("Airborne witness replay",sum(x["all"] for x in (original_counts|vegetation_counts).values()),"common observation pixels",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extract-neon",action="store_true")
    args = cli.parse_args()
    if args.extract_neon:
        measured_extraction()
    run()
