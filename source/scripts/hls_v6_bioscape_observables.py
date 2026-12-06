"""Read the exact viewing, solar and terrain fields belonging to the fixed AVIRIS windows."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from affine import Affine
import h5py
import numpy as np
from pyproj import CRS, Transformer
import requests

from hls_v5_products import checksum
from hls_v6_airborne_response_sources import DATA, OUT, remote
from hls_v6_bioscape_hls_witness import AIRBORNE, VEGETATION_FILES, read, receipt
from hls_v6_emit_inputs import scalar
from hls_v6_inputs import ROOT, write_json
from scientific_replay import verify_source


CATALOGUE = OUT / "BIOSCAPE_NATIVE_OBSERVATION_ANGLES_CATALOGUE.json"
OBS = OUT / "BIOSCAPE_NATIVE_OBSERVABLES_RECEIPTS.json"
FOLDER = DATA / "observation_geometry"
VARIABLES = ("to_sensor_azimuth", "to_sensor_zenith", "to_sun_azimuth", "to_sun_zenith", "slope", "aspect", "cosine_i", "utc_time")
MAX_BYTES = 55_000_000


def incidence(zenith, solar_azimuth, slope, aspect):
    sun, rel, terrain = np.deg2rad(zenith), np.deg2rad(solar_azimuth-aspect), np.deg2rad(slope)
    return np.cos(terrain)*np.cos(sun) + np.sin(terrain)*np.sin(sun)*np.cos(rel)


def original_lookup(group, transform, shape):
    e, n = group["easting"][:], group["northing"][:]
    dx, dy = np.median(np.diff(e)), np.median(np.diff(n))
    left = int(np.rint((transform.c+.5*transform.a-e[0])/dx))
    top = int(np.rint((transform.f+.5*transform.e-n[0])/dy))
    row, col = slice(top, top+shape[0]), slice(left, left+shape[1])
    if left < 0 or top < 0 or col.stop > len(e) or row.stop > len(n):
        raise ValueError("The exact scene GLT does not cover the registered reflectance window")
    xx, yy = transform * (np.arange(shape[1])+.5, np.full(shape[1],.5))
    np.testing.assert_allclose(e[col], xx, rtol=0., atol=.002)
    xx2, yy2 = transform * (np.full(shape[0],.5), np.arange(shape[0])+.5)
    np.testing.assert_allclose(n[row], yy2, rtol=0., atol=.002)
    return group["line"][row,col], group["sample"][row,col], (row, col)


def fetch(specification, airborne):
    expected = ROOT/airborne["path"]
    verify_source(expected,airborne["sha256"])
    with np.load(expected,allow_pickle=False) as a:
        frame, crs = Affine(*a["transform"]), CRS.from_wkt(a["crs_wkt"].item())
        shape = a["bands"].shape[:2]
    with remote(specification["source"],MAX_BYTES) as source:
        if source.etag != specification["source_etag"] or source.size != specification["source_bytes"]:
            raise ValueError("The AVIRIS observable revision changed since the metadata screen")
        with h5py.File(source,"r") as native:
            cf = {name:scalar(value) for name,value in native["transverse_mercator"].attrs.items()
                  if name not in ("DIMENSION_LIST","REFERENCE_LIST")}
            if not CRS.from_cf(cf).equals(crs,ignore_axis_order=True):
                raise ValueError("The matching reflectance and GLT declare different projection parameters")
            line, sample, section = original_lookup(native["geolocation_lookup_table"],frame,shape)
            # BioSCape netCDF stores the original integer coordinates as floating-point fields.
            if not (np.isfinite(line).all() and np.isfinite(sample).all()):
                raise ValueError("The GLT must encode missing cells with its declared zero")
            np.testing.assert_array_equal(line,np.rint(line))
            np.testing.assert_array_equal(sample,np.rint(sample))
            line,sample = line.astype(np.int32),sample.astype(np.int32)
            present = (line > 0) & (sample > 0)
            if present.sum() < .90*present.size:
                raise ValueError("The exactly observed AVIRIS GLT field has insufficient direct coverage")
            ly, sy = line[present]-1, sample[present]-1
            y0,y1,x0,x1 = int(ly.min()),int(ly.max())+1,int(sy.min()),int(sy.max())+1

            def read_locations(ds):
                chunk = ds[y0:y1,x0:x1]
                fill = np.asarray(ds.attrs.get("_FillValue",-9999.)).item()
                allocated = np.full(shape,np.nan)
                z = chunk[ly-y0,sy-x0]
                allocated[present] = np.where(z==fill,np.nan,z)
                return allocated

            optical = {key:read_locations(native["observation_parameters"][key]) for key in VARIABLES}
            original_geo = {key:read_locations(native[key]) for key in ("lat","lon","elev")}
        byte_evidence = source.evidence()
    iy, ix = np.indices(shape)
    center_x, center_y = frame * (ix+.5,iy+.5)
    mx,my = Transformer.from_crs(4326,crs,always_xy=True).transform(original_geo["lon"],original_geo["lat"])
    residual = np.hypot(center_x-mx,center_y-my)
    if np.count_nonzero(np.isfinite(residual)) < .90*residual.size or np.nanpercentile(residual,95) > 12.:
        raise ValueError("Direct GLT geolocation samples do not match the original reflectance grid")
    reconstructed = incidence(optical["to_sun_zenith"],optical["to_sun_azimuth"], optical["slope"],optical["aspect"])
    delta = abs(reconstructed-optical["cosine_i"])
    if np.count_nonzero(np.isfinite(delta)) < .90*delta.size or np.nanmedian(delta) > .004:
        raise ValueError("Solar, terrain and source incidence geometry disagree")

    name = specification["identifier"]
    destination = FOLDER / f"{name}_original_observables.npz"
    np.savez_compressed(destination,**optical,**original_geo,line=line,sample=sample,transform=np.asarray(frame)[:6],crs_wkt=crs.to_wkt())
    day = datetime(2023,11,15,tzinfo=timezone.utc)
    recorded = {"start":np.nanmin(optical["utc_time"]),"median":np.nanmedian(optical["utc_time"]),"end":np.nanmax(optical["utc_time"])}
    clocks = {k:(day+timedelta(hours=float(v))).isoformat() for k,v in recorded.items()}
    result = {"identifier":name,"source":specification["source"],"reflectance_sha256":airborne["sha256"],
              "direct_glt_pixels":int(present.sum()),"glt_windows":[section[0].start,section[1].start,section[0].stop,section[1].stop],
              "geolocation_median_and_p95_m":np.nanpercentile(residual,[50,95]).tolist(),
              "incidence_error_median_and_p95":np.nanpercentile(delta,[50,95]).tolist(),"original_window_clock_utc":clocks,
              "medians":{k:float(np.nanmedian(v)) for k,v in optical.items() if k!="utc_time"},**receipt(destination),**byte_evidence}
    write_json(FOLDER / f"{name}_read_receipt.json",result)
    print(name,result["geolocation_median_and_p95_m"],result["incidence_error_median_and_p95"],result["medians"],flush=True)
    return result


def run():
    FOLDER.mkdir(parents=True,exist_ok=True)
    records = read(CATALOGUE)["cases"]
    spectra = {v["identifier"]:v for f in (AIRBORNE,VEGETATION_FILES[1]) for v in read(f)["records"]}

    def bounded_fetch(item):
        name = item["identifier"]
        rec = FOLDER/f"{name}_read_receipt.json"
        if rec.is_file():
            r = read(rec)
            if r["source"] != item["source"] or r["reflectance_sha256"] != spectra[name]["sha256"]:
                raise ValueError("The existing observation receipt has a different source")
            verify_source(ROOT/r["path"],r["sha256"])
            return r
        for retry in range(3):
            try:
                return fetch(item,spectra[name])
            except (requests.ConnectionError,requests.Timeout):
                if retry == 2:
                    raise
                print(name,"retrying the same original ranges after a connection interruption",flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(bounded_fetch,records))
    write_json(OBS,{"source_catalogue_sha256":checksum(CATALOGUE),"script_sha256":checksum(Path(__file__)),
                    "meaning":"Original direct observed sample and line fields located by the publisher GLT; no NIR-based spatial alignment",
                    "records":files})


if __name__=="__main__":
    run()
