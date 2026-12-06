"""List independent dated PAN/Sentinel opportunities using only public archive indexes."""

from hashlib import sha256
from io import BufferedReader, RawIOBase
import json
from struct import unpack
from zipfile import ZipFile

from pyproj import Transformer

from acquire_goes_albedo import SceneRanges
from hls_v6_inputs import RESULTS, write_json
from hls_v6_pan_registration_probe import index_rows


SOURCE = "https://zenodo.org/records/15471890/files/ls2s2_test.zip?download=1"
SIZE = 31_002_071_288
GROUPS = {
    "tropical_south_america": ("22NBL_12", "22NBL_24", "22NCK_12"),
    "southern_iberia": ("30SWG_12", "30SWG_24", "30SWH_12", "30SWH_24"),
    "southeastern_europe": ("34TFQ_12", "34TFQ_24", "34TFR_12", "34TFR_24", "34TFS_12", "34TFS_24"),
}
OUT = RESULTS/"PAN_FRESH_ARCHIVE_INDEX.json"


class ArchiveWindow(RawIOBase):
    def __init__(self, original, position, length):
        super().__init__()
        self.original = original
        self.start = position
        self.length = length
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        location = (0, self.position, self.length)[whence]+offset
        if location < 0:
            raise OSError("Negative archive child location")
        self.position = location
        return location

    def readinto(self, target):
        available = min(len(target), self.length - self.position)
        if available <= 0:
            return 0
        self.original.seek(self.start + self.position)
        data = self.original.read(available)
        target[:len(data)] = data
        self.position += len(data)
        return len(data)


def open_child(source, info):
    if info.compress_type != 0 or info.compress_size != info.file_size:
        raise ValueError("Each child archive must be stored verbatim in the outer ZIP")
    source.seek(info.header_offset)
    header = source.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Missing a child archive local header")
    name_size, extra_size = unpack("<HH", header[26:30])
    child_offset = info.header_offset + 30 + name_size + extra_size
    return ZipFile(BufferedReader(ArchiveWindow(source, child_offset, info.file_size)))


def index(child, area):
    names = child.namelist()
    labels = {"l": "/landsat/index.csv", "p": "/landsat/index_pan.csv", "s": "/sentinel2/index.csv",
              "metadata": f"/{area}.json"}
    source = {k: next(name for name in names if name.endswith(v)) for k, v in labels.items()}
    raw = {k: child.read(name) for k, name in source.items()}
    outlook = {k: index_rows(raw[k]) for k in "lps"}
    joint = sorted(set.intersection(*map(set, outlook.values())))
    meta = json.loads(raw["metadata"])
    x0,y0,x1,y1 = meta["aoi"]
    coords = Transformer.from_crs(meta["crs"], 4326, always_xy=True).transform(.5*(x0+x1), .5*(y0+y1))
    return {"area": area, "center": coords, "bounds": meta["aoi"], "epsg": meta["crs"], "source_indices": source,
            "original_member_sha256": {source[k]: sha256(v).hexdigest() for k, v in raw.items()},
            "dates": [{"day": d,"source_area_min_clear": min(float(outlook[k][d]["clear_pixel_rate"]) for k in "lps")}
                      for d in joint]}


def run():
    result = {}
    with SceneRanges(SOURCE, "*", SIZE) as remote:
        with ZipFile(BufferedReader(remote)) as parent:
            for group, names in GROUPS.items():
                result[group] = []
                for name in names:
                    with open_child(remote, parent.getinfo(f"test_{name}.zip")) as child:
                        row = index(child, name)
                        result[group].append(row)
                        print(group, name, len(row["dates"]), flush=True)
        write_json(OUT, {"source": SOURCE, "declared_archive_bytes": SIZE, "scope": "index metadata only; no optical pixels",
                         "groups": result, "source_original_range_sha256": remote.receipts})


if __name__ == "__main__":
    run()
