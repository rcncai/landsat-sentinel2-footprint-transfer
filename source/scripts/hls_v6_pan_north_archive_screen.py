"""Find two further geographically disjoint PAN panels without opening evaluation pixels."""

import hls_v6_pan_archive_catalogue as archive
import hls_v6_pan_panel_screen as angular
from hls_v6_inputs import RESULTS


DISTINCT = {
    "northeast_italian_lowlands": ("32TPT_12", "32TPT_24"),
    "scandinavian_lowlands": ("33VVJ_12", "33VVJ_24", "33VVJ_42", "33VWJ_12", "33VWJ_24"),
    "upper_rhine_basin": ("31UFS_12", "31UFS_24", "31UES_12", "31UES_24", "31TFJ_12", "31TFJ_24"),
}


def run():
    archive.OUT=RESULTS/"PAN_NORTH_ARCHIVE_INDEX.json"
    archive.GROUPS=DISTINCT
    if not archive.OUT.is_file():
        archive.run()
    angular.ARCHIVE_INDEX=archive.OUT
    angular.OUT=RESULTS/"PAN_NORTH_HLS_GEOMETRY_SCREEN.json"
    angular.REGIONS=tuple(DISTINCT)
    angular.run()


if __name__=="__main__":
    run()
