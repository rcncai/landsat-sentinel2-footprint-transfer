# Landsat and Sentinel-2 footprint transfer

This repository accompanies the research article *Matching Sentinel-2 observations to Landsat footprints improves cross-sensor vegetation-index agreement*. The full reproducibility archive contains the original observation windows, frozen configurations, candidate and exclusion records, held-out predictions, statistical analyses and figure sources. The study evaluates physical narrow-NIR footprint accuracy against airborne spectroscopy and cross-sensor vegetation-index agreement against processed Landsat observations.

**[Download the versioned research package](https://github.com/rcncai/landsat-sentinel2-footprint-transfer/releases/tag/v2026.12.06)** · [Checksums](manifests/SHA256SUMS.txt) · [File manifest](manifests/PACKAGE_CONTENTS_MANIFEST.csv)

## Run the complete analysis

1. Download all seven files named JAG_Review_Reproducibility.7z.001 through .007 and the five companion files from the same release. Keep them together.
2. On Windows, use the supplied WINDOWS_EXTRACT.ps1. On Linux, run the commands below from the download directory. On macOS, use shasum -a 256 -c in place of sha256sum -c.

       sha256sum -c SHA256SUMS.txt
       7z x JAG_Review_Reproducibility.7z.001
       cd JAG_Review_Reproducibility

3. In a Python 3.11 environment install environment/requirements.txt, then run the command below from the extracted directory. Package installation requires internet access. The full analysis runs offline once installed.

       python -B run_all.py

Open the resulting REPRODUCIBILITY_AUDIT.md to see the verification results. Use a fresh extraction for a repeat run. The packed stream is 669,682,474 bytes and expands to 8,344 files. The files in source/ mirror the analysis code for inspection. The release archive supplies the data and directory layout used by the executable workflow.

## Read the results

* [The 28-date comparison](final/stage_results/paired_contrasts.csv) uses full B on the 17 earlier dates and the frozen reduced transfer on 11 later-enrolled dates in the USA and Hungary. Across five regions, the selected configurations lowered date-weighted NIRv MAE by 33.6% compared with HLS and by 6.5% compared with base transfer A. The original 12-date Uruguay and Ebro panel is reported separately.
* [Time-holdout controls](final/paper_tables/time_holdout_controls.csv) show that the reduced transfer improved over the same-budget base on all 11 dates, with a 7.7% reduction in date-weighted MAE. Cubic interpolation matched the processed Landsat product more closely on all 11 dates.
* [Airborne reconstruction](final/paper_tables/airborne_reconstruction.csv) and [receiving kernels](final/paper_tables/airborne_receiving_kernels.csv) report the four frozen fields. B08 detail lowered physical footprint error by 54.2–72.7% relative to coarse-area integration. Parent-matched intensity modulation recovered the same estimates. In the exploratory kernel comparison, area integration lowered physical footprint error by 41.5–62.9% relative to cubic interpolation.
* [Observed changes](final/stage_results/two_endpoint_contrasts.csv) use the configuration assigned to each endpoint. The five-region chronology yielded 23 adjacent intervals.

## Data and attribution

The archive supplies cropped observations and derived measurement arrays. The [HLS source register](data_manifest/official_HLS_full_granules.csv) identifies 496 complete NASA source rasters and their SHA-256 values. The [airborne source register](data_manifest/airborne_fields.csv) documents the optical fields. Access to complete mission products is provided by the original data centres. Cite each data source as described in the [provider notices](LICENSE/THIRD_PARTY.md).

Runchen Cai, Xue Guan, Yiyou Guo, Yanbin Lin, Yusi Chen and Yuguang Ye. See [CITATION.cff](CITATION.cff) for identifiers and the version citation.
