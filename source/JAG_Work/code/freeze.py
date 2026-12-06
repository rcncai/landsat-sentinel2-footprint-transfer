import json
from datetime import datetime, timezone
from recover import ROOT, WORK, digest

SITES = {'riverina':[146.30,-34.60], 'central_sands':[-89.51,44.25],
         'great_hungarian_plain':[20.54,47.25], 'tifton_coastal_plain':[-83.55,31.46]}
AIR = ['BART','ONAQ','OSBS','WOOD']
LOCK = WORK/'new'/'EXTERNAL_FREEZE.json'


if __name__=='__main__':
    scripts=sorted((ROOT/'scripts').glob('*.py'))
    proposal={'satellite_centers_lon_lat':SITES,'airborne_sites':AIR,
              'satellite_selection':'2019–2021 Landsat 8 and Sentinel-2 A/B. Rank same-tile pairs by summed scene cloud cover, maximum of both time gaps, then stable IDs. Select at most the first 12 per region before opening reflectance outcomes. Screen all selected pairs. Analyze every qualifying pair. Keep sites with fewer than five dates visible.',
              'satellite_eligibility':'Original available_pairs (45 min in both clocks, tile cloud <=65%), 160x160 HLS windows, source Fmask, both VZA <=12°, absolute zenith differences <=6°, S30 NDVI [0.45,0.90], native source and registered PAN support, original valid fold criteria. Public original PAN and exact Landsat WRS grid required. No missing-branch substitutions for an independent B score.',
              'prediction':'Frozen original 32 space-filling donors outside a 600 m receiver-quadrant buffer, native/public 15 m PAN and matched 30 m PAN, original A/B/G15/G1/G2/R, common pixels and original spectral fit. Reference and IDs are pinned below.',
              'measures':'Primary external product paired NIRv MAE of B vs A; add narrow NIR, NDVI, red, official HLS and all named controls; average pixels within quadrant then quadrants within date, then dates; report equal region, all dates and worst region, MAE/RMSE; bootstrap dates within region (25000, seed 96081), region-weight sensitivity. Positive differences favor B. No model update.',
              'airborne_selection':'NEON DP3.30006.002. Select latest site month within 2022–2024, recover same product from published or provisional storage. Sort 1 km tiles by Euclidean distance of tile center to published NEON tower coordinates. First source with >=65% coverage and all common phases, retain exclusions. Fixed 480 m window placement by archived five-location coverage rule. All 16 historical 30 m receiver phases. Direct spectral-response-convolved B8A integral as reference, coarse area, bilinear, B08-guided and oracle10. Primary site = median phase MAE, relative difference of medians; report RMSE and all sites. Sites are replicates; phases are repeated measurements.',
              'development_analyses':'Original product panel only. A factorial crosses native/companion offset path (A or B) with ratio input (conserved/conserved or direct/conserved). Original A,B must agree with archived fold scores. Check OLS affine, median-offset controls, donors 16/32/64 by buffer 300/600/900 m; common mask within fold. Descriptive strata and 30 m grid-origin test use fixed shifts or common estimator as indicated. No choice from retrospective scores is applied externally.',
              'exposure':'All earlier satellite and airborne outcomes are historical. These four satellite centers and four new airborne fields have not been scored for this project at registration. Catalogue/quality-only access permitted. No external score examined.',
              'archive_sha256':digest(WORK/'baseline'/'RS_HLS_SuSy_Upload_Files.zip'),
              'original_code_sha256':{p.name:digest(p) for p in scripts if p.name.startswith(('hls_', 'scientific_replay'))},
              'two_region_protocol_sha256':digest(ROOT/'results/hls_v6/landsat8_c1_external/PROSPECTIVE_PRODUCT_FREEZE.json'),
              'frozen_wrapper_sha256':digest(WORK/'baseline/repro/predictor/frozen_predictor.py')}
    if LOCK.exists():
        old=json.loads(LOCK.read_bytes()); old.pop('time_utc'); assert old==proposal
    else:
        LOCK.write_text(json.dumps({'time_utc':datetime.now(timezone.utc).isoformat(),**proposal},indent=2,ensure_ascii=False),encoding='utf-8')
    print(digest(LOCK))
