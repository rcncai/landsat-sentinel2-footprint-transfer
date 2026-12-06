"""Source-only extension registered before inspecting any new product or airborne outcomes."""
import json
from datetime import datetime,timezone
from recover import WORK, ROOT, digest
from freeze import LOCK

EXTRA={'san_luis_valley':[-106.11,37.71],'lethbridge_plain':[-112.60,49.70],'rosario_frontera':[-64.94,-25.78]}
SUP=WORK/'new'/'SUPPLEMENTARY_RECRUITMENT.json'


if __name__=='__main__':
    if not SUP.exists():
        if list((WORK/'new').glob('external*_scores*')) or list((WORK/'new').glob('aviris*results*')): raise RuntimeError('Outcome exists')
        manifest={'time_utc':datetime.now(timezone.utc).isoformat(),'parent_freeze_sha256':digest(LOCK),'reason':'Original catalogue supplied only three candidate dates at Tifton and six at Central Sands. Additional recruitment was specified using catalogue counts and source availability before optical outcomes. NEON download API requires an account token. The additional airborne experiment uses NASA AVIRIS-NG.',
          'supplemental_satellite_centers_lon_lat':EXTRA,'period':'2018–2021; first 15 dates per new region in pre-existing rank order. Same scientific eligibility, operators, budgets and metrics. Report primary and additional cohorts individually and each site.',
          'airborne':'Public BioSCape AVIRIS-NG orthorectified reflectance. Use days in the JPL listing, excluding any calendar date with previously opened imagery in the archive (2023-10-22, 2023-11-09, 2023-11-15 and any older receipts). Sort dates chronologically and select four evenly spaced order quantiles including the first and last. Select the middle available flight line each day; if an input has inadequate dimensions, valid coverage or common phase support, take closest line in sorted index order, retain failures. Same frozen 480 m coverage rule, four instrument bands, 16 phases, exact within-field reference endpoints. Burn-in or functional development will use historical fields only. Dates, not phases, are units. Compare B08/B8A fractional anomalies within complete 20 m cells and with the airborne 10 m oracle.'}
        SUP.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(digest(SUP))
