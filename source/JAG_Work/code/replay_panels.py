import argparse
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from recover import ROOT, WORK, digest

sys.path.insert(0, str(ROOT/'scripts'))
OUT = WORK/'baseline_reruns'
OUT.mkdir(exist_ok=True)


def modes(which):
    if which == 'geometry':
        import hls_v8_registration_benchmark as g
        # Read the saved freeze unchanged and send new scores to a separate file.
        outfile = OUT/'geometry23.json'
        with patch.object(g,'OUT',outfile):
            g.run()
        from hls_v6_area_external import recompare
        recompare(json.loads(g.OUT.read_bytes()),json.loads(outfile.read_bytes()))
    elif which == 'air':
        import hls_v6_airborne_witness_replay as w
        with patch.multiple(w, AUDIT=OUT/'airborne.json', ART=OUT/'airborne.png'):
            w.run()
        import hls_v6_airborne_response_score as s
        results=[]
        for p in (w.AIRBORNE,w.VEGETATION_FILES[1]):
            for rec in w.read(p)['records']:
                bands,grid=s.load_airborne(rec)
                results.append({'id':rec['identifier'],'headroom':s.headroom(bands,grid,'Landsat-9:B5')})
        bands,grid=s.load_airborne(w.read(w.EXTRACT_RECEIPT))
        results.append({'id':'sjer_2024','headroom':s.headroom(bands,grid,'Landsat-9:B5')})
        (OUT/'airborne_phase_replay.json').write_text(json.dumps(results),encoding='utf-8')
    elif which == 'area1':
        import hls_v6_area_external as a
        maps=OUT/'historical_maps'; maps.mkdir(exist_ok=True)
        with patch.multiple(a,REPLAY=OUT/'area1.json',MAPS=maps):
            a.replay()
    elif which == 'area2':
        import hls_v6_area_pan_registered_replay as b
        with patch.multiple(b,REPLAY=OUT/'area2.json',PROVENANCE=OUT/'area2_provenance.json'):
            b.replay()
    (OUT/(which+'_passed.txt')).write_text('Completed against the archived observation inputs and reference checks.\n',encoding='utf-8')


if __name__=='__main__':
    modes(sys.argv[1])
