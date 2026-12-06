"""Run the exact frozen field scorer on accepted receipts from both publishers."""
import json
from preregister import F,ROOT,sha
from strong_flight import run_field
def main():
    lock=json.loads((F/'strong/SELECTION_LOCK.json').read_bytes())
    assert sha(F/'strong_flight.py')==lock['code']['final/strong_flight.py']
    d=F/'strong/registered_flights'
    for p in sorted(d.glob('*_intake.json')):
        record=json.loads(p.read_bytes())
        if record['status']=='accepted':run_field(json.loads((d/record['receipt']).read_bytes()),'frozen_external')
if __name__=='__main__':main()
