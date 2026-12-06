"""Render the published Figure 1 from its recorded artwork and external date scores."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

WORK = Path(__file__).resolve().parents[1]
OUTPUT = WORK / 'figures/pdf/Figure_1.pdf'
sys.path.insert(0, str(WORK / 'baseline/repro/plotting'))

import hls_schematics as original


def external_comparisons():
    source = WORK / 'new/analysis/external_paired_contrasts.csv'
    with source.open(encoding='utf-8', newline='') as stream:
        rows = {r['control']: r for r in csv.DictReader(stream)
                if r['metric'] == 'nirv_mae' and r['tested'] == 'B'}
    daily = {method: {} for method in ('HLS', 'A', 'B')}
    with (source.parent / 'external_date_scores.csv').open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream):
            if record['method'] in daily:
                daily[record['method']][record['area'], record['day']] = float(record['nirv_mae'])
    for method in ('HLS', 'A'):
        row = rows[method]
        dates = daily[method].keys()
        assert dates == daily['B'].keys() and len(dates) == int(row['dates'])
        assert len({area for area, _ in dates}) == int(row['regions'])
        reduction = 100 * (1 - fmean(daily['B'].values()) / fmean(daily[method].values()))
        assert math.isclose(reduction, float(row['pct_gain']), abs_tol=1e-10)
    assert (rows['HLS']['dates'], rows['HLS']['regions']) == (rows['A']['dates'], rows['A']['regions'])
    return rows


def draw(output):
    results = external_comparisons()
    historical = json.loads((WORK / 'baseline_stats/REPLAY.json').read_bytes())
    original.plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig = original.fig1(historical)
    ax = fig.axes[0]
    for entry in list(ax.texts):
        x, y = entry.get_position()
        if x > 50 and y < 22:
            entry.remove()

    original.panel(ax, 51.5, 19.55, '(c)', 'Footprint transfer')
    original.panel(ax, 77.6, 19.55, '(d)', 'Lower NIRv error')
    for y, marker, title, detail, color in (
        (15.1, 'A', 'Reference transfer', 'Unshifted native grid', original.MSI),
        (8.02, 'B', 'Matched transfer', 'Align at Landsat scale', original.L30),
    ):
        original.label(ax, 52., y, marker, 10.1, color=color, weight='bold')
        original.label(ax, 55.4, y, title, 8.6, weight='semibold')
        original.label(ax, 55.4, y - 2.68, detail, 7.45, color=original.QUIET)

    for y, method, comparison, color in (
        (14.6, 'HLS', 'B vs official HLS', original.L30),
        (8.05, 'A', 'B vs A\nsame donors', original.MSI),
    ):
        percentage = float(results[method]['pct_gain'])
        original.label(ax, 77.4, y, f'{percentage:.1f}%', 13.2, weight='bold', color=color)
        original.label(ax, 87.7, y, comparison, 7.4)
    sample = results['A']
    note = f"{sample['dates']} dates in {sample['regions']} regions. A and B use 32 donors per quadrant."
    original.label(ax, 52., 2.7, note, 7.05, color=original.QUIET)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=600, facecolor='white', metadata={
        'Title': 'Landsat and Sentinel-2 sample a field edge at different native scales',
        'Subject': 'External NIRv mean absolute error from held-out Landsat observations and vector schematic.',
        'CreationDate': None,
    })
    original.plt.close(fig)


def render(output=OUTPUT):
    with original.plt.rc_context():
        original.plt.rcdefaults()
        draw(Path(output))


if __name__ == '__main__':
    render()
