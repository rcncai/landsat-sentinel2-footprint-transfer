"""Concept overview and footprint-transfer architecture for the HLS manuscript."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np


INK = "#263b45"
QUIET = "#52666d"
RULE = "#b9c9ca"
L30 = "#3d678b"
MSI = "#32796d"
AMBER = "#a75d30"
VIOLET = "#655b84"
FINE = ["#dce8cc", "#bad2aa", "#92b68d", "#6d9773", "#47765e"]
COARSE = ["#eff0de", "#d8ddb9", "#bbcba3", "#95b38b", "#6f997a"]
PAN = ["#e7edf0", "#cbd9e0", "#a1bac9", "#7396ab", "#577a93"]
VISIBLE = ["#e8ede0", "#cfdcbd", "#a9c397", "#85a27a", "#608468"]
NIR = ["#edebf4", "#d4cbe8", "#b9aad7", "#9b88be", "#7e68aa"]
WARM = ["#f7ecdb", "#e9d6b7", "#dabd94", "#c59a71", "#ab7859"]
ASSET = Path(__file__).resolve().parent / "assets" / "figure1_observing_scene.png"


def canvas(height, limit):
    fig, ax = plt.subplots(figsize=(7.28, height))
    ax.set_position([0.0, 0.0, 1.0, 1.0])
    ax.set(xlim=(0, 100), ylim=(0, limit))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=8.3, *, weight="normal", color=INK, align="left"):
    return ax.text(x, y, text, va="center", ha=align, fontsize=size,
                   fontweight="bold" if weight == "semibold" else weight,
                   color=color, linespacing=1.19, zorder=20)


def line(ax, vertices, *, color=RULE, width=0.64, style="-", z=3):
    points = np.asarray(vertices)
    ax.plot(points[:, 0], points[:, 1], color=color, linewidth=width,
            ls=style, solid_capstyle="round", zorder=z)


def pointer(ax, start, end, color=QUIET, *, dotted=False, size=9, width=0.80, z=10):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                                color=color, linewidth=width, shrinkA=0,
                                shrinkB=0, linestyle=(0, (3, 2)) if dotted else "-",
                                zorder=z))


def polygon(ax, vertices, fill, edge, width=0.52, style="-", z=3):
    patch = Polygon(vertices, closed=True, facecolor=fill, edgecolor=edge,
                    lw=width, linestyle=style, joinstyle="round", zorder=z)
    ax.add_patch(patch)
    return patch


def panel(ax, x, y, name, title):
    label(ax, x, y, name, 8.8, weight="bold")
    label(ax, x + 3.1, y, title, 10.1, weight="semibold")


def observation(ax, head, corners, color):
    a, b, c, d = corners
    polygon(ax, [head, a, b], (*matplotlib.colors.to_rgb(color), .10), "none", z=5)
    polygon(ax, corners, (*matplotlib.colors.to_rgb(color), .20), "#ffffff", 1.7, z=6)
    polygon(ax, corners, "none", color, 1.06, z=7)
    line(ax, [head, a], color=color, width=0.8, z=7)
    line(ax, [head, b], color=color, width=0.8, z=7)
    ax.plot(*head, marker="o", markersize=2.8, color=color, markeredgecolor="white",
            markeredgewidth=.38, zorder=9)


def fig1(stats):
    fig, ax = canvas(3.60, 52)
    panel(ax, 1.8, 49.4, "(a)", "Two views of a field edge")
    panel(ax, 51.5, 49.4, "(b)", "Different source footprints")
    label(ax, 16.1, 44.0, "Landsat", 9.1, weight="semibold", color=L30, align="center")
    label(ax, 16.1, 41.9, "OLI · 30 m multispectral", 7.75, align="center")
    label(ax, 35.9, 44.0, "Sentinel-2", 9.1, weight="semibold", color=MSI, align="center")
    label(ax, 35.9, 41.9, "B8A · 20 m    B08 · 10 m", 7.75, align="center")

    observation(ax, (18.3, 32.2),
                [(20.1, 24.1), (26.9, 24.0), (26.3, 19.6), (18.2, 19.6)], L30)
    observation(ax, (30.9, 31.7),
                [(25.6, 23.3), (30.0, 23.3), (31.3, 20.6), (26.2, 20.6)], MSI)
    line(ax, [(50.0, 47.2), (50.0, 3.15)], width=.56)

    label(ax, 1.8, 9.0, "Both sensors feed the same 30 m HLS grid.", 8.5)
    label(ax, 1.8, 4.8, "Concept illustration", 7.7, color=QUIET)

    x0, x1, y0, y1 = 52.2, 75.6, 28.9, 45.0
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#e8d6aa",
                           edgecolor=RULE, lw=.64, zorder=2))
    polygon(ax, [(x0, y0), (61.7, y0), (68.7, y1), (x0, y1)], "#b6cc9d", "none", z=2.5)
    line(ax, [(61.7, y0), (68.7, y1)], color="#7c946a", width=.88, z=3)
    for x in (56.8, 68.7):
        line(ax, [(x, y0), (x, y1)], color="#ffffff", width=0.68, z=3)
    for y in (33.2, 43.3):
        line(ax, [(x0, y), (x1, y)], color="#ffffff", width=0.68, z=3)
    for (x, y, width, height), color, style, thickness in (
        ((58.0, 33.15, 10.2, 10.2), "#626f72", (0, (1, 2)), 1.25),
        ((56.8, 32.0, 10.2, 10.2), L30, "-", 1.35),
        ((63.4, 35.2, 6.8, 6.8), MSI, (0, (4, 2)), 1.25),
    ):
        ax.add_patch(Rectangle((x, y), width, height, fill=False, edgecolor=color,
                               lw=thickness, ls=style, zorder=7))
    for y, color, style, text in (
        (43.2, "#626f72", (0, (1, 2)), "HLS output cell · 30 m"),
        (37.7, L30, "-", "OLI source · 30 m"),
        (32.2, MSI, (0, (4, 2)), "B8A source · 20 m"),
    ):
        line(ax, [(78.1, y), (81.0, y)], color=color, style=style, width=1.36)
        label(ax, 82.0, y, text, 8.05)
    label(ax, 52.2, 25.8, "Each footprint mixes a different share of crop and soil.", 8.25, color=QUIET)
    line(ax, [(51.5, 22.8), (98.5, 22.8)], width=.6)
    line(ax, [(75.7, 20.9), (75.7, 4.4)], width=.58)
    panel(ax, 51.5, 19.55, "(c)", "Footprint transfer")
    panel(ax, 77.6, 19.55, "(d)", "Error reductions")
    for y, marker, title, detail, color in (
        (15.10, "A", "B08-guided detail", "Retain the 20 m B8A mean", MSI),
        (8.02, "B", "Match 30 m support", "Align before transfer", L30),
    ):
        label(ax, 52.0, y, marker, 10.1, weight="bold", color=color)
        label(ax, 55.4, y, title, 8.6, weight="semibold")
        label(ax, 55.4, y - 2.68, detail, 7.45, color=QUIET)
    overall = stats["benchmarks"]["same.ndvi_mae"]["contrasts"]["HLS"]
    increment = stats["benchmarks"]["same.nirv_mae"]["contrasts"]["A"]
    for y, effect, detail, color in (
        (14.60, overall, f"NDVI MAE\nB vs official HLS\n{overall['n']} dates", L30),
        (8.05, increment, f"NIRv MAE\nB vs A\n{increment['wins']}/{increment['n']} dates\nimproved", MSI),
    ):
        label(ax, 77.4, y, f"{effect['relative_gain']:.1%}", 13.2, weight="bold", color=color)
        label(ax, 87.0, y, detail, 7.5)
    label(ax, 52.2, 2.7, "MAE against held-out L30; A and B use equal calibration budgets.", 7.6, color=QUIET)
    return fig


def color_index(u, v):
    # Fixed schematic edge shared by each lattice. Values carry no physical units.
    signal = u + .28 * v + .075 * np.sin(10 * v)
    return int(np.minimum(4, np.maximum(0, np.floor(7.0 * signal) - 1)))


def plane(ax, x, y, cells, palette, *, scale=1.0, accent=QUIET, offset=0.0, z=4):
    """Draw one oblique support lattice with thickness and editable cell polygons."""
    u = np.array([7.9, -2.5]) * scale
    v = np.array([4.5, 3.65]) * scale
    origin = np.array([x, y]) - (u + v) * .5
    thickness = np.array([0.0, -.64]) * scale

    def projected(a, b):
        return origin + a * u + b * v

    front = [projected(0, 0), projected(1, 0)]
    right = [projected(1, 0), projected(1, 1)]
    for (a, b), color in ((front, palette[2]), (right, palette[3])):
        polygon(ax, [a, b, b + thickness, a + thickness], color, accent, .45, z=z)
    for j in range(cells):
        for i in range(cells):
            a, b = i / cells, j / cells
            c, d = (i + 1) / cells, (j + 1) / cells
            idx = color_index((a + c) / 2 + offset, (b + d) / 2)
            polygon(ax, [projected(a, b), projected(c, b), projected(c, d), projected(a, d)],
                    palette[idx], "#f8fcfd", .30, z=z + 1)
    polygon(ax, [projected(0, 0), projected(1, 0), projected(1, 1), projected(0, 1)],
            "none", accent, .61, z=z + 2)
    return projected


def grid_perimeter(ax, projected, bounds, color, *, style="-", width=1.05, z=12):
    i, j, m, n = bounds
    line(ax, [projected(i, j), projected(m, j), projected(m, n),
              projected(i, n), projected(i, j)], color=color, width=width, style=style, z=z)


def support_stack(ax, x, y, layers, *, scale=1.0):
    return [
        plane(ax, x, y + elevation, cells, colors, scale=scale, accent=color, z=5 + index * 4)
        for index, (elevation, cells, colors, color) in enumerate(layers)
    ]


def receiver_example(ax, x, y, *, shift=None, companion=False):
    """Draw the same field edge and receiving cell in each comparison."""
    width, height = 16.8, 7.2
    tile = Rectangle((x, y), width, height, facecolor="#eee1c4", edgecolor="#a4b0ad",
                     linewidth=.58, zorder=1)
    ax.add_patch(tile)

    # The field boundary is the same before translation in every tile.
    field_edge = np.array([[x + 7.0, y - 2.2], [x + 11.0, y + height + 2.2]])
    movement = np.array((0.0, 0.0) if shift is None else shift)
    moved_edge = field_edge + movement
    green = polygon(ax, [(x - 2, y - 3), *moved_edge, (x - 2, y + height + 3)],
                    "#a9c49d" if companion else "#a4c19a", "none", z=2)
    green.set_clip_path(tile)
    sampling_step = 4.9 if companion else 4.9 / 3.0
    grid_color = "#ffffff"
    for offset in np.arange(1.05, width, sampling_step):
        line(ax, [(x + offset, y), (x + offset, y + height)], color=grid_color, width=.42, z=3)
    for offset in np.arange(.7, height, sampling_step):
        line(ax, [(x, y + offset), (x + width, y + offset)], color=grid_color, width=.42, z=3)
    if shift is not None:
        line(ax, field_edge, color="#646e70", width=.67, style=(0, (2.5, 2.0)), z=4)
        ax.lines[-1].set_clip_path(tile)

    line(ax, moved_edge, color="#526d55", width=.84, z=5)
    ax.lines[-1].set_clip_path(tile)
    receiver_x, receiver_y, receiver_size = x + 6.55, y + 1.15, 4.9
    ax.add_patch(Rectangle((receiver_x, receiver_y), receiver_size, receiver_size,
                           edgecolor="#ffffff", facecolor="none", linewidth=2.1, zorder=7))
    ax.add_patch(Rectangle((receiver_x, receiver_y), receiver_size, receiver_size,
                           edgecolor=L30, facecolor="none", linewidth=1.12, zorder=8))

    if shift is not None:
        center = field_edge.mean(axis=0)
        end = center + movement
        # A short white underlay keeps the displacement legible over the cell.
        line(ax, [center, end], color="white", width=2.65, z=9)
        pointer(ax, center, end, AMBER, size=8.0, width=1.28, z=11)


def fig2():
    fig, ax = canvas(4.70, 66)
    font = 7.75
    left, right = 1.7, 98.2
    split = 53.1
    line(ax, [(split, 49.25), (split, 63.7)], width=.56)

    # The two B8A supports have the same footprint while the fine layer draws
    # the four B08 children within one coarse parent.
    label(ax, left, 64.0, "Shared B8A reconstruction", 10.3, weight="semibold")
    coarse, fine = support_stack(ax, 9.0, 57.2, [
        (-1.55, 3, COARSE, MSI), (1.75, 6, FINE, MSI),
    ], scale=.93)
    for coordinates in ((1/3, 1/3), (2/3, 2/3)):
        line(ax, [coarse(*coordinates), fine(*coordinates)], color=MSI,
             width=.55, style=(0, (2, 2)), z=13)
    grid_perimeter(ax, coarse, (1/3, 1/3, 2/3, 2/3), MSI, width=1.03)
    grid_perimeter(ax, fine, (1/3, 1/3, 2/3, 2/3), MSI, width=1.10)
    label(ax, 16.0, 59.1, "B08 detail · 10 m", 8.1)
    label(ax, 16.0, 55.1, "B8A mean · 20 m", 8.1)
    pointer(ax, (31.7, 57.6), (35.6, 57.6), MSI)
    conserved = plane(ax, 42.0, 57.6, 6, FINE, scale=.96, accent=MSI)
    grid_perimeter(ax, conserved, (1/3, 1/3, 2/3, 2/3), MSI, width=1.15)
    label(ax, 42.0, 52.72, "Conserve B8A mean", 8.0, weight="semibold", align="center")
    label(ax, left, 50.35, "S30 red and narrow NIR feed both companions.", font, color=QUIET)

    # Same 60 m scene extent in the schematic. The common support contains
    # 2 × 2 cells at 30 m. Displaying it on a finer lattice does not restore detail.
    label(ax, 55.0, 64.0, "Scale-matched registration for B", 10.1, weight="semibold")
    input_x, matched_x, search_x = 60.9, 75.0, 91.0
    support_stack(ax, input_x, 58.9, [
        (-1.28, 6, VISIBLE, MSI), (1.15, 4, PAN, L30),
    ], scale=.82)
    msi_grid, pan_grid = support_stack(ax, matched_x, 58.9, [
        (-1.28, 2, VISIBLE, MSI), (1.15, 2, PAN, L30),
    ], scale=.82)
    for coordinates in ((0, 0), (1, 0), (1, 1)):
        line(ax, [msi_grid(*coordinates), pan_grid(*coordinates)], color=QUIET,
             width=.53, style=(0, (2, 2)), z=13)
    grid_perimeter(ax, msi_grid, (0, 0, .5, .5), MSI, width=1.05)
    grid_perimeter(ax, pan_grid, (0, 0, .5, .5), L30, width=1.08)
    search_grid = plane(ax, search_x, 58.97, 2, PAN, scale=.90, accent=L30)
    # Use the coarse field as the base and overlay the finer numerical lattice.
    for axis_fraction in (.25, .75):
        line(ax, [search_grid(axis_fraction, 0), search_grid(axis_fraction, 1)],
             color="white", width=.54, style=(0, (2, 2)), z=10)
        line(ax, [search_grid(0, axis_fraction), search_grid(1, axis_fraction)],
             color="white", width=.54, style=(0, (2, 2)), z=10)
    grid_perimeter(ax, search_grid, (.05, .12, .55, .62), QUIET, style=(0, (2, 2)), width=.8)
    grid_perimeter(ax, search_grid, (.32, .27, .82, .77), AMBER, width=1.18)
    pointer(ax, search_grid(.31, .36), search_grid(.57, .52), AMBER, size=8.5, width=1.12, z=14)
    for a, b in ((66.6, 69.3), (80.6, 84.8)):
        pointer(ax, (a, 58.97), (b, 58.97), L30, size=8.0)
    for x, top, bottom in (
        (input_x, "PAN · 15 m", "MSI visible · 10 m"),
        (matched_x, "Match both on", "Landsat 30 m"),
        (search_x, "Estimate offset", "15 m search grid"),
    ):
        label(ax, x, 53.03, top, font, weight="semibold", align="center")
        label(ax, x, 50.84, bottom, font, color=QUIET, align="center")

    line(ax, [(left, 48.4), (right, 48.4)], width=.60)
    label(ax, left, 46.71, "Paired dates and common QA", 7.65, color=QUIET)
    # Only the shared reflectance inputs fork into A and B. The amber guide
    # instead associates B's geometry estimate with the B column.
    fork_level = 46.26
    line(ax, [(42.0, 51.40), (42.0, fork_level), (79.45, fork_level)], color=MSI, width=.82)
    line(ax, [(42.0, fork_level), (38.40, fork_level)], color=MSI, width=.82)
    for center in (38.40, 79.45):
        pointer(ax, (center, fork_level), (center, 44.7), MSI, size=7.0, width=.78)
    line(ax, [(38.0, 50.35), (42.0, 50.35)], color=QUIET, width=.58)
    pointer(ax, (91.0, 49.47), (91.0, 44.7), AMBER, size=7.3, width=.88)

    # The central comparison pairs the same plane-view field and receiver.
    # B uses the same illustrative displacement in both branches.
    a_x, b_x = 19.1, 60.7
    for x, shade, color, name, title in (
        (a_x, "#e9f3ed", MSI, "A", "Base footprint transfer"),
        (b_x, "#e9f1f8", L30, "B", "Enhanced footprint transfer"),
    ):
        ax.add_patch(Rectangle((x, 41.18), 37.55, 3.45, facecolor=shade, edgecolor="none", zorder=1))
        line(ax, [(x, 44.63), (x + 37.55, 44.63)], color=color, width=.54)
        label(ax, x + 1.12, 42.88, name, 10.15, weight="bold", color=color)
        label(ax, x + 4.41, 42.88, title, 8.8, weight="semibold")

    line(ax, [(58.68, 41.12), (58.68, 20.5)], width=.47)
    line(ax, [(left, 30.52), (right, 30.52)], width=.52)
    label(ax, left, 36.62, "Native transfer", 8.65, weight="semibold")
    label(ax, left, 34.04, "Landsat footprints", font, color=QUIET)
    label(ax, left, 25.90, "S30 companion", 8.65, weight="semibold")
    label(ax, left, 23.33, "Fixed HLS 30 m", font, color=QUIET)
    displacement_b = (2.28, .29)
    for x, y, move, companion, title, detail in (
        (a_x, 32.03, None, False, "Zero shift", "One native ratio input"),
        (b_x, 32.03, displacement_b, False, "Matched offset", "Two native ratio inputs"),
        (a_x, 21.35, (-2.12, .30), True, "Original PAN offset", "Shift S30 on HLS grid"),
        (b_x, 21.35, displacement_b, True, "Same matched offset", "Shift S30 on HLS grid"),
    ):
        receiver_example(ax, x + .7, y, shift=move, companion=companion)
        label(ax, x + 19.0, y + 4.98, title, 8.2, weight="semibold",
              color=INK if move is None else AMBER)
        label(ax, x + 19.0, y + 2.25, detail, font, color=QUIET)

    # Each column is fitted and averaged separately. The neutral evaluation
    # strip has its own distinct component and product reference labels.
    line(ax, [(left, 19.58), (right, 19.58)], width=.56)
    label(ax, left, 17.68, "Separate L30 donor fits", 8.55, weight="semibold")
    label(ax, 26.55, 17.68, "32 per quadrant, at least 600 m from the held quadrant", font, color=QUIET)
    for x, color, name in ((a_x, MSI, "A"), (b_x, L30, "B")):
        label(ax, x + .05, 13.80, name, 9.0, weight="bold", color=color)
        label(ax, x + 2.72, 13.80, "Red and NIR band means → NDVI, NIRv", 8.12)
    label(ax, left, 13.80, "30 m outputs", 8.5, weight="semibold")

    line(ax, [(left, 11.68), (right, 11.68)], color="#869da1", width=.82, style=(0, (3, 2)))
    label(ax, left, 9.70, "Component checks", 8.55, weight="semibold")
    label(ax, 51.8, 9.70, "Product checks for A and B", 8.55, weight="semibold")
    line(ax, [(49.9, 8.75), (49.9, 1.7)], width=.48)
    for x, title, detail in (
        (left, "Airborne optical fields", "B8A reconstruction"),
        (25.85, "Held-out SWIR2", "Registration scale"),
        (51.8, "Held-out L30", "Same-day agreement"),
        (76.25, "Two L30 dates", "Single-endpoint substitution"),
    ):
        label(ax, x, 6.05, title, 8.3, weight="semibold")
        label(ax, x, 3.25, detail, 7.75, color=QUIET)
    return fig
