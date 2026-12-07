"""Export logged training losses and their update indices."""

import csv
from html import escape
import json
import math
from pathlib import Path

from .run import write_json


COMPONENTS = ("objective", "anchor", "consistency", "penalty")


def logged_losses(source):
    rows = [json.loads(line) for line in (source / "training.jsonl").read_text().splitlines()]
    selected = json.loads((source / "training_summary.json").read_text())["selected_step"]
    steps = [row["step"] for row in rows]
    if not rows or steps[-1] != 200000 or any(b <= a for a, b in zip(steps, steps[1:])) or selected not in steps:
        raise ValueError("Incomplete or unordered formal training curve")
    normalized = []
    for row in rows:
        values = dict(step=row["step"])
        for split, old_key in (("train", "normalized_train_mse"), ("validation", "normalized_val_mse")):
            for component in COMPONENTS:
                key = f"{split}_{component}"
                value = row[key] if "train_objective" in row else row[old_key] if component in ("objective", "anchor") else 0.
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Nonfinite or negative logged loss")
                values[key] = value
        normalized.append(values)
    return normalized, selected


def curve_svg(rows, selected, title, destination):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="680" viewBox="0 0 1200 680">',
             '<rect width="1200" height="680" fill="white"/>',
             '<g font-family="sans-serif" font-size="12" fill="#222">',
             f'<text x="600" y="25" text-anchor="middle" font-size="16">{escape(title)}</text>',
             '<text x="600" y="48" text-anchor="middle">Logged values; linear axes; penalty is unweighted; dashed line: selected checkpoint</text>']
    for index, component in enumerate(COMPONENTS):
        left, top, width, height = 80 + (index % 2)*580, 100 + (index // 2)*300, 480, 200
        maximum = max(row[f"{split}_{component}"] for row in rows for split in ("train", "validation"))
        upper = maximum * 1.05 if maximum else 1.
        x = lambda step: left + width*step/200000
        y = lambda value: top + height*(1-value/upper)
        label = "anchor / FM" if component == "anchor" else component
        parts.append(f'<text x="{left+width/2}" y="{top-22}" text-anchor="middle">{label}</text>')
        for fraction in (0., .5, 1.):
            value, pos = fraction*upper, y(fraction*upper)
            parts.extend((f'<path d="M{left} {pos:.3f} h{width}" stroke="#ddd"/>',
                          f'<text x="{left-8}" y="{pos+4:.3f}" text-anchor="end">{value:.3g}</text>'))
        for step in (0, 100000, 200000):
            parts.append(f'<text x="{x(step):.3f}" y="{top+height+20}" text-anchor="middle">{step//1000}k</text>')
        for split, color, offset in (("train", "#2463bc", 0), ("validation", "#cf4c29", 100)):
            points = " ".join(f'{x(row["step"]):.3f},{y(row[f"{split}_{component}"]):.3f}' for row in rows)
            parts.extend((f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.3"/>',
                          f'<text x="{left+offset}" y="{top+height+42}" fill="{color}">{split}</text>'))
        parts.append(f'<path d="M{x(selected):.3f} {top} v{height}" stroke="#555" stroke-dasharray="4 4"/>')
    parts.append('</g></svg>')
    with destination.open("x") as handle:
        handle.write("\n".join(parts))


def export_training_curves(provenance, output):
    # Validate every source before creating any delivery artifacts.
    prepared = []
    for entry in provenance:
        source = Path(entry["checkpoint"]).parent
        rows, selected = logged_losses(source)
        prepared.append((entry, source, rows, selected))
    destination = output / "training_curves"
    destination.mkdir()
    manifest = []
    with (destination / "losses.csv").open("x") as handle:
        columns = ("generator", "arm", "seed", "step", *(f"{split}_{component}"
                   for split in ("train", "validation") for component in COMPONENTS))
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for entry, source, rows, selected in prepared:
            identity = {key: entry[key] for key in ("generator", "arm", "seed")}
            name = f'{entry["generator"]}-{entry["arm"]}-seed{entry["seed"]}.svg'
            curve_svg(rows, selected, name[:-4], destination / name)
            writer.writerows(dict(**identity, **row) for row in rows)
            manifest.append(dict(**identity, source_log=str(source / "training.jsonl"),
                                 selected_step=selected, curve=name, recorded_steps=len(rows)))
    write_json(destination / "index.json", dict(models=manifest, descriptive_only=True,
        note="Original logged values without smoothing; Euler consistency and absent penalties are zero. T2a straight objective equals its FM loss."))
    return manifest
