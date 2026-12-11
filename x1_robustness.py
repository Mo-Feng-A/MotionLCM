"""Calculate the registered X1 robustness diagnostics from cached joints."""

from pathlib import Path

import numpy as np

from g0a_stats import FEET, FPS, GROUND_CONTACT_HEIGHT, SLIP_DISTANCE, motion_metrics


FOOT_HEIGHTS = (0.03, 0.05, 0.08)
HORIZONTAL_DISPLACEMENTS = (0.015, 0.025, 0.04)
TERTILES = ("slow", "medium", "fast")
REFERENCES = {
    "A1": ("A1",),
    "T50": ("T50", "T50-1234"),
    "S4": ("S4", "S4-1234"),
    "B-4-w7.5": ("B-4-w7.5", "B-4-w7.5-1234", "first"),
}


def _measure_cache(path):
    with np.load(Path(path), allow_pickle=False) as source:
        fields = {"ids", "lengths", "joints"}
        if not fields.issubset(source.files):
            return None, sorted(fields.difference(source.files))
        ids = source["ids"]
        lengths = source["lengths"]
        joints = source["joints"]
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in ("U", "S") or len(ids) != len(joints)
            or len(set(ids.tolist())) != len(ids)):
        raise ValueError(f"Invalid or duplicate joint-cache IDs in {path}")

    base = motion_metrics(joints, lengths)
    grid = np.empty((len(ids), len(FOOT_HEIGHTS), len(HORIZONTAL_DISPLACEMENTS)))
    skate_q05 = np.empty(len(ids))
    cover_q05 = np.empty(len(ids))
    contact_speed_sum = 0.0
    contact_speed_count = 0
    for i, length in enumerate(lengths):
        feet = np.asarray(joints[i, :length], dtype=np.float64)[:, FEET, :]
        heights = feet[:, :, 1]
        displacement = np.linalg.norm(np.diff(feet[:, :, (0, 2)], axis=0), axis=-1)
        heights_relative = heights - heights.min()
        contact = heights_relative[:, :, None] < np.asarray(FOOT_HEIGHTS)
        adjacent_contact = contact[:-1] & contact[1:]
        moved = displacement[:, :, None] > np.asarray(HORIZONTAL_DISPLACEMENTS)
        grid[i] = (adjacent_contact[:, :, :, None] & moved[:, :, None, :]).any(axis=1).mean(axis=0)

        contact_q05 = heights - np.quantile(heights, 0.05) < GROUND_CONTACT_HEIGHT
        cover_q05[i] = contact_q05.any(axis=1).mean()
        skate_q05[i] = (contact_q05[:-1] & contact_q05[1:]
                        & (displacement > SLIP_DISTANCE)).any(axis=1).mean()

        default_contact = heights_relative < GROUND_CONTACT_HEIGHT
        selected = displacement[default_contact[:-1] & default_contact[1:]]
        contact_speed_sum += float(selected.sum()) * FPS
        contact_speed_count += len(selected)

    return {
        "ids": ids,
        "lengths": lengths,
        **base,
        "skate_grid": grid,
        "skate_q05": skate_q05,
        "cover_q05": cover_q05,
        "contact_speed_sum": contact_speed_sum,
        "contact_speed_count": contact_speed_count,
    }, []


def _row(data, source_key, masks):
    baselines = {
        "jerk_med": float(np.median(data["jerk"])),
        "skate_ratio": float(np.mean(data["skate_ratio"])),
        "contact_cover": float(np.mean(data["contact_cover"])),
    }
    grid = data["skate_grid"].mean(axis=0)
    count = data["contact_speed_count"]
    speed = data["contact_speed_sum"] / count if count else None
    strata = {}
    for name, mask in masks.items():
        size = int(mask.sum())
        strata[name] = {
            "count": size,
            "jerk_med": float(np.median(data["jerk"][mask])) if size else None,
            "skate_ratio": float(data["skate_ratio"][mask].mean()) if size else None,
        }
    return {
        "source_key": source_key,
        "sample_count": len(data["ids"]),
        "baseline": baselines,
        "skate_grid": [
            {"foot_height_m": height, "horizontal_displacement_m_per_frame": movement,
             "skate_ratio": float(grid[i, j])}
            for i, height in enumerate(FOOT_HEIGHTS)
            for j, movement in enumerate(HORIZONTAL_DISPLACEMENTS)
        ],
        "ground_q05": {"skate_ratio": float(data["skate_q05"].mean()),
                       "contact_cover": float(data["cover_q05"].mean())},
        "contact_foot_horizontal_speed": {"mean_m_per_s": speed, "contact_transition_count": count},
        "gt_speed_tertiles": strata or None,
    }


def _diagnostics(row):
    for point in row["skate_grid"]:
        height = point["foot_height_m"]
        distance = point["horizontal_displacement_m_per_frame"]
        yield f"skate_grid/{height:.2f}/{distance:.3f}", "skate_ratio", point["skate_ratio"]
    for metric, value in row["ground_q05"].items():
        yield f"ground_q05/{metric}", metric, value
    yield ("contact_foot_horizontal_speed/mean_m_per_s", "skate_ratio",
           row["contact_foot_horizontal_speed"]["mean_m_per_s"])
    for name, metrics in (row["gt_speed_tertiles"] or {}).items():
        for metric in ("jerk_med", "skate_ratio"):
            yield f"gt_speed_tertiles/{name}/{metric}", metric, metrics[metric]


def _ordering(rows):
    teacher = rows.get("T50")
    if teacher is None:
        return {"teacher": "T50", "available": False, "comparisons": [], "flips": [],
                "reason": "T50 seed 1234 has no usable joint cache"}

    teacher_diagnostics = {key: value for key, _, value in _diagnostics(teacher)}
    comparisons = []
    for student_name in ("S4", "B-4-w7.5"):
        student = rows.get(student_name)
        if student is None:
            continue
        for key, metric, value in _diagnostics(student):
            reference = teacher_diagnostics[key]
            if value is None or reference is None:
                continue
            baseline_delta = student["baseline"][metric] - teacher["baseline"][metric]
            variant_delta = value - reference
            comparisons.append({
                "student": student_name, "teacher": "T50", "variant": key,
                "baseline_student_minus_teacher": baseline_delta,
                "variant_student_minus_teacher": variant_delta,
                "flipped": baseline_delta * variant_delta < 0,
            })
    return {"teacher": "T50", "available": bool(comparisons), "comparisons": comparisons,
            "flips": [row for row in comparisons if row["flipped"]]}


def robustness_report(joint_sources, *, truth_key="GT"):
    """Read aligned caches and report paired student/teacher robustness diagnostics.

    `joint_sources` maps registered reference or candidate names to NPZ paths.
    Missing caches stay unavailable. Only GT determines the speed strata.
    """
    collected = {}
    unavailable = {}
    expected = {truth_key: (truth_key,), **REFERENCES}
    canonical_records = None
    for key, aliases in expected.items():
        source_key = next((alias for alias in aliases if joint_sources.get(alias) is not None), None)
        if source_key is None:
            unavailable[key] = {"reason": "joint cache not supplied"}
            continue
        path = Path(joint_sources[source_key])
        if not path.is_file():
            unavailable[key] = {"reason": "joint cache file missing", "path": str(path)}
            continue
        measured, missing = _measure_cache(path)
        if measured is None:
            unavailable[key] = {"reason": "cache lacks joint diagnostic inputs",
                                "missing_fields": missing, "path": str(path)}
            continue
        records = (measured["ids"], measured["lengths"])
        if canonical_records is None:
            canonical_records = records
        elif any(not np.array_equal(expected, actual)
                 for expected, actual in zip(canonical_records, records)):
            raise ValueError(f"Joint cache {path} has different row IDs, lengths or ordering")
        collected[key] = (measured, source_key)

    masks = {}
    cutoffs = None
    if truth_key in collected:
        speed = collected[truth_key][0]["mean_speed"]
        low, high = np.quantile(speed, [1 / 3, 2 / 3])
        cutoffs = [float(low), float(high)]
        masks = dict(zip(TERTILES, (speed <= low, (speed > low) & (speed <= high), speed > high)))

    rows = {key: _row(data, alias, masks) for key, (data, alias) in collected.items()}
    return {
        "truth_key": truth_key,
        "rows": rows,
        "unavailable": unavailable,
        "ordering": _ordering(rows),
        "gt_speed_tertile_cutoffs_m_per_s": cutoffs,
        "definitions": {
            "skate_grid": "mean per-ID ratio of valid transitions with any foot moving beyond threshold while both endpoints contact; sequence minimum foot height as ground",
            "ground_q05": "5th percentile of all four foot heights across the sequence; original thresholds retained",
            "contact_foot_horizontal_speed": "arithmetic mean over valid foot transitions with both endpoint heights below 0.05 m relative to sequence minimum ground; zero motion transitions included; metres per second",
            "gt_speed_tertiles": "GT per-ID mean joint speed cutoffs are the linear 1/3 and 2/3 quantiles; ties at cutoffs assigned to the lower stratum",
            "ordering_flip": "strict sign reversal relative to the corresponding whole-val default metric; contact foot speed compared with the default skate ordering",
        },
    }
