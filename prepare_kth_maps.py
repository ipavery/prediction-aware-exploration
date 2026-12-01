#!/usr/bin/env python3
"""Prepare DatasetWithSplit[Final] occupancy/valid-space maps for PIPE/MAPEX.

Input: <source>/<Train|Validate|Test>/<building>/<floor>/*_rotated.npy.
All matching *_rotated_validspace.npy and numbered *_validspace_2.npy, etc.
are unioned: these are additional valid regions of the SAME floor.

Output: <output>/<stable_map_id>/{occ_map.npy,valid_space.npy}, manifest.csv,
and preparation_summary.json. Output arrays are uint8, occupancy {0,254},
valid-space {0,255}. Source arrays are never modified.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

SPLITS = ("Train", "Validate", "Test")
FIELDS = (
    "map_id", "split", "source_building", "source_floor", "source_occ",
    "source_valid_space", "source_valid_spaces", "valid_space_variants",
    "height", "width", "free_cells", "valid_cells", "valid_free_cells",
    "valid_cells_on_obstacles", "occ_dtype", "valid_space_dtype",
)

def find_dataset_root(path):
    """Accept split folders directly or nested inside dataset wrapper folders."""
    path = Path(path).expanduser().resolve()
    if all((path / s).is_dir() for s in SPLITS):
        return path
    candidates = [path]
    found = []
    for _depth in range(4):
        found.extend(p for p in candidates if all((p / s).is_dir() for s in SPLITS))
        candidates = [child for p in candidates if p.is_dir() and p not in found
                      for child in sorted(p.iterdir())
                      if child.is_dir() and not child.name.startswith((".", "__"))
                      and child.name.lower().startswith("datasetwithsplit")]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError("Multiple datasets found; choose --source explicitly: "
                         + ", ".join(str(p) for p in found))
    raise ValueError(f"Could not find Train, Validate, and Test under {path}")

def safe_name(value):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return re.sub(r"_+", "_", value).strip("._-") or "map"

def map_id_for(relative_occ):
    """Bound path length and avoid collisions from Unicode sanitization."""
    relative_occ = Path(relative_occ)
    split, building, floor = relative_occ.parts[:3]
    label = safe_name(f"{split}__{building}__{floor}")[:95].rstrip("._-")
    digest = hashlib.sha256(relative_occ.as_posix().encode("utf-8")).hexdigest()[:12]
    return f"{label}__{digest}"

def valid_space_paths(occ_path):
    prefix = occ_path.stem + "_validspace"
    pattern = re.compile(re.escape(prefix) + r"(?:_([1-9][0-9]*))?\.npy$")
    matches = []
    for path in occ_path.parent.glob(prefix + "*.npy"):
        match = pattern.fullmatch(path.name)
        if match:
            matches.append((int(match.group(1) or 1), path))
    return [p for _index, p in sorted(matches)]

def load_pair(occ_path, masks):
    import numpy as np
    occ = np.load(occ_path, allow_pickle=False)
    if occ.ndim != 2 or not occ.size:
        raise ValueError(f"occupancy must be a nonempty 2D array, got {occ.shape}")
    if not np.all((occ == 0) | (occ == 254) | (occ == 255)):
        raise ValueError("occupancy must contain only 0, 254, or 255")
    if not np.any(occ == 0) or not np.any(occ > 0):
        raise ValueError("occupancy needs occupied and free cells")
    output_occ = np.where(occ > 0, 254, 0).astype(np.uint8)
    valid = np.zeros(occ.shape, dtype=bool)
    if not masks:
        raise ValueError("no matching valid-space masks")
    for mask_path in masks:
        mask = np.load(mask_path, allow_pickle=False)
        if mask.shape != occ.shape:
            raise ValueError(f"mask {mask_path.name}: {mask.shape} != {occ.shape}")
        if not np.issubdtype(mask.dtype, np.number) and mask.dtype != np.bool_:
            raise ValueError(f"mask {mask_path.name}: expected numeric or boolean values")
        if not np.all(np.isfinite(mask)) or np.any(mask < 0):
            raise ValueError(f"mask {mask_path.name}: negative/non-finite values")
        valid |= mask > 0
    if not valid.any() or not np.any(valid & (output_occ > 0)):
        raise ValueError("no valid free cells available for exploration starts")
    return output_occ, valid.astype(np.uint8) * 255

def atomic_save_npy(path, array):
    import numpy as np
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(temporary, path)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("DatasetWithSplitFinal"))
    parser.add_argument("--output", type=Path, default=Path("datasetwithsplitfinal_maps"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true", help="Replace generated arrays")
    mode.add_argument("--resume", action="store_true",
                      help="Keep existing arrays only when identical to converted source")
    parser.add_argument("--skip-invalid", action="store_true",
                        help="Explicitly allow partial conversion; errors remain in summary")
    args = parser.parse_args(argv)
    try:
        source_root = find_dataset_root(args.source)
    except ValueError as exc:
        parser.error(str(exc))
    output_root = args.output.expanduser().resolve()
    if (output_root == source_root or source_root in output_root.parents
            or output_root in source_root.parents):
        parser.error("Source and output directories must not contain one another")
    try:
        import numpy as np
    except ImportError:
        parser.error("NumPy is required; use the Python environment used for PIPE/LaMa")
    sources = [p for split in SPLITS
               for p in sorted((source_root / split).rglob("*_rotated.npy"))]
    if not sources:
        parser.error("No *_rotated.npy occupancy arrays found")
    ids = [map_id_for(p.relative_to(source_root)) for p in sources]
    if len(set(ids)) != len(ids):
        parser.error("Unexpected map ID hash collision")
    if not args.overwrite and not args.resume:
        existing = [map_id for map_id in ids if (output_root / map_id).exists()]
        if existing:
            parser.error(f"{len(existing)} map folders already exist; use --resume or --overwrite")
    output_root.mkdir(parents=True, exist_ok=True)
    entries, errors = [], []
    written = resumed = 0
    for index, (occ_path, map_id) in enumerate(zip(sources, ids), 1):
        relative = occ_path.relative_to(source_root)
        masks = valid_space_paths(occ_path)
        try:
            occ, valid = load_pair(occ_path, masks)
            destination = output_root / map_id
            destination.mkdir(exist_ok=True)
            paths = (destination / "occ_map.npy", destination / "valid_space.npy")
            same = False
            if args.resume and all(p.is_file() for p in paths):
                same = all(np.array_equal(np.load(p, allow_pickle=False), a)
                           for p, a in zip(paths, (occ, valid)))
                if not same:
                    raise ValueError("existing output differs from source; use --overwrite")
            if same:
                resumed += 1
            else:
                for path, array in zip(paths, (occ, valid)):
                    atomic_save_npy(path, array)
                written += 1
            entries.append(dict(zip(FIELDS, (
                map_id, relative.parts[0], relative.parts[1], relative.parts[2],
                relative.as_posix(), masks[0].relative_to(source_root).as_posix(),
                json.dumps([p.relative_to(source_root).as_posix() for p in masks], ensure_ascii=False),
                len(masks), occ.shape[0], occ.shape[1], int(np.count_nonzero(occ)),
                int(np.count_nonzero(valid)), int(np.count_nonzero((valid > 0) & (occ > 0))),
                int(np.count_nonzero((valid > 0) & (occ == 0))), str(occ.dtype), str(valid.dtype),
            ))))
        except (ValueError, OSError, EOFError) as exc:
            errors.append({"source_occ": relative.as_posix(), "error": str(exc)})
        if index % 50 == 0 or index == len(sources):
            print(f"Checked {index}/{len(sources)} floors; {len(entries)} ready, {len(errors)} errors", flush=True)
    manifest = output_root / "manifest.csv"
    with manifest.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(entries)
    os.replace(manifest.with_suffix(".csv.tmp"), manifest)
    summary = {
        "source_root": str(source_root), "output_root": str(output_root),
        "source_floors": len(sources), "prepared_maps": len(entries),
        "split_counts": dict(Counter(e["split"] for e in entries)),
        "source_valid_space_masks": sum(e["valid_space_variants"] for e in entries),
        "floors_with_multiple_valid_masks": sum(e["valid_space_variants"] > 1 for e in entries),
        "valid_space_policy": "union all numbered masks for the same occupancy floor",
        "written": written, "resumed": resumed, "errors": errors,
        "height_range": [min((e["height"] for e in entries), default=0), max((e["height"] for e in entries), default=0)],
        "width_range": [min((e["width"] for e in entries), default=0), max((e["width"] for e in entries), default=0)],
        "output_array_bytes": sum((output_root / e["map_id"] / name).stat().st_size
                                  for e in entries for name in ("occ_map.npy", "valid_space.npy")),
        "valid_cells_on_obstacles": sum(e["valid_cells_on_obstacles"] for e in entries),
    }
    (output_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(entries)}/{len(sources)} maps; splits={summary['split_counts']}")
    print(f"Unioned {summary['source_valid_space_masks']} valid-space masks; manifest: {manifest}")
    for error in errors[:20]:
        print(f"ERROR: {error['source_occ']}: {error['error']}", file=sys.stderr)
    return 1 if errors and not args.skip_invalid else 0

if __name__ == "__main__":
    raise SystemExit(main())

