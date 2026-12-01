"""Cache simulated satellite footprints once per distinct collected ground truth.

The cache is keyed by decoded GT pixels, generation settings, and an algorithm
version. Feed the *saved* GT PNG to retain exactly the simulator's crop/scale.
Call ``ensure_cached_prior`` once per run, then ``link_prior`` for every saved
snapshot. Repeated starts on the same map share the expensive computation.
Requires only NumPy and Pillow; no exploration or model imports are needed.
"""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
from PIL import Image

if __package__:
    from . import generate_satellite_priors as generator
else:
    import generate_satellite_priors as generator


ALGORITHM_VERSION = 2
DEFAULT_PRIOR_CONFIG = {
    "method": "closed-envelope",
    "close_radius": 3,
    "min_component": 64,
    "shift_px": 3,
    "rotate_deg": 2.0,
    "scale_jitter": 0.02,
    "boundary_jitter": 1,
    "uncertainty_samples": 16,
    "seed": 17,
}


def validate_config(config=None):
    """Return a complete, JSON-serializable configuration or raise ValueError."""
    supplied = dict(config or {})
    unknown = supplied.keys() - DEFAULT_PRIOR_CONFIG.keys()
    if unknown:
        raise ValueError("Unknown satellite prior settings: " + ", ".join(sorted(unknown)))
    result = dict(DEFAULT_PRIOR_CONFIG, **supplied)
    if result["method"] not in ("closed-envelope", "convex-hull"):
        raise ValueError("method must be closed-envelope or convex-hull")
    for name in ("close_radius", "min_component", "shift_px", "boundary_jitter",
                 "uncertainty_samples", "seed"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(name + " must be an integer")
        result[name] = int(value)
        if name != "seed" and value < (1 if name in ("min_component", "uncertainty_samples") else 0):
            raise ValueError(name + " is outside its allowed range")
    for name in ("rotate_deg", "scale_jitter"):
        value = float(result[name])
        if not math.isfinite(value) or value < 0 or (name == "scale_jitter" and value >= 1):
            raise ValueError(name + " is outside its allowed range")
        result[name] = value
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _cache_lock(path, timeout=600):
    """Use an OS lock so worker termination cannot leave a stale lock behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
        else:
            import fcntl
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for satellite cache: " + str(path))
                time.sleep(0.1)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _existing_cache(prior_path, metadata_path, identity):
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["identity"] != identity or _sha256(prior_path) != metadata["prior_sha256"]:
            return None
        with Image.open(prior_path) as image:
            if image.mode != "L" or list(reversed(image.size)) != metadata["shape"]:
                return None
            image.verify()
        return metadata
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ensure_cached_prior(gt_png, cache_root, config=None, source_shape=None):
    """Return an integrity-checked prior, generating it only on a cache miss.

    The result is a JSON-serializable dictionary containing ``prior_path``,
    ``metadata_path``, ``cache_key``, ``shape``, and ``prior_sha256``. Interrupted
    or corrupted cache writes are rebuilt under an interprocess lock. Different
    settings receive different cache entries rather than reusing stale priors.

    ``source_shape`` is the original occupancy NPY's (height, width), before the
    simulator's 2x reduction. An odd source dimension makes block reduction add
    an entirely occupied final row/column. Exclude those known artificial cells
    from footprint extraction without changing GT or prior dimensions.
    """
    config = validate_config(config)
    gt, walls = generator.read_gt(Path(gt_png))
    if source_shape is not None:
        if (not isinstance(source_shape, (list, tuple)) or len(source_shape) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
                       or value < 1 for value in source_shape)):
            raise ValueError('source_shape must contain two positive integer dimensions')
        source_shape = [int(value) for value in source_shape]
        if tuple((value + 1) // 2 for value in source_shape) != gt.shape:
            raise ValueError('GT shape does not match the source occupancy shape reduced by two')
        if source_shape[0] % 2:
            walls[-1, :] = False
        if source_shape[1] % 2:
            walls[:, -1] = False
    content_sha = hashlib.sha256(str(gt.shape).encode("ascii") + gt.tobytes()).hexdigest()
    identity = {"algorithm_version": ALGORITHM_VERSION,
                "gt_content_sha256": content_sha, "config": config,
                "source_shape": source_shape}
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    directory = Path(cache_root).expanduser().resolve() / cache_key[:2]
    prior_path = directory / (cache_key + ".png")
    metadata_path = directory / (cache_key + ".json")
    with _cache_lock(directory / (cache_key + ".lock")):
        metadata = _existing_cache(prior_path, metadata_path, identity)
        if metadata is None:
            clean = generator.extract_footprint(walls, config["close_radius"],
                                                config["min_component"], config["method"])
            prior, generation = generator.uncertain_footprint(
                clean, generator.sample_rng(content_sha, config["seed"]),
                config["uncertainty_samples"], config["shift_px"], config["rotate_deg"],
                config["scale_jitter"], config["boundary_jitter"])
            if not np.any(prior):
                raise ValueError("Perturbation removed the entire footprint: " + str(gt_png))
            warnings = []
            filled_pixels = int((clean & ~walls).sum())
            if filled_pixels < int(walls.sum()):
                warnings.append("Little enclosed interior recovered; inspect footprint extraction")
            if prior[0].any() or prior[-1].any() or prior[:, 0].any() or prior[:, -1].any():
                warnings.append("Prior touches image edge; footprint may be clipped")
            temporary = directory / ("." + cache_key + "." + uuid.uuid4().hex + ".png")
            temporary_metadata = temporary.with_suffix(".json")
            try:
                Image.fromarray(np.rint(np.clip(prior, 0, 1) * 255).astype(np.uint8)).save(temporary)
                metadata = {
                    "identity": identity, "cache_key": cache_key,
                    "shape": list(gt.shape), "prior_sha256": _sha256(temporary),
                    "clean_footprint_pixels": int(clean.sum()),
                    "filled_interior_pixels": filled_pixels,
                    "generation": generation, "warnings": warnings,
                }
                temporary_metadata.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")
                os.replace(str(temporary), str(prior_path))
                os.replace(str(temporary_metadata), str(metadata_path))
            finally:
                for path in (temporary, temporary_metadata):
                    if path.exists():
                        path.unlink()
    return dict(metadata, prior_path=str(prior_path), metadata_path=str(metadata_path))


def link_prior(cached_prior, destination_png):
    """Atomically publish a matching prior filename using a hardlink or copy.

    Existing files are accepted only when their encoded bytes match the cached
    prior. A conflicting output is an error, preventing mixed configurations on
    resume. Returns ``existing``, ``hardlink``, or ``copy``.
    """
    source = Path(cached_prior["prior_path"])
    destination = Path(destination_png)
    if destination.parent.name in ("global_gt", "global_obs"):
        raise ValueError("Satellite output must be separate from GT and observations")
    expected_sha = cached_prior["prior_sha256"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if _sha256(destination) != expected_sha:
            raise FileExistsError("Existing satellite prior conflicts with this collection: " + str(destination))
        return "existing"
    temporary = destination.with_name("." + destination.stem + "." + uuid.uuid4().hex + ".tmp.png")
    try:
        try:
            os.link(str(source), str(temporary))
            method = "hardlink"
        except OSError:
            shutil.copyfile(str(source), str(temporary))
            method = "copy"
        if _sha256(temporary) != expected_sha:
            raise ValueError("Satellite cache changed or copy failed: " + str(source))
        # Collection orchestration assigns one owner per snapshot. Recheck to
        # catch accidental competing owners before the atomic publication.
        if destination.exists():
            if _sha256(destination) != expected_sha:
                raise FileExistsError("Conflicting satellite output: " + str(destination))
            return "existing"
        os.replace(str(temporary), str(destination))
        return method
    finally:
        if temporary.exists():
            temporary.unlink()


def attach_priors(gt_paths, satellite_dir, cache_root, config=None, source_shape=None):
    """Attach priors to GT paths, reusing the cache for repeated map content."""
    result = []
    for gt_path in gt_paths:
        cached = ensure_cached_prior(gt_path, cache_root, config, source_shape=source_shape)
        destination = Path(satellite_dir) / Path(gt_path).name
        method = link_prior(cached, destination)
        result.append({"name": destination.name, "cache_key": cached["cache_key"],
                       "prior_path": str(destination), "method": method})
    return result
