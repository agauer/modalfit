"""
datafed_integration.py
=======================
DataFed integration: scan a sample's experiment tree by Sample ID,
identify experiments by their {instrument: technique} metadata, and pull
all linked data files into a local working directory grouped by technique.

Tree shape (as used throughout this project):
    Sample (root)
      -> Experiment (child)   metadata = {"instrument": "SE" | "XRR" | "QCM" | "SPR" | "NR"}
           -> Data file(s) (child of experiment)

Adapted from fitter_debug.py / pull_data.py.
"""

import json
import re
from pathlib import Path

try:
    from datafed.CommandLib import API as _DF_API
    _HAS_DATAFED = True
except ImportError:
    _HAS_DATAFED = False

ALL_TECHNIQUES = {"SE", "XRR", "QCM", "SPR", "NR"}


class DataFedError(RuntimeError):
    pass


def is_available():
    """True only if the datafed package is installed AND a local client
    configuration (keys/credentials) is present, so the UI can show an
    accurate status before the user attempts a scan."""
    if not _HAS_DATAFED:
        return False
    try:
        _DF_API()
        return True
    except Exception:
        return False


def _safe_meta(record) -> dict:
    raw = getattr(record, "metadata", "") or ""
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def _get_api():
    if not _HAS_DATAFED:
        raise DataFedError(
            "The 'datafed' package is not installed on the server. "
            "Install with: pip install datafed")
    try:
        return _DF_API()
    except Exception as exc:
        raise DataFedError(
            "Could not connect to DataFed. The server's DataFed client is not "
            f"configured (run 'datafed setup' to authenticate). Details: {exc}"
        ) from exc


def scan_sample(sample_id: str) -> dict:
    """
    Scan a DataFed sample ID and return a JSON-serialisable tree:
    {
      "sample_id": ..., "sample_name": ...,
      "experiments": [
        {"id": ..., "name": ..., "technique": "SE", "n_files": 3,
         "files": [{"id":..., "name":...}, ...]},
        ...
      ]
    }
    Does not download any data -- this is purely a tree scan so the UI can
    show what's available before the user chooses what to pull.
    """
    api = _get_api()
    try:
        resp, _ = api.dataView(sample_id)
    except Exception as exc:
        raise DataFedError(f"Could not view sample '{sample_id}': {exc}") from exc
    if not resp.data:
        raise DataFedError(f"Sample '{sample_id}' not found or not accessible.")
    sample_rec = resp.data[0]
    sample_name = getattr(sample_rec, "title", sample_id)

    experiments = []
    for exp_dep in getattr(sample_rec, "deps", []):
        try:
            exp_resp, _ = api.dataView(exp_dep.id)
            exp_rec = exp_resp.data[0]
        except Exception as exc:
            experiments.append({
                "id": exp_dep.id, "name": exp_dep.id, "technique": None,
                "error": str(exc), "files": [],
            })
            continue
        exp_meta = _safe_meta(exp_rec)
        technique = (exp_meta.get("instrument") or "").upper().strip()
        files = []
        for data_dep in getattr(exp_rec, "deps", []):
            if getattr(data_dep, "dir", 0) == 1:
                continue
            files.append({
                "id": data_dep.id,
                "name": getattr(data_dep, "alias", data_dep.id) or data_dep.id,
            })
        experiments.append({
            "id": exp_dep.id,
            "name": getattr(exp_rec, "title", exp_dep.id),
            "technique": technique if technique in ALL_TECHNIQUES else (technique or None),
            "n_files": len(files),
            "files": files,
        })

    return {
        "sample_id": sample_id,
        "sample_name": sample_name,
        "experiments": experiments,
    }


def find_model_json(sample_id: str) -> dict | None:
    """
    Scan the direct children of the sample root node for files whose name
    ends in '.json'. Returns the metadata dict of the most recently modified
    one (highest ct or ut timestamp), or None if none exist.

    Returns a dict with keys: id, name, ct, ut
    """
    api = _get_api()
    try:
        resp, _ = api.dataView(sample_id)
    except Exception as exc:
        raise DataFedError(f"Could not view sample '{sample_id}': {exc}") from exc
    if not resp.data:
        raise DataFedError(f"Sample '{sample_id}' not found.")
    sample_rec = resp.data[0]

    best = None
    best_ts = ""
    for dep in getattr(sample_rec, "deps", []):
        # Only direct data records (dir==0 or no dir attr) -- skip collections
        if getattr(dep, "dir", 0) == 1:
            continue
        alias = getattr(dep, "alias", "") or ""
        title = getattr(dep, "title", "") or ""
        name = alias or title or dep.id
        if not name.endswith(".json"):
            continue
        # Get timestamps from the full record
        try:
            dr, _ = api.dataView(dep.id)
            rec = dr.data[0]
            ct = getattr(rec, "ct", "") or ""
            ut = getattr(rec, "ut", "") or ""
            ts = ut if ut else ct   # prefer updated-time over created-time
        except Exception:
            ct, ut, ts = "", "", ""
        if best is None or ts > best_ts:
            best = {"id": dep.id, "name": name, "ct": ct, "ut": ut}
            best_ts = ts

    return best


def pull_model_json(record_id: str, out_dir: Path) -> Path:
    """
    Download the model JSON record identified by record_id into out_dir.
    Returns the local path to the downloaded file.
    """
    api = _get_api()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.dataGet(record_id, str(out_dir), orig_fname=True, wait=True)
    except Exception as exc:
        raise DataFedError(f"Could not download model JSON ({record_id}): {exc}") from exc
    # Find the newest file that appeared in out_dir
    candidates = sorted(out_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise DataFedError("dataGet succeeded but no .json file appeared in the output directory.")
    return candidates[0]


def push_model_json(sample_id: str, json_path: Path,
                    progress_cb=None) -> str:
    """
    Push a model JSON file to DataFed as a new child of the sample root node.
    Always creates a new record (never overwrites) with the filename
    datetime-stamped so all versions are preserved.

    Returns the new DataFed record ID.
    """
    import datetime as _dt

    api = _get_api()
    json_path = Path(json_path)

    # datetime-stamp the title so every push is uniquely identifiable
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = json_path.stem.replace("_fitted", "").replace("_model", "") or "model"
    title = f"{stem}_model_{ts}.json"

    if progress_cb:
        progress_cb(f"Creating DataFed record '{title}' under {sample_id}…")

    try:
        dc_resp, _ = api.dataCreate(
            title,
            parent_id=sample_id,
        )
        new_id = dc_resp.data[0].id
    except Exception as exc:
        raise DataFedError(f"dataCreate failed: {exc}") from exc

    if progress_cb:
        progress_cb(f"Uploading {json_path.name} → {new_id}…")

    try:
        api.dataPut(new_id, str(json_path), wait=True)
    except Exception as exc:
        raise DataFedError(f"dataPut failed for {new_id}: {exc}") from exc

    if progress_cb:
        progress_cb(f"Pushed model JSON as {title} ({new_id})")

    return new_id
    PRINTABLE = set(range(0x09, 0x0e)) | set(range(0x20, 0x7f))
    i, n = start, len(data)
    best_start, best_len = -1, 0
    while i < n:
        while i < n and data[i] not in PRINTABLE:
            i += 1
        s = i
        while i < n and data[i] in PRINTABLE:
            i += 1
        if i - s > best_len:
            best_len, best_start = i - s, s
    return data[best_start: best_start + best_len] if best_len >= min_size else None


def extract_raw_from_nxs(nxs_path: Path, dest_dir: Path):
    """Extract the original instrument data file embedded in a DataFed NXS/HDF5 container."""
    try:
        import h5py as _h5
        with _h5.File(nxs_path, "r") as fh:
            fname_hint = None
            if "source_file" in fh:
                raw = fh["source_file"][()]
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                elif hasattr(raw, "item"):
                    item = raw.item()
                    raw = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
                fname_hint = Path(str(raw).strip()).name
            if not fname_hint and "source_ext" in fh:
                ext = fh["source_ext"][()]
                if isinstance(ext, bytes):
                    ext = ext.decode("utf-8", errors="replace")
                fname_hint = nxs_path.stem + str(ext).strip()
            if "raw_bytes" not in fh:
                return None
            blob = fh["raw_bytes"][()]
            content = blob if isinstance(blob, bytes) else bytes(
                blob.tobytes() if hasattr(blob, "tobytes") else blob)
            out_path = dest_dir / (fname_hint or nxs_path.stem + "_raw")
            out_path.write_bytes(content)
            return out_path
    except ImportError:
        pass
    except Exception:
        pass
    try:
        with open(nxs_path, "rb") as f:
            data = f.read()
        fname_hint = None
        m = re.search(rb'([\w\-\.]+\.(dat|ras|csv|DAT|RAS|CSV))', data)
        if m:
            fname_hint = m.group(1).decode("ascii", errors="replace")
        ext_m = re.search(rb'\.(dat|ras|csv)', data, re.IGNORECASE)
        ext_hint = ext_m.group(0).decode("ascii") if ext_m else None
        idx = data.find(b'raw_bytes')
        if idx == -1:
            return None
        blob = _find_printable_block(data, idx + len(b'raw_bytes'))
        if blob is None:
            return None
        out_name = fname_hint or (nxs_path.stem + (ext_hint or "_raw"))
        out_path = dest_dir / out_name
        out_path.write_bytes(blob)
        return out_path
    except Exception:
        return None


def pull_sample(sample_id: str, out_dir: Path, technique_filter=None,
                 progress_cb=None) -> dict:
    """
    Pull all (or a filtered subset of) experiment data for sample_id from
    DataFed into out_dir/<TECHNIQUE>/. Returns {technique: [file paths]}.

    technique_filter: optional iterable of technique strings to restrict
    the pull to (e.g. {"SE", "QCM"}). None = pull all known techniques.
    """
    api = _get_api()
    wanted = set(technique_filter) if technique_filter else set(ALL_TECHNIQUES)
    result = {t: [] for t in wanted}

    resp, _ = api.dataView(sample_id)
    if not resp.data:
        raise DataFedError(f"Sample '{sample_id}' not found or not accessible.")
    sample_rec = resp.data[0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for exp_dep in getattr(sample_rec, "deps", []):
        try:
            exp_resp, _ = api.dataView(exp_dep.id)
            exp_rec = exp_resp.data[0]
            exp_meta = _safe_meta(exp_rec)
            technique = (exp_meta.get("instrument") or "").upper().strip()
            if technique not in wanted:
                continue
            if progress_cb:
                progress_cb(f"Found {technique} experiment: {exp_dep.id}")
            tech_dir = out_dir / technique
            tech_dir.mkdir(parents=True, exist_ok=True)

            for data_dep in getattr(exp_rec, "deps", []):
                if getattr(data_dep, "dir", 0) == 1:
                    continue
                try:
                    api.dataGet(data_dep.id, str(tech_dir), orig_fname=True, wait=True)
                    files = sorted(tech_dir.iterdir(),
                                   key=lambda p: p.stat().st_mtime, reverse=True)
                    if not files:
                        continue
                    newest = files[0]
                    if newest.suffix.lower() in (".nxs", ".h5", ".hdf5", ".hdf"):
                        extracted = extract_raw_from_nxs(newest, tech_dir)
                        newest.unlink()
                        if extracted:
                            result[technique].append(extracted)
                            if progress_cb:
                                progress_cb(f"  pulled {technique}: {extracted.name}")
                    else:
                        result[technique].append(newest)
                        if progress_cb:
                            progress_cb(f"  pulled {technique}: {newest.name}")
                except Exception as exc:
                    if progress_cb:
                        progress_cb(f"  [ERROR] {data_dep.id}: {exc}")
        except Exception as exc:
            if progress_cb:
                progress_cb(f"  [WARN] {exp_dep.id}: {exc}")
    return result