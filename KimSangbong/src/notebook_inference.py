"""Discover and validate trajectories and call the shared frozen engine."""

from collections import Counter
from csv import reader
from dataclasses import dataclass, field
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile, ZipFile, ZipInfo

from frozen_launch import MODEL_DIR, MODEL_VERSION, load_models, score_paths
from mixed_demo.telemetry import read_csv
import pandas as pd
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Episode:
    episode_id: str
    source: Path | ZipInfo
    schema: str


@dataclass
class InputScan:
    path: Path
    format: str
    discovered_csvs: int = 0
    episodes: list[Episode] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    input_files: set[Path] = field(default_factory=set, repr=False)

    def skip(self, filename, reason):
        self.skipped.append({"file": filename, "reason": reason})

    def metadata(self):
        return {
            "input_path": self.path.as_posix(), "input_format": self.format,
            "discovered_csvs": self.discovered_csvs, "valid_episodes": len(self.episodes),
            "schemas": dict(Counter(episode.schema for episode in self.episodes)),
            "skipped_files": len(self.skipped),
        }


OUTPUT_FIELDS = [
    "episode_id", "domain", "predicted_outcome", "p_success", "decision_score",
    "cluster_id", "cluster_label", "cluster_distance", "cluster_distance_margin",
    "quality_score", "quality_score_definition", "cluster_status", "quality_status",
    "input_csv", "prediction", "p_sim", "domain_route", "p_success_real_expert",
    "p_success_sim_expert", "original_components", "legacy_arm_recovered",
    "method", "sim_probability_source_prior",
]
SKIP_ERRORS = (OSError, ValueError, TypeError, KeyError, OverflowError,
               FloatingPointError, RuntimeError, BadZipFile)


def _is_metadata(path):
    return (any(part.casefold() == "__macosx" or part.startswith("._") for part in path.parts)
            or path.name.casefold() in {".ds_store", "thumbs.db", "desktop.ini"})


def _check(scan, episode_id, source, archive=None, blocked=None):
    name = PurePosixPath(episode_id)
    is_csv = name.suffix.lower() == ".csv"
    scan.discovered_csvs += int(is_csv)
    if blocked or _is_metadata(name) or not is_csv:
        scan.skip(episode_id, blocked or ("OS metadata" if _is_metadata(name) else "Non-CSV file"))
        return
    try:
        stream = archive.open(source) if archive is not None else source.open("rb")
        with stream:
            buffer = BytesIO(stream.read()) if archive is not None else stream
            header_stream = TextIOWrapper(buffer, encoding="utf-8-sig", newline="")
            try:
                header = next(reader(header_stream), [])
                if len(header) != len(set(header)):
                    raise ValueError("Duplicate CSV column names")
            finally:
                header_stream.detach()
            buffer.seek(0)
            read_csv(buffer)
        has_native = any(column.startswith("state.") for column in header)
        has_second = any(column.startswith("observation.state.") for column in header)
        schema = "mixed aliases" if has_native and has_second else (
            "second (observation.state)" if has_second else "native (state)")
        scan.episodes.append(Episode(episode_id, source, schema))
    except SKIP_ERRORS as error:
        # The frozen parser embeds its input handle in some errors.
        message = str(error).splitlines()[0] if str(error) else type(error).__name__
        scan.skip(episode_id, message.rsplit(">: ", 1)[-1])


def discover_inputs(input_path, recursive=True):
    path = Path(input_path)
    if path.is_dir():
        scan = InputScan(path, "directory")
        for source in sorted(path.rglob("*") if recursive else path.iterdir()):
            if source.is_file():
                scan.input_files.add(source.resolve())
                _check(scan, source.relative_to(path).as_posix(), source)
        return scan

    if path.is_file() and path.suffix.lower() == ".csv":
        scan = InputScan(path, "CSV", input_files={path.resolve()})
        _check(scan, path.name, path)
        return scan

    if path.is_file() and path.suffix.lower() == ".zip":
        scan = InputScan(path, "ZIP", input_files={path.resolve()})
        try:
            with ZipFile(path) as archive:
                members = [item for item in archive.infolist() if not item.is_dir()]
                counts = Counter(item.filename for item in members)
                for item in sorted(members, key=lambda member: member.filename):
                    name = item.filename
                    parts = name.split("/")
                    unsafe = ("\\" in name or ":" in name or any(part in {"", ".", ".."} for part in parts)
                              or S_ISLNK(item.external_attr >> 16))
                    if unsafe:
                        blocked = "Unsafe ZIP member name or symbolic link"
                    elif counts[name] > 1:
                        blocked = "Duplicate ZIP member path"
                    elif not recursive and len(parts) > 1:
                        blocked = "Nested ZIP member excluded by RECURSIVE=False"
                    else:
                        blocked = None
                    _check(scan, name, item, archive, blocked)
        except SKIP_ERRORS as error:
            scan.skip(path.name, f"Cannot open ZIP: {error}")
        return scan

    scan = InputScan(path, "unsupported" if path.exists() else "missing")
    scan.skip(path.name, "Provide an existing CSV, directory, or ZIP archive")
    return scan


def _score(episodes, models, archive=None, stage=None):
    rows, skipped = [], []
    for episode in episodes:
        try:
            source = episode.source
            if archive is not None:
                source = stage / "episode.csv"
                source.write_bytes(archive.read(episode.source))
            # A fixed one-episode batch avoids batch-dependent floating-point reductions.
            result = score_paths([source], models)
            result["input_csv"] = episode.episode_id
            rows.append(result.assign(episode_id=episode.episode_id, domain=result.domain_route,
                                      predicted_outcome=result.prediction))
        except SKIP_ERRORS as error:
            message = str(error).replace(str(source), episode.episode_id)
            skipped.append({"file": episode.episode_id, "reason": f"Inference failed: {message}"})
    return rows, skipped


def run_inference(scan):
    started = perf_counter()
    if not scan.episodes:
        return pd.DataFrame(columns=OUTPUT_FIELDS), [], perf_counter() - started
    models = load_models()
    with threadpool_limits(limits=1):
        if scan.format == "ZIP":
            with ZipFile(scan.path) as archive, TemporaryDirectory(prefix="alice-m1-") as directory:
                rows, skipped = _score(scan.episodes, models, archive, Path(directory))
        else:
            rows, skipped = _score(scan.episodes, models)
    results = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=OUTPUT_FIELDS)
    for column in ("quality_score", "cluster_distance", "cluster_distance_margin"):
        results[column] = pd.to_numeric(results[column])
    return results[OUTPUT_FIELDS], skipped, perf_counter() - started


def summarize(scan, results, failures, elapsed, discovery_seconds=0):
    return {
        **scan.metadata(),
        "model_version": MODEL_VERSION,
        "processing_status": ("no_episodes" if results.empty else
                              "completed_with_skips" if scan.skipped or failures else "completed"),
        "processed_episodes": len(results),
        "inference_seconds": round(elapsed, 3),
        "discovery_seconds": round(discovery_seconds, 3),
        "processing_seconds": round(elapsed + discovery_seconds, 3),
        "domains": results["domain"].value_counts().to_dict(),
        "predictions": results["prediction"].value_counts().to_dict(),
        "skipped": [*scan.skipped, *failures],
    }


def quality_summary(results):
    return results.groupby("domain").quality_score.agg(["count", "median", "mean", "min", "max"])


def _write_atomic(target, write):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                            delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def export_results(results, scan, output_path, summary=None):
    if results.empty:
        return []
    output = Path(output_path)
    if output.suffix.lower() != ".csv":
        raise ValueError("OUTPUT_PATH must end in .csv")
    targets = [output] + ([output.with_suffix(".json")] if summary is not None else [])
    for target in targets:
        resolved = target.resolve()
        if (resolved in scan.input_files or resolved == scan.path.resolve()
                or resolved.is_relative_to(MODEL_DIR) or resolved.is_relative_to(MODEL_DIR.parent / "dist")):
            raise ValueError(f"Output would overwrite an input or a frozen artifact: {target}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(output, lambda handle: results.to_csv(handle, index=False, lineterminator="\n"))
    if summary is not None:
        _write_atomic(targets[1], lambda handle: json.dump(summary, handle, ensure_ascii=False, indent=2))
    return targets
