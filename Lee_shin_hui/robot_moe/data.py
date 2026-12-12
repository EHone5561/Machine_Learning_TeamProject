
"""CSV, directory and ZIP inputs with episode-level labels and identifiers."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pandas as pd

from .features import episode_features, feature_matrices

LABELS = {"fail": 0, "success": 1, "0": 0, "1": 1, "실패": 0, "성공": 1}
TRAIN_LABELS = {"fail": 0, "success": 1}
DOMAIN_FOLDERS = {
    "real": ("26_2_machinelearning_1st_data", ""),
    "sim": ("26_2_machinelearning_2nd_data", "data"),
}


@dataclass(frozen=True)
class CsvSource:
    key: str
    path: Path
    member: str | None = None

    @contextmanager
    def open(self):
        if self.member is None:
            with self.path.open("rb") as stream:
                yield stream
        else:
            with ZipFile(self.path) as archive, archive.open(self.member) as stream:
                yield stream


def normalize_key(value):
    return PurePosixPath(str(value).strip().replace("\\", "/")).as_posix()


def csv_sources(source):
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        files = [CsvSource(p.relative_to(source).as_posix(), p)
                 for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"]
    elif source.is_file() and source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            files = [CsvSource(normalize_key(info.filename), source, info.filename)
                     for info in archive.infolist()
                     if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() == ".csv"]
    elif source.is_file() and source.suffix.lower() == ".csv":
        files = [CsvSource(source.name, source)]
    else:
        raise FileNotFoundError(f"CSV, 폴더 또는 ZIP 경로를 확인해 주세요. {source}")
    files = sorted((file for file in files
                    if not any(part.startswith(".") or part == "__MACOSX"
                               for part in PurePosixPath(file.key).parts)),
                   key=lambda file: (file.key.casefold(), file.key))
    if len({file.key for file in files}) != len(files):
        raise ValueError("입력 안에 같은 경로의 CSV가 여러 개 있습니다.")
    if not files:
        raise FileNotFoundError(f"CSV가 없습니다. {source}")
    return files


def path_label(key, extra_parent=""):
    parents = (extra_parent, *PurePosixPath(key).parts[:-1])
    return next((TRAIN_LABELS[name.lower()] for name in reversed(parents)
                 if name.lower() in TRAIN_LABELS), None)


def read_label_table(source):
    labels = pd.read_csv(source, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not {"file", "label"}.issubset(labels):
        raise ValueError("정답 CSV에 file, label 열이 필요합니다.")
    keys = labels["file"].map(normalize_key)
    values = labels["label"].str.strip().str.lower().map(LABELS)
    if keys.eq(".").any() or keys.duplicated().any() or values.isna().any():
        raise ValueError("정답 CSV에 빈 파일명, 중복 경로 또는 잘못된 라벨이 있습니다.")
    return dict(zip(keys, values.astype(int)))


def test_inputs(source, labels=None):
    source = Path(source).expanduser().resolve()
    files = csv_sources(source)
    manifest_path = Path(labels).expanduser().resolve(strict=True) if labels is not None else None
    default_manifest = next((entry for entry in files if entry.key.casefold() == "labels.csv"), None)
    if manifest_path is not None:
        mapping = read_label_table(manifest_path)
    elif default_manifest is not None:
        with default_manifest.open() as handle:
            mapping = read_label_table(handle)
    elif source.is_file() and source.suffix.lower() == ".csv" and (source.parent / "labels.csv").is_file():
        mapping = read_label_table(source.parent / "labels.csv")
    else:
        parent = source.name if source.is_dir() else source.parent.name if source.suffix.lower() == ".csv" else ""
        mapping = {entry.key: path_label(entry.key, parent) for entry in files}
    test_files = [entry for entry in files
                  if entry != default_manifest and (entry.member is not None or entry.path != manifest_path)]
    if not test_files:
        raise FileNotFoundError("테스트할 관절 로그 CSV가 없습니다.")
    return test_files, mapping


def reference_data(data_root):
    data_root = Path(data_root).expanduser().resolve()
    records, audit = [], []
    for domain, (name, subdir) in DOMAIN_FOLDERS.items():
        source = data_root / name / subdir
        if not source.is_dir():
            source = data_root / (name + ".zip")
        entries = csv_sources(source)
        for outcome, y in TRAIN_LABELS.items():
            files = sorted((entry for entry in entries if path_label(entry.key) == y),
                           key=lambda entry: PurePosixPath(entry.key).name)
            if not files:
                raise FileNotFoundError(f"{domain} 학습용 {outcome} CSV가 없습니다. {source}")
            for entry in files:
                try:
                    with entry.open() as handle:
                        feature = episode_features(handle)
                except (ValueError, OSError) as error:
                    raise ValueError(f"{entry.key}: {error}") from error
                key = f"{domain}/{PurePosixPath(entry.key).name}"
                records.append(feature)
                audit.append({"file": key, "domain": domain, "y": y, **feature["meta"]})
    frame = pd.DataFrame(audit)
    if frame["file"].duplicated().any():
        raise ValueError("한 환경 안에서 같은 에피소드 파일명이 발견되었습니다.")
    return feature_matrices(records), frame, records