#!/usr/bin/env python3
"""Install or verify pinned HemoPI2 and ToxinPred3 assets.

The installer never replaces a non-empty destination.  If an existing install
fails checksum verification, it stops and reports the exact mismatch so the
user can inspect or remove that explicit directory manually.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


HEMOPI2 = {
    "name": "HemoPI2",
    "directory": "hemopi2",
    "repository": "https://github.com/raghavagps/HemoPI2",
    "commit": "2b67a5c85422b25ae847100ebaa81ad586950928",
    "source_url": "https://github.com/raghavagps/HemoPI2/archive/2b67a5c85422b25ae847100ebaa81ad586950928.tar.gz",
    "source_sha256": "912bf4537528fcff61a2f8468e567ce6327f571f2249cda6b2a5581ccb7806a3",
    "model_url": "https://webs.iiitd.edu.in/raghava/hemopi2/download/Model.zip",
    "model_sha256": "743e1967b2b646075cef17bbf2dbfba3e3ee9ad8ad30464f4369de2c946f483a",
    "files": {
        "LICENSE.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
        "hemopi2_regression.py": "2981119c98398051a8a8e730c07c4b76c020a0db8f476742c9caab31fb5ec623",
        "Model/HemoPI2_reg.sav": "72b8afc63ed7803955aae970ab93627bb710fab17db027bf6110a0237abb6955",
        "Model/composition_calculate_hemopi2_2.py": "8f031f0697f3699a0ae2386163d7abcd36d2e133b0e6e160fe8d512e03ec8be3",
        "Model/Data/PhysicoChemical.csv": "f8e94cf9464539ddd0e9e97a20da2fe0ffbdcb8a48c1a632d7117153bea11c04",
        "Model/Data/atom.csv": "16de8b333ff6dbc7539ea9d1d77a114ff6db09a6c53ddfb9ce7153aa08abaaa5",
        "Model/Data/bonds.csv": "9ded52e577d0f44d2a1d9cc5d932c89d312a973cf47aa538743b3b44c770f915",
        "Model/Data/data": "ee61f3c40c87ccacd1b2070faad781ad0ce2e923a52b74d2a9836e2a5884061d",
        "Model/Data/Schneider-Wrede.csv": "5ae5c4e83e41490464ac0fc120e209de2e87a2b37b8ed3350b028b7760b89a56",
        "Model/Data/Grantham.csv": "87baa46a74c6510d466011358973d340d943844aeb8ce5fb46541db97aaa883c",
        "Model/Data/aa_attr_group.csv": "8cfa34e00a569810ab9af6c2562e27bb3dc2064eac0f24ca2920faa7ea90b4d9",
    },
}

TOXINPRED3 = {
    "name": "ToxinPred3",
    "directory": "toxinpred3",
    "repository": "https://github.com/raghavagps/toxinpred3",
    "tag": "v1.0",
    "commit": "c1fff5c551f8ffa86a649a2424ad2170f1eb238d",
    "source_url": "https://github.com/raghavagps/toxinpred3/archive/c1fff5c551f8ffa86a649a2424ad2170f1eb238d.tar.gz",
    "source_sha256": "0c7409295b87c6508e4ff09359eb4d6f94f618a43614031bc77060feadc05bce",
    "files": {
        "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
        "toxinpred3.py": "9f263238056ada8105c508171210a85a2fa587db46642973bf8aa643e8e41946",
        "model/toxinpred3.0_model.pkl.zip": "8358c20393adbb7c7ac4915628b6ba13a83e6be0b6cb704071700d6b4dbe6ce6",
        "model/toxinpred3.0_model.pkl": "bacaef2ff40136babe98edcde861ea79d62ea3420a6b1b5d36019fa0ddc2db3b",
    },
}

SOLRNN = {
    "name": "MahLooL/Sol-RNN",
    "directory": "peptide_dashboard/sol-rnn",
    "repository": "https://github.com/ur-whitelab/peptide-dashboard",
    "commit": "b02d011a1ee64887e663730b66fdc2c1e92a0c43",
    "files": {
        "model.json": "26f25e96466f7ac043de48b6a214d8c661934692fc3e96da1393d7cfe0da16b9",
        "model_weights.h5": "57dc53b72569379ace5d691b79aa9a0becc4ce2e826de2faf3a369d6a5ce4814",
        "card.json": "6a7b42f5fe60ff64809dfec2d2ab3e306bac30ed19d0250ae0584f31ef4178aa",
        "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    },
    "upstream_paths": {
        "model.json": "models/sol-rnn/keras_model/model.json",
        "model_weights.h5": "models/sol-rnn/keras_model/model_weights.h5",
        "card.json": "models/sol-rnn/card.json",
        "LICENSE": "LICENSE",
    },
}

DEFAULT_EXTERNAL_DIR = Path(__file__).resolve().parent
DEFAULT_VENV_ROOT = Path("/data/zzt/app/venvs")
DEFAULT_HEMOPI2_BASE_PYTHON = Path("/data/zzt/app/miniconda3/envs/iter/bin/python")
DEFAULT_TOXINPRED3_BASE_PYTHON = Path("/data/zzt/app/miniconda3/envs/amp/bin/python")

HEMOPI2_REQUIREMENTS = (
    "numpy==1.26.4",
    "pandas==2.1.4",
    "scikit-learn==1.3.1",
    "tqdm==4.67.1",
)
TOXINPRED3_REQUIREMENTS = (
    "numpy==1.23.5",
    "pandas==1.5.3",
    "scipy==1.10.1",
    "scikit-learn==1.0.2",
    "joblib==1.2.0",
)


class SetupError(RuntimeError):
    """Raised for download, extraction, or checksum failures."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    if not path.is_file():
        raise SetupError(f"Required file is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise SetupError(
            f"SHA-256 mismatch for {path}: expected {expected}, received {actual}"
        )


def download(url: str, destination: Path, expected_sha256: str) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "amp-iterative-gen/1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with destination.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
    except Exception as exc:
        raise SetupError(f"Unable to download {url}: {exc}") from exc
    verify_sha256(destination, expected_sha256)


def _safe_relative(parts: tuple[str, ...]) -> Path | None:
    if not parts:
        return None
    pure = PurePosixPath(*parts)
    if pure.is_absolute() or ".." in pure.parts:
        raise SetupError(f"Unsafe archive path: {pure}")
    return Path(*pure.parts)


def extract_source_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            parts = PurePosixPath(member.name).parts
            relative = _safe_relative(parts[1:])
            if relative is None:
                continue
            output = destination / relative
            if member.isdir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise SetupError(f"Unsupported non-regular file in source archive: {member.name}")
            output.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise SetupError(f"Unable to read archive member: {member.name}")
            with source, output.open("wb") as handle:
                shutil.copyfileobj(source, handle)


def extract_zip_prefix(
    archive: Path,
    destination: Path,
    prefix: str,
    *,
    excluded_members: frozenset[str] = frozenset(),
) -> None:
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            parts = PurePosixPath(info.filename).parts
            if (
                not parts
                or parts[0] != prefix
                or "__MACOSX" in parts
                or info.filename in excluded_members
            ):
                continue
            relative = _safe_relative(parts)
            if relative is None:
                continue
            output = destination / relative
            if info.is_dir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, output.open("wb") as handle:
                shutil.copyfileobj(source, handle)


def extract_named_zip_member(archive: Path, member_name: str, destination: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        try:
            info = bundle.getinfo(member_name)
        except KeyError as exc:
            raise SetupError(f"Archive {archive} does not contain {member_name}") from exc
        destination.parent.mkdir(parents=True, exist_ok=True)
        with bundle.open(info) as source, destination.open("wb") as handle:
            shutil.copyfileobj(source, handle)


def write_source_info(target: Path, package: dict[str, object]) -> None:
    record = {
        "name": package["name"],
        "upstream_repository": package["repository"],
        "commit": package["commit"],
        "source_archive": package["source_url"],
        "source_archive_sha256": package["source_sha256"],
        "license": "GPL-3.0",
        "retrieved": "2026-07-15",
    }
    if "tag" in package:
        record["tag"] = package["tag"]
    if "model_url" in package:
        record["model_archive"] = package["model_url"]
        record["model_archive_sha256"] = package["model_sha256"]
    with (target / "SOURCE_INFO.json").open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")


def verify_install(target: Path, package: dict[str, object]) -> None:
    files = package["files"]
    assert isinstance(files, dict)
    for relative, digest in files.items():
        verify_sha256(target / str(relative), str(digest))


def install_hemopi2(external_dir: Path, download_dir: Path) -> None:
    target = external_dir / str(HEMOPI2["directory"])
    if target.exists():
        verify_install(target, HEMOPI2)
        print(f"Verified existing HemoPI2 assets at {target}")
        return

    source_archive = download_dir / "hemopi2-source.tar.gz"
    model_archive = download_dir / "hemopi2-model.zip"
    download(str(HEMOPI2["source_url"]), source_archive, str(HEMOPI2["source_sha256"]))
    download(str(HEMOPI2["model_url"]), model_archive, str(HEMOPI2["model_sha256"]))
    staged = download_dir / "staged-hemopi2"
    extract_source_tar(source_archive, staged)
    # The upstream model bundle also contains classification weights and a
    # duplicate 98 MB regression pickle under Model/Data.  They are not used
    # by the requested HC50 regression CLI, so retain only one regression
    # model plus its feature tables and script.
    extract_zip_prefix(
        model_archive,
        staged,
        "Model",
        excluded_members=frozenset(
            {
                "Model/Data/HemoPI2_reg.sav",
                "Model/hemopi2_ml_clf.sav",
                "Model/pytorch_model.bin",
            }
        ),
    )
    write_source_info(staged, HEMOPI2)
    verify_install(staged, HEMOPI2)
    shutil.copytree(staged, target)
    print(f"Installed HemoPI2 at {target}")


def install_toxinpred3(external_dir: Path, download_dir: Path) -> None:
    target = external_dir / str(TOXINPRED3["directory"])
    if target.exists():
        verify_install(target, TOXINPRED3)
        print(f"Verified existing ToxinPred3 assets at {target}")
        return

    source_archive = download_dir / "toxinpred3-source.tar.gz"
    download(
        str(TOXINPRED3["source_url"]),
        source_archive,
        str(TOXINPRED3["source_sha256"]),
    )
    staged = download_dir / "staged-toxinpred3"
    extract_source_tar(source_archive, staged)
    model_zip = staged / "model" / "toxinpred3.0_model.pkl.zip"
    extract_named_zip_member(
        model_zip,
        "toxinpred3.0_model.pkl",
        staged / "model" / "toxinpred3.0_model.pkl",
    )
    write_source_info(staged, TOXINPRED3)
    verify_install(staged, TOXINPRED3)
    shutil.copytree(staged, target)
    print(f"Installed ToxinPred3 at {target}")


def install_solrnn(external_dir: Path, download_dir: Path) -> None:
    target = external_dir / str(SOLRNN["directory"])
    if target.exists():
        verify_install(target, SOLRNN)
        print(f"Verified existing MahLooL/Sol-RNN assets at {target}")
        return

    staged = download_dir / "staged-sol-rnn"
    staged.mkdir(parents=True, exist_ok=False)
    commit = str(SOLRNN["commit"])
    files = SOLRNN["files"]
    upstream_paths = SOLRNN["upstream_paths"]
    assert isinstance(files, dict) and isinstance(upstream_paths, dict)
    for filename, expected in files.items():
        source_path = str(upstream_paths[filename])
        url = (
            "https://raw.githubusercontent.com/ur-whitelab/peptide-dashboard/"
            f"{commit}/{source_path}"
        )
        download(url, staged / filename, str(expected))
    source_record = {
        "project": "Peptide Dashboard",
        "model": "MahLooL / Sol-RNN",
        "repository": SOLRNN["repository"],
        "commit": commit,
        "license": "GPL-3.0",
        "files": {
            filename: {
                "source": upstream_paths[filename],
                "sha256": digest,
            }
            for filename, digest in files.items()
        },
        "notes": (
            "The original Keras 2.8 graph is rebuilt explicitly for Keras 3 "
            "compatibility; official weights are unchanged."
        ),
    }
    with (staged / "SOURCE.json").open("w", encoding="utf-8") as handle:
        json.dump(source_record, handle, indent=2)
        handle.write("\n")
    verify_install(staged, SOLRNN)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staged, target)
    print(f"Installed MahLooL/Sol-RNN at {target}")


def probe_sklearn(python_executable: Path, expected_version: str) -> None:
    if not python_executable.is_file():
        raise SetupError(f"Python executable is missing: {python_executable}")
    completed = subprocess.run(
        [
            str(python_executable),
            "-c",
            "import sklearn; print(sklearn.__version__)",
        ],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    actual = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""
    if completed.returncode != 0 or actual != expected_version:
        raise SetupError(
            f"{python_executable} must provide scikit-learn {expected_version}; "
            f"received {actual!r}. stderr: {(completed.stderr or '').strip()}"
        )


def create_or_verify_venv(
    *,
    destination: Path,
    base_python: Path,
    requirements: tuple[str, ...],
    expected_sklearn: str,
) -> None:
    environment_python = destination / "bin" / "python"
    if destination.exists():
        probe_sklearn(environment_python, expected_sklearn)
        print(f"Verified predictor environment at {environment_python}")
        return
    if not base_python.is_file():
        raise SetupError(f"Base Python is missing: {base_python}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = subprocess.run(
        [str(base_python), "-m", "venv", str(destination)],
        text=True,
        capture_output=True,
        check=False,
    )
    if created.returncode != 0:
        raise SetupError(
            f"Unable to create {destination}: {(created.stderr or created.stdout).strip()}"
        )
    installed = subprocess.run(
        [
            str(environment_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            *requirements,
        ],
        text=True,
        check=False,
    )
    if installed.returncode != 0:
        raise SetupError(
            f"Dependency installation failed for {destination} with code "
            f"{installed.returncode}"
        )
    probe_sklearn(environment_python, expected_sklearn)
    print(f"Created predictor environment at {environment_python}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install or verify pinned HemoPI2, ToxinPred3, and Sol-RNN assets."
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=DEFAULT_EXTERNAL_DIR,
        help="Destination containing all three external predictor bundles.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "hemopi2", "toxinpred3", "solrnn"),
        default="all",
        help="Install or verify only one predictor.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing assets without downloading anything.",
    )
    parser.add_argument(
        "--create-venvs",
        action="store_true",
        help="Create or verify isolated, version-pinned predictor environments.",
    )
    parser.add_argument(
        "--venv-root",
        type=Path,
        default=DEFAULT_VENV_ROOT,
        help="Parent directory for amp_hemopi2 and amp_toxinpred3 venvs.",
    )
    parser.add_argument(
        "--hemopi2-base-python",
        type=Path,
        default=DEFAULT_HEMOPI2_BASE_PYTHON,
        help="Python used to create the HemoPI2 venv.",
    )
    parser.add_argument(
        "--toxinpred3-base-python",
        type=Path,
        default=DEFAULT_TOXINPRED3_BASE_PYTHON,
        help="Python used to create the ToxinPred3 venv.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    external_dir = args.external_dir.expanduser().resolve()
    selected = (
        ("hemopi2", HEMOPI2, external_dir / "hemopi2"),
        ("toxinpred3", TOXINPRED3, external_dir / "toxinpred3"),
        ("solrnn", SOLRNN, external_dir / "peptide_dashboard" / "sol-rnn"),
    )
    if args.only != "all":
        selected = tuple(item for item in selected if item[0] == args.only)

    try:
        if args.verify_only:
            for _, package, target in selected:
                verify_install(target, package)
                print(f"Verified {package['name']} assets at {target}")
            return 0

        external_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="amp_predictor_setup_") as temporary:
            download_dir = Path(temporary)
            if args.only in {"all", "hemopi2"}:
                install_hemopi2(external_dir, download_dir)
            if args.only in {"all", "toxinpred3"}:
                install_toxinpred3(external_dir, download_dir)
            if args.only in {"all", "solrnn"}:
                install_solrnn(external_dir, download_dir)
        if args.create_venvs:
            venv_root = args.venv_root.expanduser().resolve()
            if args.only in {"all", "hemopi2"}:
                create_or_verify_venv(
                    destination=venv_root / "amp_hemopi2",
                    base_python=args.hemopi2_base_python.expanduser().resolve(),
                    requirements=HEMOPI2_REQUIREMENTS,
                    expected_sklearn="1.3.1",
                )
            if args.only in {"all", "toxinpred3"}:
                create_or_verify_venv(
                    destination=venv_root / "amp_toxinpred3",
                    base_python=args.toxinpred3_base_python.expanduser().resolve(),
                    requirements=TOXINPRED3_REQUIREMENTS,
                    expected_sklearn="1.0.2",
                )
    except SetupError as exc:
        print(f"setup_external_predictors: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
