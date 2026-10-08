"""Reproduce MOFormer and select random or native Pareto-ranked candidates.

The released MOFormer repository contains property checkpoints but omits their
inference class.  The adapter reconstructs the checkpoint-compatible ESM-2 +
MLP architecture and verifies it against the released training properties
before it is allowed to rank generated sequences.  Common MIC/HC50 predictors
are deliberately not called here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ....configuration import (
    load_comparison_config,
    require_mapping,
    resolve_project_path,
    write_json,
)


CANONICAL_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAXIMUM_COMPARISON_LENGTH = 40

# The fixed MOFormer commit imports these two classes but omits model/Embed.py.
# This minimal interface-compatible implementation is derived from the upstream
# Transformer project from which MOFormer copied Models.py:
# https://github.com/SamLynnEvans/Transformer/blob/master/Embed.py
_UPSTREAM_EMBED_MODULE = """import torch
import torch.nn as nn
import math
from torch.autograd import Variable


class Embedder(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embed(x)


class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_seq_len=200, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_seq_len, d_model)
        for pos in range(max_seq_len):
            for index in range(0, d_model, 2):
                pe[pos, index] = math.sin(pos / (10000 ** ((2 * index) / d_model)))
                pe[pos, index + 1] = math.cos(
                    pos / (10000 ** ((2 * (index + 1)) / d_model))
                )
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x * math.sqrt(self.d_model)
        sequence_length = x.size(1)
        pe = Variable(self.pe[:, :sequence_length], requires_grad=False)
        return self.dropout(x + pe)
"""
_UPSTREAM_EMBED_SHA256 = hashlib.sha256(
    _UPSTREAM_EMBED_MODULE.encode("utf-8")
).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[3] / "config.json",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "generate", "select", "all"),
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _run(
    command: Sequence[str],
    *,
    cwd: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> None:
    subprocess.run(
        list(command),
        check=True,
        cwd=cwd,
        env=None if environment is None else dict(environment),
    )


def _git_output(arguments: Sequence[str], cwd: Path) -> str:
    return subprocess.check_output(
        ["git", *arguments],
        cwd=cwd,
        text=True,
    ).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    columns: Sequence[str],
    *,
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def _replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"MOFormer compatibility edit expected one match in {path}, found {count}."
        )
    path.write_text(text.replace(old, new), encoding="utf-8")


def _replace_count(path: Path, old: str, new: str, expected_count: int) -> None:
    """Apply an idempotent source edit with an explicit occurrence count."""

    text = path.read_text(encoding="utf-8")
    if new in text and old not in text:
        return
    count = text.count(old)
    if count != expected_count:
        raise RuntimeError(
            f"MOFormer compatibility edit expected {expected_count} matches in "
            f"{path}, found {count}."
        )
    path.write_text(text.replace(old, new), encoding="utf-8")


def _ensure_embed_module(source_root: Path) -> None:
    """Restore the missing Transformer embedding module in the isolated clone."""

    embed_path = source_root / "model" / "Embed.py"
    if not embed_path.exists():
        embed_path.write_text(_UPSTREAM_EMBED_MODULE, encoding="utf-8")
        return
    observed = _sha256(embed_path)
    if observed != _UPSTREAM_EMBED_SHA256:
        raise RuntimeError(
            "MOFormer model/Embed.py differs from the pinned upstream Transformer "
            f"implementation: {embed_path}"
        )


def _apply_compatibility_edits(source_root: Path) -> None:
    """Apply narrow, idempotent path/output fixes to the isolated clone."""

    train_path = source_root / "train.py"
    inference_path = source_root / "inference.py"
    random_generation_path = source_root / "model" / "Rand_gen.py"
    _ensure_embed_module(source_root)
    calprop_argument = (
        "    parser.add_argument('-calProp', type=bool, default=False)  "
        "# if prop_temp.csv and prop_temp_te.csv exist, set False\n"
    )
    _replace_once(
        train_path,
        calprop_argument,
        calprop_argument
        + (
            "    parser.add_argument('-prop_data', type=str, required=True)\n"
            "    parser.add_argument('-prop_data_te', type=str, required=True)\n"
            "    parser.add_argument('-seed', type=int, default=42)\n"
        ),
    )
    _replace_once(
        train_path,
        "    PROP, PROP_te = pd.read_csv(\"/dataFinal/p_train.csv\"), "
        "pd.read_csv(\"/dataFinal/p_test.csv\")\n",
        "    np.random.seed(opt.seed)\n"
        "    torch.manual_seed(opt.seed)\n"
        "    if torch.cuda.is_available():\n"
        "        torch.cuda.manual_seed_all(opt.seed)\n"
        "    PROP, PROP_te = pd.read_csv(opt.prop_data), pd.read_csv(opt.prop_data_te)\n",
    )
    _replace_once(
        train_path,
        "    dst = 'save_mic_hemo'\n",
        "    dst = opt.save_folder_name\n    os.makedirs(dst, exist_ok=True)\n",
    )
    _replace_once(
        train_path,
        "import timeit\n",
        "import timeit\nimport os\n",
    )

    _replace_once(
        inference_path,
        "        n_samples = 1000\n",
        "        n_samples = opt.n_samples\n",
    )
    inference_text = inference_path.read_text(encoding="utf-8")
    if "with open(opt.output_path, 'a', encoding='utf-8') as f:" not in inference_text:
        _replace_once(
            inference_path,
            "            with open('0318_toxi_f.txt', 'a') as f:\n",
            "            with open(opt.output_path, 'a') as f:\n",
        )
    _replace_once(
        inference_path,
        "    parser.add_argument('-previous_beam', default=None)\n",
        "    parser.add_argument('-previous_beam', default=None)\n"
        "    parser.add_argument('-n_samples', type=int, default=1000)\n"
        "    parser.add_argument('-output_path', type=str, required=True)\n"
        "    parser.add_argument('-seed', type=int, default=42)\n",
    )
    _replace_once(
        inference_path,
        "    opt = parser.parse_args()\n\n    opt.device = 0 if opt.no_cuda is False else -1\n",
        "    opt = parser.parse_args()\n\n"
        "    np.random.seed(opt.seed)\n"
        "    torch.manual_seed(opt.seed)\n"
        "    if torch.cuda.is_available():\n"
        "        torch.cuda.manual_seed_all(opt.seed)\n"
        "    opt.device = 0 if opt.no_cuda is False else -1\n",
    )
    _replace_once(
        inference_path,
        "def gen_pep(cond, model, opt, SRC, TRG, toklen, z):\n"
        "    model.eval()\n\n"
        "    robustScaler = joblib.load(opt.load_weights + '/scaler.pkl')\n",
        "@torch.inference_mode()\n"
        "def gen_pep(cond, model, opt, SRC, TRG, toklen, z, robust_scaler):\n"
        "    model.eval()\n",
    )
    _replace_once(
        inference_path,
        "    cond = robustScaler.transform(cond)\n",
        "    cond = robust_scaler.transform(cond)\n",
    )
    _replace_once(
        inference_path,
        "def inference(opt, model, SRC, TRG):\n"
        "    peptides, val_check, conds_trg, conds_rdkit, toklen_check, toklen_gen = [], [], [], [], [], []\n",
        "def inference(opt, model, SRC, TRG):\n"
        "    peptides, val_check, conds_trg, conds_rdkit, toklen_check, toklen_gen = [], [], [], [], [], []\n"
        "    robust_scaler = joblib.load(opt.load_weights + '/scaler.pkl')\n",
    )
    _replace_count(
        inference_path,
        "peptide_tmp = gen_pep(conds[idx], model, opt, SRC, TRG, toklen, z)",
        "peptide_tmp = gen_pep("
        "conds[idx], model, opt, SRC, TRG, toklen, z, robust_scaler)",
        2,
    )
    _replace_once(
        inference_path,
        "peptides.append(gen_pep(cond + ',', model, opt, SRC, TRG, toklen, z))\n",
        "peptides.append(\n"
        "                gen_pep(\n"
        "                    cond + ',', model, opt, SRC, TRG, toklen, z, robust_scaler\n"
        "                )\n"
        "            )\n",
    )
    inference_text = inference_path.read_text(encoding="utf-8")
    if "Rejected empty output at attempt" not in inference_text:
        _replace_once(
            inference_path,
            "            print(f\"Task {idx + 1}/{n_samples} completed\")\n",
            "            print(f\"Task {idx + 1}/{n_samples} completed\", flush=True)\n",
        )
    _replace_once(
        inference_path,
        "        n_samples = opt.n_samples\n"
        "        nBins = [1000, 50, 50, 50, 50]\n"
        "        nBins = [100, 100, 100, 100, 100]\n\n"
        "        data = pd.read_csv(opt.load_traindata)\n"
        "        toklen_data = pd.read_csv(opt.load_toklendata)\n\n"
        "        conds = rand_gen_from_data_distribution(data, size=n_samples, nBins=nBins)\n"
        "        toklen_data = tokenlen_gen_from_data_distribution(data=toklen_data, nBins=int(toklen_data.max() - toklen_data.min()), size=n_samples)\n\n"
        "        start = time.time()\n"
        "        for idx in range(n_samples):\n"
        "            toklen = int(toklen_data[idx]) + 5  #\n\n"
        "            z = torch.Tensor(np.random.normal(size=(1, toklen, opt.latent_dim)))\n"
        "            peptide_tmp = gen_pep(conds[idx], model, opt, SRC, TRG, toklen, z, robust_scaler)\n"
        "            toklen_gen.append(peptide_tmp.count(' ') + 1)\n"
        "            peptide_tmp = ''.join(peptide_tmp).replace(\" \", \"\")\n"
        "            print(f\"Task {idx + 1}/{n_samples} completed\", flush=True)\n"
        "            with open(opt.output_path, 'a') as f:\n"
        "                f.write(peptide_tmp + '\\n')\n"
        "            peptides.append(peptide_tmp)\n",
        "        n_samples = opt.n_samples\n"
        "        max_attempts = n_samples + max(100, math.ceil(n_samples * 0.1))\n"
        "        nBins = [1000, 50, 50, 50, 50]\n"
        "        nBins = [100, 100, 100, 100, 100]\n\n"
        "        data = pd.read_csv(opt.load_traindata)\n"
        "        toklen_reference = pd.read_csv(opt.load_toklendata)\n\n"
        "        toklen_bins = int(\n"
        "            toklen_reference.iloc[:, 0].max()\n"
        "            - toklen_reference.iloc[:, 0].min()\n"
        "        )\n"
        "        conds = rand_gen_from_data_distribution(data, size=n_samples, nBins=nBins)\n"
        "        toklen_samples = tokenlen_gen_from_data_distribution(\n"
        "            data=toklen_reference, nBins=toklen_bins, size=n_samples\n"
        "        )\n\n"
        "        start = time.time()\n"
        "        completed = 0\n"
        "        for attempt in range(max_attempts):\n"
        "            if attempt < n_samples:\n"
        "                cond = conds[attempt]\n"
        "                toklen_value = toklen_samples[attempt]\n"
        "            else:\n"
        "                cond = rand_gen_from_data_distribution(\n"
        "                    data, size=1, nBins=nBins\n"
        "                )[0]\n"
        "                toklen_value = tokenlen_gen_from_data_distribution(\n"
        "                    data=toklen_reference,\n"
        "                    nBins=toklen_bins,\n"
        "                    size=1,\n"
        "                )[0]\n"
        "            toklen = int(toklen_value) + 5  #\n\n"
        "            z = torch.Tensor(np.random.normal(size=(1, toklen, opt.latent_dim)))\n"
        "            peptide_tmp = gen_pep(cond, model, opt, SRC, TRG, toklen, z, robust_scaler)\n"
        "            toklen_gen.append(peptide_tmp.count(' ') + 1)\n"
        "            peptide_tmp = ''.join(peptide_tmp).replace(\" \", \"\")\n"
        "            if not peptide_tmp:\n"
        "                print(f\"Rejected empty output at attempt {attempt + 1}\", flush=True)\n"
        "                continue\n"
        "            completed += 1\n"
        "            print(f\"Task {completed}/{n_samples} completed\", flush=True)\n"
        "            with open(opt.output_path, 'a', encoding='utf-8') as f:\n"
        "                f.write(peptide_tmp + '\\n')\n"
        "            peptides.append(peptide_tmp)\n"
        "            if completed == n_samples:\n"
        "                break\n"
        "        if completed != n_samples:\n"
        "            raise RuntimeError(\n"
        "                f\"MOFormer produced {completed} non-empty sequences after \"\n"
        "                f\"{max_attempts} attempts; {n_samples} were requested.\"\n"
        "            )\n",
    )
    _replace_once(
        random_generation_path,
        "def rand_gen_from_data_distribution(data, size, nBins):\n"
        "    # condition =   (data['HEMO'] <=0.7) & ( data['MIC']<=2)\n"
        "    # data=data.loc[condition]\n"
        "    H, edges = np.histogramdd(data.values, bins=(nBins[0], nBins[1], nBins[2], nBins[3], nBins[4]))\n"
        "    P = H/len(data)\n"
        "    P_flatten = P.reshape(-1)\n\n"
        "    dxc_MIC, dxc_HEMO, dxc_PCA1, dxc_PCA2, dxc_PCA3 = np.diff(edges[0])[0], np.diff(edges[1])[0], np.diff(edges[2])[0], np.diff(edges[3])[0], np.diff(edges[4])[0]\n"
        "    xc_MIC, xc_HEMO, xc_PCA1 , xc_PCA2, xc_PCA3= edges[0][0:-1] + 0.5 * dxc_MIC, edges[1][0:-1] + 0.5 * dxc_HEMO, edges[2][0:-1] + 0.5 * dxc_PCA1, edges[3][0:-1] + 0.5 * dxc_PCA2, edges[4][0:-1] + 0.5 * dxc_PCA3\n\n"
        "    samples_idx = np.random.choice(len(P_flatten), size=size, p=P_flatten)\n"
        "    samples_idx = np.array(np.unravel_index(samples_idx, P.shape)).T\n\n"
        "    samples = np.zeros_like(samples_idx, dtype=np.float64)\n\n"
        "    for i in range(len(samples_idx)):\n"
        "        samples[i] = [xc_MIC[samples_idx[i][0]], xc_HEMO[samples_idx[i][1]], xc_PCA1[samples_idx[i][2]], xc_PCA2[samples_idx[i][3]], xc_PCA3[samples_idx[i][4]]]\n\n"
        "    random_noise = np.random.uniform(low=-0.5, high=0.5, size=np.shape(samples))\n"
        "    random_noise[:, 0] = random_noise[:, 0] * dxc_MIC\n"
        "    random_noise[:, 1] = random_noise[:, 1] * dxc_HEMO\n"
        "    random_noise[:, 2] = random_noise[:, 2] * dxc_PCA1\n"
        "    random_noise[:, 3] = random_noise[:, 3] * dxc_PCA2\n"
        "    random_noise[:, 4] = random_noise[:, 4] * dxc_PCA3\n\n"
        "    samples = samples + random_noise\n\n"
        "    return samples\n",
        "def rand_gen_from_data_distribution(data, size, nBins):\n"
        "    values = data.to_numpy(dtype=np.float64)\n"
        "    if values.ndim != 2 or values.shape[1] != 5:\n"
        "        raise ValueError('MOFormer condition data must have five columns.')\n"
        "    if values.shape[0] == 0 or not np.isfinite(values).all():\n"
        "        raise ValueError('MOFormer condition data must be non-empty and finite.')\n"
        "    if len(nBins) != 5 or any(int(count) < 1 for count in nBins):\n"
        "        raise ValueError('MOFormer condition bins must contain five positive integers.')\n\n"
        "    edges = [\n"
        "        np.histogram_bin_edges(values[:, axis], bins=int(nBins[axis]))\n"
        "        for axis in range(values.shape[1])\n"
        "    ]\n"
        "    sampled_rows = values[np.random.randint(0, values.shape[0], size=size)]\n"
        "    samples = np.empty((size, values.shape[1]), dtype=np.float64)\n"
        "    for axis, axis_edges in enumerate(edges):\n"
        "        bin_indices = np.searchsorted(\n"
        "            axis_edges, sampled_rows[:, axis], side='right'\n"
        "        ) - 1\n"
        "        bin_indices = np.clip(bin_indices, 0, len(axis_edges) - 2)\n"
        "        lower = axis_edges[bin_indices]\n"
        "        upper = axis_edges[bin_indices + 1]\n"
        "        samples[:, axis] = np.random.uniform(lower, upper)\n"
        "    return samples\n",
    )


def prepare_source(
    repository_url: str,
    expected_revision: str,
    work_dir: Path,
) -> dict[str, object]:
    """Create and patch a pinned MOFormer clone under the method work folder."""

    clone_root = work_dir / "source"
    if not clone_root.exists():
        clone_root.parent.mkdir(parents=True, exist_ok=True)
        _run(("git", "clone", repository_url, str(clone_root)))
        _run(("git", "checkout", expected_revision), cwd=clone_root)
    if not (clone_root / ".git").is_dir():
        raise FileExistsError(
            f"MOFormer work source exists but is not a Git clone: {clone_root}"
        )
    revision = _git_output(("rev-parse", "HEAD"), clone_root)
    if revision != expected_revision:
        raise ValueError(
            f"MOFormer revision mismatch: expected {expected_revision}, observed {revision}."
        )
    source_root = clone_root / "MOFormer"
    required = (
        source_root / "train.py",
        source_root / "inference.py",
        source_root / "data" / "p_train.csv",
        source_root / "checkpoint" / "best_mic_model.pth",
        source_root / "checkpoint" / "best_hemo_model.pth",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"MOFormer release is incomplete: {missing}")
    _apply_compatibility_edits(source_root)
    return {
        "repository_url": repository_url,
        "revision": revision,
        "source_root": str(source_root),
        "compatibility_edits": (
            "isolated upstream Embed.py restoration plus hard-coded path, seed, "
            "output-path, save-directory, sparse condition sampling, bounded-memory "
            "inference, and bounded empty-output retry fixes"
        ),
    }


def _source_root(work_dir: Path, expected_revision: str) -> Path:
    clone_root = work_dir / "source"
    if not (clone_root / ".git").is_dir():
        raise FileNotFoundError(
            f"Prepared MOFormer clone was not found: {clone_root}. Run prepare first."
        )
    revision = _git_output(("rev-parse", "HEAD"), clone_root)
    if revision != expected_revision:
        raise ValueError(
            f"MOFormer revision mismatch: expected {expected_revision}, observed {revision}."
        )
    source_root = clone_root / "MOFormer"
    _apply_compatibility_edits(source_root)
    return source_root


def _python_path(source_root: Path) -> str:
    entries = (source_root, source_root / "model")
    existing = os.environ.get("PYTHONPATH", "")
    values = [str(path) for path in entries]
    if existing:
        values.append(existing)
    return os.pathsep.join(values)


def train_moformer(
    source_root: Path,
    work_dir: Path,
    training: Mapping[str, Any],
    *,
    resume: bool,
    overwrite: bool,
) -> dict[str, object]:
    """Run the authors' conditional Transformer training in an isolated cwd."""

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("MOFormer training requires PyTorch.") from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            "MOFormer's released training code requires a visible CUDA GPU."
        )
    run_dir = work_dir / "run"
    model_dir = run_dir / "model"
    weights_path = model_dir / "model_weights"
    if weights_path.is_file() and resume:
        return {"status": "resumed", "weights": str(weights_path)}
    if weights_path.exists() and not overwrite:
        raise FileExistsError(
            f"MOFormer weights already exist: {weights_path}. Use --resume or --overwrite."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = _python_path(source_root)
    environment["PYTHONHASHSEED"] = str(int(training.get("seed", 42)))
    command = (
        sys.executable,
        str(source_root / "train.py"),
        "-src_data",
        str(source_root / "data" / "train.txt"),
        "-src_data_te",
        str(source_root / "data" / "test.txt"),
        "-trg_data",
        str(source_root / "data" / "train.txt"),
        "-trg_data_te",
        str(source_root / "data" / "test.txt"),
        "-prop_data",
        str(source_root / "data" / "p_train.csv"),
        "-prop_data_te",
        str(source_root / "data" / "p_test.csv"),
        "-epochs",
        str(int(training.get("epochs", 50))),
        "-batchsize",
        str(int(training.get("batch_size", 64))),
        "-seed",
        str(int(training.get("seed", 42))),
        "-save_folder_name",
        str(model_dir),
    )
    _run(command, cwd=run_dir, environment=environment)
    required = (
        weights_path,
        model_dir / "SRC.pkl",
        model_dir / "TRG.pkl",
        model_dir / "scaler.pkl",
        run_dir / "toklen_list.csv",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"MOFormer training completed without required files: {missing}")
    return {"status": "completed", "weights": str(weights_path)}


def _line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def generate_moformer(
    source_root: Path,
    work_dir: Path,
    generation: Mapping[str, Any],
    *,
    resume: bool,
    overwrite: bool,
) -> dict[str, object]:
    """Generate raw candidates over independent, reproducible random seeds."""

    try:
        import torch
    except ImportError as error:
        raise RuntimeError("MOFormer generation requires PyTorch.") from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            "MOFormer's released beam-search code requires a visible CUDA GPU."
        )
    run_dir = work_dir / "run"
    model_dir = run_dir / "model"
    if not (model_dir / "model_weights").is_file():
        raise FileNotFoundError("MOFormer model weights are missing. Run train first.")
    seeds_value = generation.get("seeds", [42, 43, 44, 45, 46])
    if not isinstance(seeds_value, list) or not seeds_value:
        raise ValueError("MOFormer generation.seeds must be a non-empty list.")
    seeds = [int(seed) for seed in seeds_value]
    raw_per_seed = int(generation.get("raw_per_seed", 2000))
    if raw_per_seed < 1:
        raise ValueError("MOFormer raw_per_seed must be positive.")
    generated_dir = work_dir / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = _python_path(source_root)
    counts: dict[str, int] = {}
    for seed in seeds:
        output_path = generated_dir / f"seed_{seed}.txt"
        if output_path.is_file() and resume:
            count = _line_count(output_path)
            if count != raw_per_seed:
                raise ValueError(
                    f"Incomplete resumed MOFormer output {output_path}: "
                    f"expected {raw_per_seed}, observed {count}."
                )
            counts[str(seed)] = count
            continue
        if output_path.exists():
            if not overwrite:
                raise FileExistsError(
                    f"MOFormer raw output already exists: {output_path}"
                )
            output_path.write_text("", encoding="utf-8")
        command = (
            sys.executable,
            str(source_root / "inference.py"),
            "-load_weights",
            str(model_dir),
            "-load_traindata",
            str(source_root / "data" / "p_train.csv"),
            "-load_toklendata",
            str(run_dir / "toklen_list.csv"),
            "-n_samples",
            str(raw_per_seed),
            "-output_path",
            str(output_path),
            "-seed",
            str(seed),
        )
        _run(command, cwd=run_dir, environment=environment)
        count = _line_count(output_path)
        if count != raw_per_seed:
            raise RuntimeError(
                f"MOFormer generated {count} rows for seed {seed}; "
                f"{raw_per_seed} were requested."
            )
        counts[str(seed)] = count
    return {"status": "completed", "raw_counts": counts}


class _FenwickMaximum:
    def __init__(self, size: int) -> None:
        self._values = [0] * (size + 1)

    def update(self, index: int, value: int) -> None:
        while index < len(self._values):
            self._values[index] = max(self._values[index], value)
            index += index & -index

    def query(self, index: int) -> int:
        result = 0
        while index > 0:
            result = max(result, self._values[index])
            index -= index & -index
        return result


def pareto_ranks_2d(objectives: Sequence[tuple[float, float]]) -> list[int]:
    """Return exact one-based nondominated depth for minimized 2D points."""

    if not objectives:
        return []
    if any(not math.isfinite(value) for point in objectives for value in point):
        raise ValueError("Pareto objectives must be finite.")
    y_values = sorted({point[1] for point in objectives})
    indexed = sorted(
        enumerate(objectives),
        key=lambda item: (item[1][0], item[1][1], item[0]),
    )
    ranks = [0] * len(objectives)
    tree = _FenwickMaximum(len(y_values))
    cursor = 0
    while cursor < len(indexed):
        group_end = cursor + 1
        x_value = indexed[cursor][1][0]
        while group_end < len(indexed) and indexed[group_end][1][0] == x_value:
            group_end += 1
        group = indexed[cursor:group_end]
        same_x_best = 0
        same_y_start = 0
        pending_updates: list[tuple[int, int]] = []
        while same_y_start < len(group):
            same_y_end = same_y_start + 1
            y_value = group[same_y_start][1][1]
            while same_y_end < len(group) and group[same_y_end][1][1] == y_value:
                same_y_end += 1
            y_index = bisect_right(y_values, y_value)
            rank = 1 + max(tree.query(y_index), same_x_best)
            for original_index, _ in group[same_y_start:same_y_end]:
                ranks[original_index] = rank
            pending_updates.append((y_index, rank))
            same_x_best = max(same_x_best, rank)
            same_y_start = same_y_end
        for y_index, rank in pending_updates:
            tree.update(y_index, rank)
        cursor = group_end
    return ranks


def crowding_distances(
    objectives: Sequence[tuple[float, float]],
    ranks: Sequence[int],
) -> list[float]:
    """Compute deterministic NSGA-II crowding distance within every front."""

    if len(objectives) != len(ranks):
        raise ValueError("objectives and ranks must have equal length.")
    distances = [0.0] * len(objectives)
    for rank in sorted(set(ranks)):
        front = [index for index, value in enumerate(ranks) if value == rank]
        if len(front) <= 2:
            for index in front:
                distances[index] = math.inf
            continue
        for axis in (0, 1):
            ordered = sorted(front, key=lambda index: (objectives[index][axis], index))
            distances[ordered[0]] = math.inf
            distances[ordered[-1]] = math.inf
            lower = objectives[ordered[0]][axis]
            upper = objectives[ordered[-1]][axis]
            span = upper - lower
            if span == 0.0:
                continue
            for position in range(1, len(ordered) - 1):
                index = ordered[position]
                if math.isinf(distances[index]):
                    continue
                previous_value = objectives[ordered[position - 1]][axis]
                next_value = objectives[ordered[position + 1]][axis]
                distances[index] += (next_value - previous_value) / span
    return distances


def native_selection_order(
    objectives: Sequence[tuple[float, float]],
    ranks: Sequence[int],
    distances: Sequence[float],
) -> list[int]:
    """Order fronts, using crowding distance only to resolve a front boundary."""

    if not (len(objectives) == len(ranks) == len(distances)):
        raise ValueError("objectives, ranks, and distances must have equal length.")
    return sorted(
        range(len(objectives)),
        key=lambda index: (
            ranks[index],
            -distances[index],
            objectives[index][0],
            objectives[index][1],
            index,
        ),
    )


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("Pearson correlation requires equal vectors of length >= 2.")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (x_value - left_mean) * (y_value - right_mean)
        for x_value, y_value in zip(left, right)
    )
    left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left))
    right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right))
    if left_scale == 0.0 or right_scale == 0.0:
        raise ValueError("Pearson correlation is undefined for a constant vector.")
    return numerator / (left_scale * right_scale)


def _load_property_targets(path: Path, limit: int) -> tuple[list[float], list[float]]:
    mic: list[float] = []
    hemo: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mic.append(float(row["MIC"]))
            hemo.append(float(row["HEMO"]))
            if len(mic) == limit:
                break
    return mic, hemo


def _build_native_predictor(
    torch: Any,
    transformers: Any,
    *,
    kind: str,
    base_model_id: str,
) -> Any:
    if kind == "mic":
        bert_output, hidden, final_output = 1024, (512, 256, 64), 1
    elif kind == "hemo":
        bert_output, hidden, final_output = 320, (256, 128, 64), 2
    else:
        raise ValueError(f"Unknown MOFormer native predictor kind: {kind}")

    class NativePredictor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            config = transformers.EsmConfig.from_pretrained(
                base_model_id,
                num_labels=bert_output,
            )
            self.bert = transformers.EsmForSequenceClassification(config)
            self.fc1 = torch.nn.Linear(bert_output, hidden[0])
            self.bn1 = torch.nn.BatchNorm1d(hidden[0])
            self.fc2 = torch.nn.Linear(hidden[0], hidden[1])
            self.bn2 = torch.nn.BatchNorm1d(hidden[1])
            self.fc3 = torch.nn.Linear(hidden[1], hidden[2])
            self.bn3 = torch.nn.BatchNorm1d(hidden[2])
            self.output_layer = torch.nn.Linear(hidden[2], final_output)

        def forward(self, **tokens: Any) -> Any:
            values = self.bert(**tokens).logits
            values = torch.relu(self.bn1(self.fc1(values)))
            values = torch.relu(self.bn2(self.fc2(values)))
            values = torch.relu(self.bn3(self.fc3(values)))
            return self.output_layer(values)

    return NativePredictor()


def _load_native_models(
    source_root: Path,
    base_model_id: str,
    device: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as error:
        raise RuntimeError(
            "MOFormer native scoring requires torch and transformers in the "
            "configured moformer environment."
        ) from error
    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model_id)
    models: list[Any] = []
    for kind in ("mic", "hemo"):
        model = _build_native_predictor(
            torch,
            transformers,
            kind=kind,
            base_model_id=base_model_id,
        )
        checkpoint = source_root / "checkpoint" / f"best_{kind}_model.pth"
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint, map_location="cpu")
        state.pop("bert.esm.embeddings.position_ids", None)
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        models.append(model)
    return torch, transformers, tokenizer, models[0], models[1]


def _predict_native(
    sequences: Sequence[str],
    *,
    torch: Any,
    tokenizer: Any,
    mic_model: Any,
    hemo_model: Any,
    device: Any,
    batch_size: int,
) -> tuple[list[float], list[float]]:
    mic_values: list[float] = []
    hemo_values: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = list(sequences[start : start + batch_size])
            tokens = tokenizer(batch, return_tensors="pt", padding=True)
            tokens = {key: value.to(device) for key, value in tokens.items()}
            mic = mic_model(**tokens).reshape(-1)
            hemo_logits = hemo_model(**tokens)
            hemo = torch.softmax(hemo_logits, dim=1)[:, 1]
            mic_values.extend(float(value) for value in mic.detach().cpu())
            hemo_values.extend(float(value) for value in hemo.detach().cpu())
    return mic_values, hemo_values


def _raw_sequences(
    work_dir: Path,
    *,
    minimum_length: int,
    maximum_length: int,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Load unique canonical candidates within the shared scoring domain."""

    if minimum_length < 3 or maximum_length < minimum_length:
        raise ValueError(
            "MOFormer candidate lengths must satisfy 3 <= minimum <= maximum."
        )
    generated_dir = work_dir / "generated"
    paths = sorted(generated_dir.glob("seed_*.txt"))
    if not paths:
        raise FileNotFoundError("No MOFormer seed outputs were found. Run generate first.")
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    counts = {
        "raw_count": 0,
        "excluded_empty": 0,
        "excluded_invalid_residue": 0,
        "excluded_under_minimum_length": 0,
        "excluded_over_maximum_length": 0,
        "excluded_duplicate": 0,
    }
    for path in paths:
        seed = int(path.stem.split("_", 1)[1])
        with path.open("r", encoding="utf-8") as handle:
            for source_index, line in enumerate(handle):
                counts["raw_count"] += 1
                sequence = "".join(line.split()).upper()
                if not sequence:
                    counts["excluded_empty"] += 1
                    continue
                if not set(sequence) <= CANONICAL_AMINO_ACIDS:
                    counts["excluded_invalid_residue"] += 1
                    continue
                if len(sequence) < minimum_length:
                    counts["excluded_under_minimum_length"] += 1
                    continue
                if len(sequence) > maximum_length:
                    counts["excluded_over_maximum_length"] += 1
                    continue
                if sequence in seen:
                    counts["excluded_duplicate"] += 1
                    continue
                seen.add(sequence)
                rows.append(
                    {
                        "sequence": sequence,
                        "source_seed": seed,
                        "source_index": source_index,
                    }
                )
    counts["retained_count"] = len(rows)
    counts["minimum_length"] = minimum_length
    counts["maximum_length"] = maximum_length
    return rows, counts


def select_moformer(
    source_root: Path,
    work_dir: Path,
    output_dir: Path,
    native_config: Mapping[str, Any],
    *,
    comparison_count: int,
    revision: str,
    resume: bool,
    overwrite: bool,
    selection_mode: str = "pareto",
    selection_seed: int = 42,
) -> dict[str, object]:
    """Select filtered candidates by random sampling or validated native fronts."""

    if selection_mode not in {"random", "pareto"}:
        raise ValueError(f"Unknown MOFormer selection mode: {selection_mode!r}")
    if comparison_count < 1:
        raise ValueError("MOFormer comparison_count must be positive.")

    candidate_path = output_dir / "candidate_pool.csv"
    final_path = output_dir / "final_sequences.csv"
    metadata_path = output_dir / "metadata.json"
    if resume and final_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        final_count = _line_count(final_path) - 1
        if (
            final_count != comparison_count
            or metadata.get("selection_mode", "pareto") != selection_mode
            or (
                selection_mode == "random"
                and metadata.get("selection_seed") != selection_seed
            )
        ):
            raise ValueError(
                "Existing MOFormer selection does not match the requested count, "
                "mode, or random seed. Use --overwrite."
            )
        return {"status": "resumed", "final_count": final_count}
    existing = [path for path in (candidate_path, final_path, metadata_path) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"MOFormer selection outputs already exist: {existing}. "
            "Use --resume or --overwrite."
        )
    maximum_length = int(native_config.get("maximum_length", 0))
    minimum_length = int(native_config.get("minimum_length", 3))
    if maximum_length != MAXIMUM_COMPARISON_LENGTH:
        raise ValueError(
            "MOFormer native_scoring.maximum_length must be 40 aa for the "
            "shared MIC/HC50 scoring domain."
        )
    rows, candidate_filter = _raw_sequences(
        work_dir,
        minimum_length=minimum_length,
        maximum_length=maximum_length,
    )
    if len(rows) < comparison_count:
        raise ValueError(
            f"MOFormer yielded only {len(rows)} unique canonical sequences no "
            f"longer than {maximum_length} aa; {comparison_count} are required. "
            f"Candidate filter: {candidate_filter}"
        )
    if selection_mode == "random":
        selected_rows = random.Random(selection_seed).sample(rows, comparison_count)
        _write_csv(
            final_path,
            ({"sequence": row["sequence"]} for row in selected_rows),
            ("sequence",),
            overwrite=overwrite,
        )
        metadata = {
            "method": "MOFormer",
            "source_mode": "method_reproduction_from_released_training_data",
            "source_revision": revision,
            "source_root": str(source_root),
            "native_final_definition": (
                "Uniform random sampling without replacement from globally unique "
                f"canonical generated sequences of {minimum_length}-{maximum_length} aa."
            ),
            "selection_mode": selection_mode,
            "selection_seed": selection_seed,
            "candidate_filter": candidate_filter,
            "candidate_count": len(rows),
            "final_count": comparison_count,
            "native_scoring_applied_during_selection": False,
            "common_evaluation_applied_during_selection": False,
            "software": {"python": platform.python_version()},
        }
        write_json(metadata_path, metadata, overwrite=overwrite)
        return {
            "status": "completed",
            "selection_mode": selection_mode,
            "selection_seed": selection_seed,
            "candidate_count": len(rows),
            "final_count": comparison_count,
            "candidate_filter": candidate_filter,
        }
    base_model_id = str(native_config.get("base_model_id", "")).strip()
    if not base_model_id:
        raise ValueError("MOFormer native_scoring.base_model_id must not be empty.")
    batch_size = int(native_config.get("batch_size", 128))
    validation_count = int(native_config.get("validation_count", 512))
    if batch_size < 1 or validation_count < 2:
        raise ValueError("MOFormer scoring batch_size and validation_count are invalid.")

    import torch

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch_module, transformers, tokenizer, mic_model, hemo_model = _load_native_models(
        source_root,
        base_model_id,
        device,
    )
    validation_sequences = (
        source_root / "data" / "train.txt"
    ).read_text(encoding="utf-8").splitlines()[:validation_count]
    target_mic, target_hemo = _load_property_targets(
        source_root / "data" / "p_train.csv",
        len(validation_sequences),
    )
    predicted_mic, predicted_hemo = _predict_native(
        validation_sequences,
        torch=torch_module,
        tokenizer=tokenizer,
        mic_model=mic_model,
        hemo_model=hemo_model,
        device=device,
        batch_size=batch_size,
    )
    mic_correlation = _pearson(predicted_mic, target_mic)
    hemo_correlation = _pearson(predicted_hemo, target_hemo)
    minimum_mic = float(native_config.get("minimum_mic_correlation", 0.85))
    minimum_hemo = float(native_config.get("minimum_hemo_correlation", 0.9))
    if mic_correlation < minimum_mic or hemo_correlation < minimum_hemo:
        raise RuntimeError(
            "Reconstructed MOFormer native predictors failed release-data validation: "
            f"MIC r={mic_correlation:.4f} (required {minimum_mic:.4f}), "
            f"HEMO r={hemo_correlation:.4f} (required {minimum_hemo:.4f})."
        )

    sequences = [str(row["sequence"]) for row in rows]
    mic_values, hemo_values = _predict_native(
        sequences,
        torch=torch_module,
        tokenizer=tokenizer,
        mic_model=mic_model,
        hemo_model=hemo_model,
        device=device,
        batch_size=batch_size,
    )
    objectives = list(zip(mic_values, hemo_values))
    ranks = pareto_ranks_2d(objectives)
    distances = crowding_distances(objectives, ranks)
    order = native_selection_order(objectives, ranks, distances)
    candidate_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        candidate_rows.append(
            {
                **row,
                "native_mic_log10_um": mic_values[index],
                "native_hemo_probability": hemo_values[index],
                "pareto_rank": ranks[index],
                "crowding_distance": (
                    "inf" if math.isinf(distances[index]) else distances[index]
                ),
            }
        )
    _write_csv(
        candidate_path,
        candidate_rows,
        (
            "sequence",
            "source_seed",
            "source_index",
            "native_mic_log10_um",
            "native_hemo_probability",
            "pareto_rank",
            "crowding_distance",
        ),
        overwrite=overwrite,
    )
    selected = order[:comparison_count]
    _write_csv(
        final_path,
        ({"sequence": sequences[index]} for index in selected),
        ("sequence",),
        overwrite=overwrite,
    )
    write_json(
        metadata_path,
        {
            "method": "MOFormer",
            "selection_mode": selection_mode,
            "source_mode": "method_reproduction_from_released_training_data",
            "source_revision": revision,
            "source_root": str(source_root),
            "native_final_definition": (
                f"Unique canonical generated sequences no longer than "
                f"{maximum_length} aa, ordered by native MIC/HEMO Pareto front, "
                "with NSGA-II crowding distance used within fronts."
            ),
            "candidate_filter": candidate_filter,
            "native_predictor_implementation": (
                "checkpoint-compatible ESM-2 + MLP reconstruction; the release omits "
                "the original predictor class"
            ),
            "native_predictor_validation": {
                "count": len(validation_sequences),
                "mic_pearson_r": mic_correlation,
                "hemo_pearson_r": hemo_correlation,
                "minimum_mic_pearson_r": minimum_mic,
                "minimum_hemo_pearson_r": minimum_hemo,
            },
            "native_predictor_checkpoints": {
                "mic_sha256": _sha256(
                    source_root / "checkpoint" / "best_mic_model.pth"
                ),
                "hemo_sha256": _sha256(
                    source_root / "checkpoint" / "best_hemo_model.pth"
                ),
            },
            "candidate_count": len(rows),
            "final_count": comparison_count,
            "common_evaluation_applied_during_selection": False,
            "software": {
                "python": platform.python_version(),
                "torch": torch_module.__version__,
                "transformers": transformers.__version__,
            },
        },
        overwrite=overwrite,
    )
    return {
        "status": "completed",
        "candidate_count": len(rows),
        "final_count": comparison_count,
        "candidate_filter": candidate_filter,
        "mic_validation_r": mic_correlation,
        "hemo_validation_r": hemo_correlation,
    }


def run_moformer(
    config_path: str | Path,
    *,
    stage: str,
    resume: bool,
    overwrite: bool,
) -> dict[str, object]:
    """Run one or all MOFormer method-reproduction stages."""

    if resume and overwrite:
        raise ValueError("--resume and --overwrite cannot be used together.")
    config, project_root = load_comparison_config(config_path)
    baselines = require_mapping(
        config.get("multiobjective_baselines"),
        "multiobjective_baselines",
    )
    moformer = require_mapping(
        baselines.get("moformer"),
        "multiobjective_baselines.moformer",
    )
    work_dir = resolve_project_path(
        project_root,
        moformer.get("work_dir"),
        "multiobjective_baselines.moformer.work_dir",
    )
    output_dir = resolve_project_path(
        project_root,
        moformer.get("output_dir"),
        "multiobjective_baselines.moformer.output_dir",
    )
    repository_url = str(moformer.get("repository_url", "")).strip()
    expected_revision = str(moformer.get("expected_revision", "")).strip()
    if not repository_url or not expected_revision:
        raise ValueError("MOFormer repository_url and expected_revision are required.")
    result: dict[str, object] = {}
    if stage in {"prepare", "all"}:
        result["prepare"] = prepare_source(
            repository_url,
            expected_revision,
            work_dir,
        )
    source_root = _source_root(work_dir, expected_revision)
    if stage in {"train", "all"}:
        result["train"] = train_moformer(
            source_root,
            work_dir,
            require_mapping(
                moformer.get("training"),
                "multiobjective_baselines.moformer.training",
            ),
            resume=resume,
            overwrite=overwrite,
        )
    if stage in {"generate", "all"}:
        result["generate"] = generate_moformer(
            source_root,
            work_dir,
            require_mapping(
                moformer.get("generation"),
                "multiobjective_baselines.moformer.generation",
            ),
            resume=resume,
            overwrite=overwrite,
        )
    if stage in {"select", "all"}:
        result["select"] = select_moformer(
            source_root,
            work_dir,
            output_dir,
            require_mapping(
                moformer.get("native_scoring"),
                "multiobjective_baselines.moformer.native_scoring",
            ),
            comparison_count=int(baselines.get("comparison_count", 2000)),
            revision=expected_revision,
            resume=resume,
            overwrite=overwrite,
            selection_mode=str(moformer.get("selection_mode", "pareto")),
            selection_seed=int(moformer.get("selection_seed", 42)),
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = run_moformer(
        args.config,
        stage=args.stage,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "crowding_distances",
    "native_selection_order",
    "pareto_ranks_2d",
    "prepare_source",
    "run_moformer",
]
