#!/usr/bin/env python
"""Campagne d'explicabilité réelle Captum/SHAP sur checkpoints vérifiés.

Le script orchestre l'exécution de ``scripts/run_explainability.py`` pour
plusieurs modèles et plusieurs méthodes sur le split interne ``internal_v001``
(batches 1–28 uniquement), journalise les succès et les échecs réels (par
exemple DeepExplainer incompatible avec les opérations récurrentes), puis
produit des rapports JSON/Markdown, un CSV local par échantillon et des
figures temporelles/canaux/distributions.

Aucune conclusion causale n'est produite : les attributions mesurent la
sensibilité locale ou globale du modèle à ses entrées. La cible ``HLC`` est
reconstruite comme ``HLC_mit + HLC_ext`` ; son attribution est dérivée.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import yaml

from coenergy.data.internal_splits import validate_internal_split
from coenergy.data.schema import TARGET_LABELS
from coenergy.explainability.contracts import (
    CAPTUM_METHODS,
    SHAP_METHODS,
    SUPPORTED_METHODS,
    file_sha256,
)
from coenergy.explainability.storage import (
    ExplanationStore,
    aggregate_channel,
    aggregate_windows,
)

WINDOW_SIZE_DEFAULT = 10


class CampaignError(RuntimeError):
    """Configuration ou exécution de campagne invalide."""


def _now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _resolve(path: str | Path | None, *, base: Path = PROJECT_ROOT) -> Path | None:
    if path is None:
        return None
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (base / candidate)


def _version(package: str) -> str:
    try:
        return importlib_metadata.version(package)
    except importlib_metadata.PackageNotFoundError:
        return "not-installed"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CampaignError(f"Configuration de campagne introuvable : {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise CampaignError("La configuration de campagne doit être un mapping YAML.")
    return dict(payload)


def _validate_campaign(
    config: Mapping[str, Any],
    *,
    data_dir_override: Path | None,
    checkpoints_root_override: Path | None,
    output_dir_override: Path | None,
    require_files: bool,
) -> dict[str, Any]:
    campaign_id = config.get("campaign_id")
    if not isinstance(campaign_id, str) or not campaign_id.strip():
        raise CampaignError("campaign_id manquant.")
    split_path = _resolve(config.get("split_manifest"))
    if split_path is None or not split_path.is_file():
        raise CampaignError("split_manifest requis et doit exister.")
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    if manifest.get("test_batches_accessed") is not False:
        raise CampaignError("Le manifeste de split doit déclarer test_batches_accessed=false.")
    if any(int(batch) not in range(1, 29) for batch in manifest.get("source_batches", [])):
        raise CampaignError("Le split interne doit être strictement inclus dans 1–28.")
    expected = config.get("expected") or {}
    if (
        isinstance(expected, Mapping)
        and expected.get("split_manifest_hash")
        and manifest.get("hash") != expected["split_manifest_hash"]
    ):
        raise CampaignError(
            "Hash du manifeste de split incohérent avec expected.split_manifest_hash."
        )

    sample_size = config.get("sample_size")
    if not isinstance(sample_size, int) or isinstance(sample_size, bool) or sample_size <= 0:
        raise CampaignError("sample_size doit être un entier > 0.")
    seed = config.get("seed", 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise CampaignError("seed doit être un entier >= 0.")
    targets_raw = config.get("targets") or list(TARGET_LABELS)
    if not isinstance(targets_raw, (list, tuple)) or not targets_raw:
        raise CampaignError("targets doit être une liste non vide.")
    targets = [str(target) for target in targets_raw]
    if len(set(targets)) != len(targets) or any(t not in TARGET_LABELS for t in targets):
        raise CampaignError(f"targets invalides : {targets}.")

    methods_raw = config.get("methods")
    if not isinstance(methods_raw, Mapping) or not methods_raw:
        raise CampaignError("methods doit être un mapping non vide.")
    methods: dict[str, dict[str, Any]] = {}
    for method, params in methods_raw.items():
        method_name = str(method)
        if method_name not in SUPPORTED_METHODS:
            raise CampaignError(f"Méthode inconnue : {method_name!r}.")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            raise CampaignError(f"Paramètres de {method_name} doivent être un mapping.")
        normalized_params = {str(key): value for key, value in dict(params).items()}
        if method_name == "shap_kernel":
            background_size = int(
                normalized_params.get(
                    "background_size", normalized_params.get("eval_samples", 0)
                )
            )
            if background_size > 50:
                raise CampaignError("shap_kernel limité à <= 50 fonds.")
        methods[method_name] = normalized_params
    if "permutation" in methods and sample_size < 2:
        raise CampaignError("La méthode permutation exige sample_size >= 2.")

    checkpoints_root = checkpoints_root_override or _resolve(config.get("checkpoints_root"))
    if checkpoints_root is None:
        raise CampaignError("checkpoints_root requis (config ou --checkpoints-root).")
    checkpoints_root = checkpoints_root.expanduser().resolve()
    data_dir = data_dir_override or _resolve(config.get("data_dir"))
    if data_dir is None:
        raise CampaignError("data_dir requis (config ou --data-dir).")
    data_dir = data_dir.expanduser().resolve()
    output_dir = output_dir_override or _resolve(config.get("output_dir"))
    if output_dir is None:
        raise CampaignError("output_dir requis (config ou --output-dir).")
    output_dir = output_dir.expanduser().resolve()

    models_raw = config.get("models")
    if not isinstance(models_raw, (list, tuple)) or not models_raw:
        raise CampaignError("models doit être une liste non vide.")
    models: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for item in models_raw:
        if not isinstance(item, Mapping):
            raise CampaignError("Chaque entrée models doit être un mapping.")
        label = item.get("label")
        model_key = item.get("model_key")
        checkpoint_ref = item.get("checkpoint_rel") or item.get("checkpoint")
        model_methods = item.get("methods") or list(methods)
        if not isinstance(label, str) or not label.strip():
            raise CampaignError("models[].label manquant.")
        if label in seen_labels:
            raise CampaignError(f"Label de modèle dupliqué : {label}.")
        seen_labels.add(label)
        if not isinstance(model_key, str) or not model_key.strip():
            raise CampaignError(f"models[{label}].model_key manquant.")
        if not isinstance(checkpoint_ref, str) or not checkpoint_ref.strip():
            raise CampaignError(f"models[{label}].checkpoint_rel manquant.")
        if not isinstance(model_methods, (list, tuple)) or not model_methods:
            raise CampaignError(f"models[{label}].methods doit être une liste non vide.")
        for method_name in model_methods:
            if method_name not in methods:
                raise CampaignError(
                    f"Méthode {method_name!r} du modèle {label} absente de methods."
                )
        checkpoint_path = Path(checkpoint_ref).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = checkpoints_root / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        exists = checkpoint_path.is_file()
        if require_files and not exists:
            raise CampaignError(f"Checkpoint introuvable : {checkpoint_path}")
        models.append(
            {
                "label": label,
                "model_key": model_key,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_exists": exists,
                "checkpoint_sha256": file_sha256(checkpoint_path) if exists else None,
                "methods": [str(method) for method in model_methods],
            }
        )

    stability_checks: list[dict[str, Any]] = []
    for item in config.get("stability_checks") or []:
        if not isinstance(item, Mapping):
            raise CampaignError("stability_checks[] doit être un mapping.")
        label = item.get("label")
        model_key = item.get("model_key")
        method_name = item.get("method")
        checkpoint_ref = item.get("checkpoint_rel") or item.get("checkpoint")
        if not label or not model_key or not method_name or not checkpoint_ref:
            raise CampaignError("stability_checks[] incomplet.")
        if method_name not in methods:
            raise CampaignError(f"Méthode de stabilité inconnue : {method_name}.")
        checkpoint_path = Path(str(checkpoint_ref)).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = checkpoints_root / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        exists = checkpoint_path.is_file()
        if require_files and not exists:
            raise CampaignError(f"Checkpoint de stabilité introuvable : {checkpoint_path}")
        stability_checks.append(
            {
                "label": str(label),
                "model_key": str(model_key),
                "method": str(method_name),
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_exists": exists,
                "checkpoint_sha256": file_sha256(checkpoint_path) if exists else None,
            }
        )

    device = config.get("device", "cpu")
    return {
        "campaign_id": campaign_id,
        "schema_version": config.get("schema_version"),
        "split_manifest_path": str(split_path),
        "split_manifest_hash": str(manifest["hash"]),
        "split_manifest_file_sha256": file_sha256(split_path),
        "data_dir": str(data_dir),
        "checkpoints_root": str(checkpoints_root),
        "output_dir": str(output_dir),
        "sample_size": int(sample_size),
        "seed": int(seed),
        "targets": targets,
        "methods": methods,
        "models": models,
        "stability_checks": stability_checks,
        "device": str(device),
        "timeout_seconds_per_method": int(config.get("timeout_seconds_per_method", 1800)),
        "window_size": int(config.get("window_size", WINDOW_SIZE_DEFAULT)),
    }


def _campaign_plan(resolved: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "dry_run": True,
        "campaign_id": resolved["campaign_id"],
        "schema_version": resolved["schema_version"],
        "split_manifest_path": resolved["split_manifest_path"],
        "split_manifest_hash": resolved["split_manifest_hash"],
        "split_manifest_file_sha256": resolved["split_manifest_file_sha256"],
        "data_dir": resolved["data_dir"],
        "checkpoints_root": resolved["checkpoints_root"],
        "output_dir": resolved["output_dir"],
        "sample_size": resolved["sample_size"],
        "seed": resolved["seed"],
        "targets": resolved["targets"],
        "methods": {
            method: {"supported": method in SUPPORTED_METHODS, "params": params}
            for method, params in resolved["methods"].items()
        },
        "models": [
            {
                "label": model["label"],
                "model_key": model["model_key"],
                "checkpoint_path": model["checkpoint_path"],
                "checkpoint_exists": model["checkpoint_exists"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "methods": model["methods"],
            }
            for model in resolved["models"]
        ],
        "stability_checks": resolved["stability_checks"],
        "device": resolved["device"],
        "window_size": resolved["window_size"],
        "test_batches_accessed": False,
        "historical_29_34_used_for_selection": False,
        "causal_claim": False,
    }


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            name: _version(name)
            for name in ("numpy", "torch", "captum", "shap", "matplotlib", "coenergy")
        },
    }


def _run_method(
    *,
    resolved: Mapping[str, Any],
    model: Mapping[str, Any],
    method: str,
    run_script: Path,
    configs_dir: Path,
    stores_dir: Path,
    output_dir: Path,
    run_id_suffix: str = "",
) -> dict[str, Any]:
    label = str(model["label"])
    run_id = f"{resolved['campaign_id']}__{label}__{method}{run_id_suffix}"
    params = dict(resolved["methods"][method])
    run_config: dict[str, Any] = {
        "run_id": run_id,
        "model_key": model["model_key"],
        "method": method,
        "baseline": "zeros",
        "params": params,
        "targets": list(resolved["targets"]),
        "sample_size": int(resolved["sample_size"]),
        "seed": int(resolved["seed"]),
        "split_manifest": str(resolved["split_manifest_path"]),
        "data_dir": str(resolved["data_dir"]),
        "checkpoint": str(model["checkpoint_path"]),
        "output_dir": str(stores_dir),
        "causal_claim": False,
        "permutation_batch_size": int(params.get("batch_size", 8)),
    }
    config_path = configs_dir / f"{run_id}.yaml"
    config_path.write_text(
        yaml.safe_dump(run_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    cmd = [
        sys.executable,
        str(run_script),
        "--config",
        str(config_path),
        "--execute",
        "--device",
        str(resolved["device"]),
    ]
    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    started_at = _now_utc()
    start = datetime.now(UTC).timestamp()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            text=True,
            capture_output=True,
            timeout=int(resolved["timeout_seconds_per_method"]),
            check=False,
        )
        returncode = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = 124
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        stderr = f"{stderr}\nTIMEOUT after {resolved['timeout_seconds_per_method']}s"
    elapsed = round(datetime.now(UTC).timestamp() - start, 3)
    finished_at = _now_utc()
    store_root = stores_dir / run_id
    summary: dict[str, Any] | None = None
    if returncode == 0:
        summary_path = store_root / "summary.json"
        if summary_path.is_file():
            try:
                candidate = json.loads(summary_path.read_text(encoding="utf-8"))
                if isinstance(candidate, dict):
                    summary = candidate
            except (OSError, json.JSONDecodeError):
                summary = None
    attempt = {
        "campaign_id": resolved["campaign_id"],
        "model_label": label,
        "model_key": model["model_key"],
        "method": method,
        "run_id": run_id,
        "run_kind": "stability" if run_id_suffix else "primary",
        "config_path": str(config_path),
        "config_sha256": file_sha256(config_path),
        "checkpoint_sha256": model["checkpoint_sha256"],
        "started_at": started_at,
        "finished_at": finished_at,
        "elapsed_seconds": elapsed,
        "returncode": returncode,
        "status": "SUCCEEDED" if returncode == 0 and summary is not None else "FAILED",
        "timed_out": timed_out,
        "store_root": str(store_root),
        "summary": summary,
        "error_tail": None
        if returncode == 0 and summary is not None
        else (stderr[-3000:] + "\n--- STDOUT ---\n" + stdout[-2000:]).strip(),
    }
    print(
        f"[explainability-campaign] {label} {method}{run_id_suffix or ''} "
        f"rc={returncode} status={attempt['status']} elapsed={elapsed}s",
        flush=True,
    )
    return attempt


def _load_arrays(
    store: ExplanationStore, *, targets: Sequence[str], sample_size: int
) -> dict[tuple[str, int], np.ndarray]:
    records = store.load_records()
    arrays: dict[tuple[str, int], np.ndarray] = {}
    for record in records:
        target = str(record["target"])
        sample_index = int(record["sample_index"])
        arrays[(target, sample_index)] = store.load_attribution(record)
    expected = {
        (target, sample_index)
        for target in targets
        for sample_index in range(sample_size)
    }
    missing = expected - set(arrays)
    if missing:
        raise CampaignError(
            f"Explications incomplètes dans {store.root} : {len(missing)} manquantes "
            f"(ex. {sorted(missing)[:3]})."
        )
    return arrays


def _distribution(values: np.ndarray) -> dict[str, float]:
    absolute = np.abs(values)
    return {
        "abs_mean": float(np.mean(absolute)),
        "abs_std": float(np.std(absolute)),
        "abs_p50": float(np.percentile(absolute, 50)),
        "abs_p90": float(np.percentile(absolute, 90)),
        "abs_p95": float(np.percentile(absolute, 95)),
        "abs_p99": float(np.percentile(absolute, 99)),
        "abs_max": float(np.max(absolute)),
        "signed_mean": float(np.mean(values)),
        "signed_sum": float(np.sum(values)),
    }


def _analyze_store(
    *,
    store_root: Path,
    model_label: str,
    model_key: str,
    method: str,
    targets: Sequence[str],
    sample_size: int,
    window_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    store = ExplanationStore(store_root.parent, run_id=store_root.name)
    records = store.load_records()
    arrays = _load_arrays(store, targets=targets, sample_size=sample_size)
    key_by_sample: dict[int, dict[str, int]] = {}
    for record in records:
        key_by_sample[int(record["sample_index"])] = {
            "batch_id": int(record["key"]["batch_id"]),
            "row": int(record["key"]["row"]),
        }
    target_summaries: dict[str, Any] = {}
    local_rows: list[dict[str, Any]] = []
    for target in targets:
        target_arrays = [arrays[(target, index)] for index in range(sample_size)]
        stacked = np.stack(target_arrays).astype(np.float64)
        if stacked.ndim != 3 or stacked.shape[1:] != (2, 240):
            raise CampaignError(f"Forme d'attributions inattendue : {stacked.shape}.")
        channel_rows = [aggregate_channel(item) for item in target_arrays]
        t_abs_mean = np.mean(np.abs(stacked[:, 0, :]), axis=1)
        u_abs_mean = np.mean(np.abs(stacked[:, 1, :]), axis=1)
        channel_t_abs = float(np.mean(t_abs_mean))
        channel_u_abs = float(np.mean(u_abs_mean))
        total_channel_abs = channel_t_abs + channel_u_abs
        windows_per_sample = [
            aggregate_windows(item, window_size=window_size) for item in target_arrays
        ]
        n_windows = len(windows_per_sample[0])
        windows: list[dict[str, float | int]] = []
        for window_index in range(n_windows):
            first = windows_per_sample[0][window_index]
            windows.append(
                {
                    "start": int(first["start"]),
                    "stop": int(first["stop"]),
                    "T_int_abs_mean": float(
                        np.mean(
                            [
                                item[window_index]["T_int_abs_mean"]
                                for item in windows_per_sample
                            ]
                        )
                    ),
                    "U_abs_mean": float(
                        np.mean(
                            [
                                item[window_index]["U_abs_mean"]
                                for item in windows_per_sample
                            ]
                        )
                    ),
                    "T_int_mean": float(
                        np.mean(
                            [item[window_index]["T_int_mean"] for item in windows_per_sample]
                        )
                    ),
                    "U_mean": float(
                        np.mean([item[window_index]["U_mean"] for item in windows_per_sample])
                    ),
                }
            )
        peak_t = max(windows, key=lambda item: float(item["T_int_abs_mean"]))
        peak_u = max(windows, key=lambda item: float(item["U_abs_mean"]))
        target_summaries[target] = {
            "n_samples": sample_size,
            "channel": {
                "T_int_abs_mean": channel_t_abs,
                "U_abs_mean": channel_u_abs,
                "T_int_abs_share": channel_t_abs / total_channel_abs if total_channel_abs else 0.0,
                "U_abs_share": channel_u_abs / total_channel_abs if total_channel_abs else 0.0,
                "T_int_sum_mean": float(np.mean([row["T_int_sum"] for row in channel_rows])),
                "U_sum_mean": float(np.mean([row["U_sum"] for row in channel_rows])),
                "T_int_abs_sum_mean": float(
                    np.mean([row["T_int_abs_sum"] for row in channel_rows])
                ),
                "U_abs_sum_mean": float(np.mean([row["U_abs_sum"] for row in channel_rows])),
            },
            "temporal_windows": windows,
            "peak_window": {
                "T_int": {"start": peak_t["start"], "stop": peak_t["stop"]},
                "U": {"start": peak_u["start"], "stop": peak_u["stop"]},
            },
            "distribution": _distribution(stacked.reshape(-1)),
        }
        for sample_index, attribution in enumerate(target_arrays):
            key = key_by_sample[sample_index]
            channel = aggregate_channel(attribution)
            local_rows.append(
                {
                    "model_label": model_label,
                    "model_key": model_key,
                    "method": method,
                    "target": target,
                    "sample_index": sample_index,
                    "batch_id": key["batch_id"],
                    "row": key["row"],
                    "T_int_sum": channel["T_int_sum"],
                    "U_sum": channel["U_sum"],
                    "T_int_abs_sum": channel["T_int_abs_sum"],
                    "U_abs_sum": channel["U_abs_sum"],
                    "T_int_abs_mean": float(np.mean(np.abs(attribution[0]))),
                    "U_abs_mean": float(np.mean(np.abs(attribution[1]))),
                    "max_abs": float(np.max(np.abs(attribution))),
                    "mean_abs": float(np.mean(np.abs(attribution))),
                }
            )
    detailed = {
        "model_label": model_label,
        "model_key": model_key,
        "method": method,
        "run_id": store_root.name,
        "n_samples": sample_size,
        "window_size": window_size,
        "targets": target_summaries,
        "hlc_note": (
            "HLC = HLC_mit + HLC_ext ; l'attribution HLC est dérivée et non indépendante."
        ),
        "causal_claim": False,
    }
    return detailed, local_rows


def _temporal_profile(detailed: Mapping[str, Any], target: str) -> np.ndarray:
    windows = detailed["targets"][target]["temporal_windows"]
    return np.array(
        [
            float(item["T_int_abs_mean"]) + float(item["U_abs_mean"])
            for item in windows
        ],
        dtype=np.float64,
    )


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _write_markdown_report(
    *,
    title: str,
    overview: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
    details: Mapping[str, Mapping[str, Any]],
    stability: Sequence[Mapping[str, Any]],
    path: Path,
    method_filter: Sequence[str] | None = None,
) -> None:
    lines = [f"# {title}", "", f"- Généré le : `{overview['generated_at']}`"]
    lines.append(f"- Campagne : `{overview['campaign_id']}`")
    lines.append(f"- Split : `{overview['split_manifest_path']}`")
    lines.append(f"- Hash manifeste : `{overview['split_manifest_hash']}`")
    lines.append(f"- Taille d'échantillon : `{overview['sample_size']}` — seed `{overview['seed']}`")
    lines.append(
        "- Restriction : batches 1–28 uniquement ; `test_batches_accessed=false` ; "
        "`historical_29_34_used_for_selection=false` ; aucune conclusion causale."
    )
    lines.append(
        "- Note HLC : `HLC = HLC_mit + HLC_ext`; l'attribution de HLC est dérivée, "
        "non indépendante."
    )
    lines.append("")
    lines.append("## Méthodes exécutées")
    lines.append("")
    lines.append("| Modèle | Clé | Méthode | Statut | Durée (s) | Run | Erreur (extrait) |")
    lines.append("|---|---|---|---:|---:|---|---|")
    for attempt in attempts:
        if method_filter is not None and attempt["method"] not in method_filter:
            continue
        error = (attempt.get("error_tail") or "").splitlines()
        error_preview = (error[0] if error else "")[:180].replace("|", "/")
        lines.append(
            f"| {attempt['model_label']} | `{attempt['model_key']}` | "
            f"`{attempt['method']}` | {attempt['status']} | "
            f"{attempt['elapsed_seconds']:.2f} | `{attempt['run_id']}` | {error_preview} |"
        )
    lines.append("")
    lines.append("## Synthèse par cible (moyenne des |attributions| par canal)")
    lines.append("")
    lines.append(
        "| Modèle | Méthode | Cible | |T_int| moyen | |U| moyen | Part T_int | Part U | "
        "Pic T_int (fenêtre) | Pic U (fenêtre) |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---|---|")
    if method_filter is None:
        visible_methods = None
    else:
        visible_methods = set(method_filter)
    for (model_label, method), detail in sorted(details.items()):
        if visible_methods is not None and method not in visible_methods:
            continue
        for target in overview["targets"]:
            info = detail["targets"][target]
            channel = info["channel"]
            peak = info["peak_window"]
            lines.append(
                f"| {model_label} | `{method}` | `{target}` | "
                f"{channel['T_int_abs_mean']:.6g} | {channel['U_abs_mean']:.6g} | "
                f"{channel['T_int_abs_share']:.4f} | {channel['U_abs_share']:.4f} | "
                f"{peak['T_int']['start']}–{peak['T_int']['stop']} | "
                f"{peak['U']['start']}–{peak['U']['stop']} |"
            )
    lines.append("")
    if stability:
        lines.append("## Stabilité (même configuration, seed identique)")
        lines.append("")
        lines.append("| Modèle | Méthode | Max diff absolue | Exactement identique | Cibles |")
        lines.append("|---|---|---:|---|---|")
        for item in stability:
            lines.append(
                f"| {item['model_label']} | `{item['method']}` | "
                f"{item.get('max_abs_diff')} | {item.get('exact_equal')} | "
                f"{len(item.get('per_target', {}))} |"
            )
        lines.append("")
    lines.append("## Limites")
    lines.append("")
    lines.append(
        "- Les méthodes Captum et SHAP mesurent des notions différentes de sensibilité ; "
        "leur comparaison est exploratoire et non causale."
    )
    lines.append(
        "- L'échantillon est volontairement réduit pour le budget Kaggle ; il ne représente "
        "pas une estimation de population."
    )
    lines.append(
        "- Les valeurs sont des sensibilités du modèle entraîné sur le split interne "
        "`internal_v001` (batches 1–28), pas des relations physiques causales."
    )
    if any(attempt["status"] == "FAILED" for attempt in attempts):
        failed = [
            f"{item['model_label']}/{item['method']}"
            for item in attempts
            if item["status"] == "FAILED"
        ]
        lines.append(f"- Échecs documentés sans valeurs synthétiques : {', '.join(failed)}.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plots(
    *,
    output_dir: Path,
    details: Mapping[str, Mapping[str, Any]],
    target_list: Sequence[str],
    model_keys: Sequence[tuple[str, str]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for model_label, _model_key in model_keys:
        available = [
            (method, detail)
            for (label, method), detail in sorted(details.items())
            if label == model_label
        ]
        if not available:
            continue
        for target in target_list:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
            ax_time, ax_channel = axes
            for method, detail in available:
                windows = detail["targets"][target]["temporal_windows"]
                starts = [float(item["start"]) for item in windows]
                total = [
                    float(item["T_int_abs_mean"]) + float(item["U_abs_mean"])
                    for item in windows
                ]
                ax_time.plot(starts, total, marker=".", label=method)
                channel = detail["targets"][target]["channel"]
                ax_channel.bar(
                    method,
                    channel["T_int_abs_mean"],
                    label=f"{method} T_int",
                )
                ax_channel.bar(
                    method,
                    channel["U_abs_mean"],
                    bottom=channel["T_int_abs_mean"],
                    label=f"{method} U",
                )
            ax_time.set_title(f"{model_label} — {target} : |attribution| par fenêtre")
            ax_time.set_xlabel("Début de fenêtre (pas de temps)")
            ax_time.set_ylabel("Sensibilité absolue moyenne (T_int + U)")
            ax_time.grid(True, alpha=0.3)
            ax_time.legend(fontsize=7)
            ax_channel.set_title(f"{model_label} — {target} : canaux T_int / U")
            ax_channel.set_ylabel("Sensibilité absolue moyenne")
            ax_channel.tick_params(axis="x", labelrotation=30)
            ax_channel.grid(True, axis="y", alpha=0.3)
            fig.suptitle(
                "Sensibilité du modèle (aucune conclusion causale) — split interne 1–28",
                fontsize=10,
            )
            fig.tight_layout()
            filename = f"{model_label}__{target}__temporal_channel.png"
            path = plots_dir / filename
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(str(path.relative_to(output_dir)))
        # Distribution pour HLC
        if "HLC" in target_list:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            for method, detail in available:
                distribution = detail["targets"]["HLC"]["distribution"]
                values = [
                    distribution["abs_p50"],
                    distribution["abs_p90"],
                    distribution["abs_p95"],
                    distribution["abs_p99"],
                    distribution["abs_max"],
                ]
                ax.plot(
                    ["p50", "p90", "p95", "p99", "max"],
                    values,
                    marker="o",
                    label=method,
                )
            ax.set_yscale("log")
            ax.set_title(f"{model_label} — HLC : quantiles de |attribution| par méthode")
            ax.set_ylabel("|attribution| (échelle log)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            filename = f"{model_label}__HLC__distribution.png"
            path = plots_dir / filename
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(str(path.relative_to(output_dir)))
    return written


def execute_campaign(resolved: Mapping[str, Any]) -> dict[str, Any]:
    output_dir = Path(resolved["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    configs_dir = output_dir / "configs"
    stores_dir = output_dir / "stores"
    reports_dir = output_dir / "reports"
    method_dir = reports_dir / "method_summaries"
    for directory in (configs_dir, stores_dir, reports_dir, method_dir):
        directory.mkdir(parents=True, exist_ok=True)
    run_script = PROJECT_ROOT / "scripts" / "run_explainability.py"
    if not run_script.is_file():
        raise CampaignError(f"Script d'explicabilité introuvable : {run_script}")

    attempts: list[dict[str, Any]] = []
    for model in resolved["models"]:
        for method in model["methods"]:
            attempts.append(
                _run_method(
                    resolved=resolved,
                    model=model,
                    method=method,
                    run_script=run_script,
                    configs_dir=configs_dir,
                    stores_dir=stores_dir,
                    output_dir=output_dir,
                )
            )

    stability_attempts: list[dict[str, Any]] = []
    for check in resolved["stability_checks"]:
        check_dict = dict(check)
        check_dict.setdefault("methods", [check["method"]])
        stability_attempts.append(
            _run_method(
                resolved=resolved,
                model=check_dict,
                method=str(check["method"]),
                run_script=run_script,
                configs_dir=configs_dir,
                stores_dir=stores_dir,
                output_dir=output_dir,
                run_id_suffix="__stability",
            )
        )

    details: dict[tuple[str, str], dict[str, Any]] = {}
    local_rows: list[dict[str, Any]] = []
    successful_attempts = [
        attempt
        for attempt in attempts
        if attempt["status"] == "SUCCEEDED" and Path(attempt["store_root"]).is_dir()
    ]
    for attempt in successful_attempts:
        label = str(attempt["model_label"])
        method = str(attempt["method"])
        detailed, rows = _analyze_store(
            store_root=Path(attempt["store_root"]),
            model_label=label,
            model_key=str(attempt["model_key"]),
            method=method,
            targets=resolved["targets"],
            sample_size=int(resolved["sample_size"]),
            window_size=int(resolved["window_size"]),
        )
        details[(label, method)] = detailed
        local_rows.extend(rows)
        summary_path = method_dir / f"{label}__{method}.json"
        summary_path.write_text(
            json.dumps(detailed, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        attempt["summary_path"] = str(summary_path.relative_to(output_dir))

    # Corrélations exploratoires des profils temporels entre méthodes.
    method_comparison: dict[str, Any] = {}
    labels = sorted({label for label, _ in details})
    for label in labels:
        model_methods = sorted(
            method for (model_label, method) in details if model_label == label
        )
        per_target: dict[str, Any] = {}
        for target in resolved["targets"]:
            profiles = {
                method: _temporal_profile(details[(label, method)], target)
                for method in model_methods
            }
            matrix: dict[str, dict[str, float]] = {}
            for method_a in model_methods:
                matrix[method_a] = {
                    method_b: _cosine_similarity(
                        profiles[method_a], profiles[method_b]
                    )
                    for method_b in model_methods
                }
            per_target[target] = {"cosine_similarity": matrix}
        method_comparison[label] = per_target

    stability_results: list[dict[str, Any]] = []
    for check, stability_attempt in zip(
        resolved["stability_checks"], stability_attempts, strict=True
    ):
        primary_label = str(check["label"])
        method = str(check["method"])
        primary = details.get((primary_label, method))
        if primary is None or stability_attempt["status"] != "SUCCEEDED":
            stability_results.append(
                {
                    "model_label": primary_label,
                    "method": method,
                    "compared": False,
                    "reason": "run principal ou run de stabilité indisponible",
                    "stability_status": stability_attempt["status"],
                }
            )
            continue
        stability_store_root = Path(stability_attempt["store_root"])
        stability_detail, _rows = _analyze_store(
            store_root=stability_store_root,
            model_label=primary_label,
            model_key=str(stability_attempt["model_key"]),
            method=method,
            targets=resolved["targets"],
            sample_size=int(resolved["sample_size"]),
            window_size=int(resolved["window_size"]),
        )
        primary_store = ExplanationStore(stores_dir, run_id=primary["run_id"])
        stability_store = ExplanationStore(stores_dir, run_id=stability_store_root.name)
        primary_arrays = _load_arrays(
            primary_store,
            targets=resolved["targets"],
            sample_size=int(resolved["sample_size"]),
        )
        stability_arrays = _load_arrays(
            stability_store,
            targets=resolved["targets"],
            sample_size=int(resolved["sample_size"]),
        )
        per_target: dict[str, Any] = {}
        global_max = 0.0
        exact_equal = True
        for target in resolved["targets"]:
            diffs = []
            target_exact = True
            for sample_index in range(int(resolved["sample_size"])):
                left = primary_arrays[(target, sample_index)]
                right = stability_arrays[(target, sample_index)]
                diff = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
                diffs.append(diff)
                if not np.array_equal(left, right):
                    target_exact = False
            target_max = max(diffs) if diffs else 0.0
            global_max = max(global_max, target_max)
            exact_equal = exact_equal and target_exact
            per_target[target] = {
                "max_abs_diff": target_max,
                "mean_abs_diff": float(np.mean(diffs)) if diffs else 0.0,
                "exact_equal": target_exact,
            }
        stability_results.append(
            {
                "model_label": primary_label,
                "method": method,
                "compared": True,
                "run_id_primary": primary["run_id"],
                "run_id_stability": stability_attempt["run_id"],
                "max_abs_diff": global_max,
                "exact_equal": exact_equal,
                "per_target": per_target,
                "stability_detail_summary_present": bool(stability_detail),
            }
        )

    if local_rows:
        csv_path = reports_dir / "attribution_summary.csv"
        fieldnames = list(local_rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(local_rows)
    else:
        csv_path = None

    plots = _write_plots(
        output_dir=output_dir,
        details=details,
        target_list=resolved["targets"],
        model_keys=[(model["label"], model["model_key"]) for model in resolved["models"]],
    )

    generated_at = _now_utc()
    overview = {
        "schema_version": "coenergy_explainability_campaign_report_v1",
        "campaign_id": resolved["campaign_id"],
        "generated_at": generated_at,
        "split_manifest_path": resolved["split_manifest_path"],
        "split_manifest_hash": resolved["split_manifest_hash"],
        "split_manifest_file_sha256": resolved["split_manifest_file_sha256"],
        "data_dir": resolved["data_dir"],
        "sample_size": resolved["sample_size"],
        "seed": resolved["seed"],
        "targets": resolved["targets"],
        "window_size": resolved["window_size"],
        "device": resolved["device"],
        "environment": _environment(),
        "models": [
            {
                "label": model["label"],
                "model_key": model["model_key"],
                "checkpoint_path": model["checkpoint_path"],
                "checkpoint_sha256": model["checkpoint_sha256"],
                "methods_attempted": model["methods"],
            }
            for model in resolved["models"]
        ],
        "methods_config": resolved["methods"],
        "attempts": attempts,
        "stability_attempts": stability_attempts,
        "n_attempts": len(attempts),
        "n_succeeded": len(successful_attempts),
        "n_failed": len([item for item in attempts if item["status"] == "FAILED"]),
        "stability": stability_results,
        "method_comparison_exploratory": method_comparison,
        "artifacts": {
            "attribution_summary_csv": (
                str(csv_path.relative_to(output_dir)) if csv_path is not None else None
            ),
            "plots": plots,
        },
        "constraints": {
            "test_batches_accessed": False,
            "historical_29_34_used_for_selection": False,
            "causal_claim": False,
            "batches_allowed": "1–28 uniquement",
            "hlc_note": (
                "HLC = HLC_mit + HLC_ext ; l'attribution HLC est dérivée et non indépendante."
            ),
        },
    }
    report_json = reports_dir / "campaign_report.json"
    report_json.write_text(
        json.dumps(overview, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown_report(
        title="Rapport de campagne d'explicabilité réelle Captum/SHAP",
        overview=overview,
        attempts=attempts,
        details=details,
        stability=stability_results,
        path=reports_dir / "campaign_report.md",
    )

    captum_details = {
        key: value for key, value in details.items() if key[1] in CAPTUM_METHODS
    }
    shap_details = {key: value for key, value in details.items() if key[1] in SHAP_METHODS}
    for prefix, title, method_list, detail_subset in (
        (
            "captum",
            "Rapport Captum réel — sensibilités des modèles",
            CAPTUM_METHODS,
            captum_details,
        ),
        ("shap", "Rapport SHAP réel — sensibilités des modèles", SHAP_METHODS, shap_details),
    ):
        sub_report = {
            **{key: overview[key] for key in (
                "schema_version",
                "campaign_id",
                "generated_at",
                "split_manifest_path",
                "split_manifest_hash",
                "split_manifest_file_sha256",
                "sample_size",
                "seed",
                "targets",
                "window_size",
                "device",
                "environment",
                "constraints",
            )},
            "families": {
                "captum_methods": list(CAPTUM_METHODS),
                "shap_methods": list(SHAP_METHODS),
            },
            "attempts": [
                attempt
                for attempt in attempts
                if (prefix == "captum" and attempt["method"] in CAPTUM_METHODS)
                or (prefix == "shap" and attempt["method"] in SHAP_METHODS)
            ],
            "n_methods_succeeded": len(
                {
                    method
                    for (_label, method) in detail_subset
                }
            ),
            "n_model_methods_succeeded": len(detail_subset),
            "summary_by_model_method": {
                f"{label}__{method}": {
                    "model_label": label,
                    "method": method,
                    "targets": detail["targets"],
                }
                for (label, method), detail in sorted(detail_subset.items())
            },
            "method_comparison_exploratory": method_comparison,
            "stability": stability_results,
            "artifacts": overview["artifacts"],
        }
        (reports_dir / f"{prefix}_report.json").write_text(
            json.dumps(sub_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _write_markdown_report(
            title=title,
            overview=overview,
            attempts=attempts,
            details=detail_subset,
            stability=stability_results,
            path=reports_dir / f"{prefix}_report.md",
            method_filter=method_list,
        )

    report_files = [
        "reports/campaign_report.md",
        "reports/captum_report.json",
        "reports/captum_report.md",
        "reports/shap_report.json",
        "reports/shap_report.md",
    ]
    if csv_path is not None:
        report_files.append(str(csv_path.relative_to(output_dir)))
    for relative in report_files:
        path = output_dir / relative
        if path.is_file():
            overview.setdefault("report_hashes", {})[relative] = {
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
    # Un JSON ne peut contenir son propre SHA-256 : le hash du rapport maître
    # est calculé et journalisé après écriture, jamais auto-référencé.
    report_json.write_text(
        json.dumps(overview, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_json_sha256 = file_sha256(report_json)
    print(
        "EXPLAINABILITY_CAMPAIGN_DONE "
        f"succeeded={overview['n_succeeded']} failed={overview['n_failed']} "
        f"report={report_json} sha256={report_json_sha256}",
        flush=True,
    )
    return overview


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        raise SystemExit("--dry-run et --execute sont mutuellement exclusifs.")
    config = _load_yaml(args.config)
    if args.device is not None:
        config["device"] = args.device
    execute = bool(args.execute)
    try:
        resolved = _validate_campaign(
            config,
            data_dir_override=args.data_dir,
            checkpoints_root_override=args.checkpoints_root,
            output_dir_override=args.output_dir,
            require_files=execute,
        )
    except CampaignError as exc:
        print(f"ERREUR_CAMPAGNE: {exc}", file=sys.stderr)
        return 2
    if not execute:
        plan = _campaign_plan(resolved)
        print(json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True))
        return 0
    try:
        overview = execute_campaign(resolved)
    except (CampaignError, OSError, ValueError) as exc:
        print(f"ERREUR_EXECUTION_CAMPAGNE: {exc}", file=sys.stderr)
        return 2
    return 0 if overview["n_succeeded"] > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
