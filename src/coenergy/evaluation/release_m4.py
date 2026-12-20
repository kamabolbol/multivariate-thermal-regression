"""Gel, vérification et inférence du candidat M4 CNN1D-GRU.

Ce module centralise la logique métier de la release M4 :

- vérification des artefacts historiques (checkpoint, prédictions, normalizer,
  configuration, manifestes, split) à partir de hashes SHA-256 de référence ;
- construction du bundle d'inférence reproductible (modèle chargé, normalizer
  train-only gelé, ordre exact des cibles, contrats physiques) ;
- inférence physique sur séries brutes ``(N, 2, 240)`` sans entraînement ni
  recalibrage ;
- recalcul des métriques internes depuis les prédictions archivées ;
- smoke test sur données autorisées (artefacts internes 1–28 et tenseur
  synthétique déterministe), sans jamais accéder aux batches 35–40 ;
- plan d'évaluation préspécifié pour le test indépendant (six cibles,
  métriques globales/par batch, contrôles physiques, Mission 2 A–J).

Aucune fonction n'accède aux batches 35–40, ne modifie les artefacts
historiques ni le verrou ``configs/final_protocol.lock.json``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from coenergy.data.schema import INPUT_LABELS, OUTPUT_SLICES, TARGET_LABELS, TARGET_UNITS, T
from coenergy.data.series_normalization import normalization_hash
from coenergy.evaluation.final_test_guard import FinalTestAccessError, verify_p13_prerequisites
from coenergy.evaluation.metrics import evaluate_all
from coenergy.models.base import validate_model_output
from coenergy.models.factory import build_model
from coenergy.training.checkpoint import load_checkpoint

M4_RUN_ID = "381c3194a2ab4888a0fabe1de1938e45"
M4_MODEL_ID = "M4"
M4_MODEL_NAME = "M4_CNNGru"
M4_MODEL_KEY = "cnn_gru"
M4_SEED = 42
M4_CHECKPOINT_SHA256 = "0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72"
M4_PREDICTIONS_SHA256 = "72c73add27e020b9c03070ccc4f361b5b204b90f5034cb051f6aa6bdb65ff37b"
M4_NORMALIZATION_HASH = "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28"
M4_SPLIT_FILE_SHA256 = "f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6"
M4_SPLIT_MANIFEST_HASH = "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5"
M4_DATASET_FINGERPRINT = "577b8fa13e9610a11b148447fb1e9eb4f85746ba21dde7daaea374ff0941c917"
M4_LOCK_SHA256 = "7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d"
M4_LOCK_RELATIVE_PATH = Path("configs/final_protocol.lock.json")
M4_RELEASE_ID = "coenergy_m4_release_v001"
M4_RELEASE_OUTPUT_DIR = Path("reports/final_test") / M4_RELEASE_ID
M4_RUN_RELATIVE_DIR = (
    Path("reports/kaggle/raw/p16_m4_cnngru_v1/output/coenergy_runs/reports") / M4_RUN_ID
)
M4_PREDICTION_COLUMNS = ("batch_id", "row") + tuple(
    f"{kind}_{target}"
    for target in TARGET_LABELS
    for kind in ("true", "pred")
)
M4_PREDICTION_METRICS = ("mae", "rmse", "r2", "nmse", "bias")

#: Définition du candidat tel qu'énoncé dans le protocole de release M4.
#: Elle est conservée pour l'audit explicite de l'écart avec l'artefact réel.
PROMPT_CANDIDATE_DEFINITION: dict[str, Any] = {
    "model": M4_MODEL_NAME,
    "run_id": M4_RUN_ID,
    "features": "features_30_v002",
    "input_dim": 30,
    "outputs": ["HLC", "Hb_ext", "Hb_mit", "tau_b", "tau_n", "tau_inf"],
    "architecture": "CNN1D-GRU",
}

#: Définition réelle vérifiée dans les artefacts M4 archivés.
ACTUAL_M4_DEFINITION: dict[str, Any] = {
    "model": M4_MODEL_NAME,
    "run_id": M4_RUN_ID,
    "input_layout": "NCT",
    "input_channels": ["T_int", "U"],
    "input_shape": [2, 240],
    "normalization": "series_standard_v001 (train-only, batches 1–28)",
    "outputs_contract_order": list(TARGET_LABELS),
    "architecture": {
        "encoder": "Conv1d(2,32,k=5,p=2) + BatchNorm1d(32) + ReLU",
        "gru": "GRU(input=32, hidden=64, num_layers=1, batch_first=True)",
        "heads": "Linear(64->2) Hb + Linear(64->3) CDT, softplus",
        "hlc_reconstruction": "HLC = HLC_mit + HLC_ext",
        "parameters": 19557,
    },
}


class ReleaseM4Error(ValueError):
    """Échec de vérification ou d'inférence gelée M4."""


def sha256_file(path: str | Path) -> str:
    """Calcule le SHA-256 hexadécimal d'un fichier par blocs de 1 MiB."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ReleaseM4Error(f"Artefact JSON manquant : {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseM4Error(f"Artefact JSON illisible ({path}) : {exc}") from exc
    if not isinstance(payload, dict):
        raise ReleaseM4Error(f"Objet JSON attendu dans {path}.")
    return payload


def run_dir(project_root: str | Path) -> Path:
    """Retourne le répertoire d'artefacts archivés du run M4."""

    return Path(project_root) / M4_RUN_RELATIVE_DIR


def candidate_definition_conflicts() -> list[dict[str, Any]]:
    """Liste les écarts entre la définition du protocole et l'artefact M4 réel.

    Le candidat réel M4 est un modèle de séries brutes ``(2, 240)``. Le
    protocole de release mentionne ``features_30_v002`` (30 features) et un
    ordre de sorties différent. Ces écarts sont bloquants pour l'ouverture du
    test et ne doivent jamais être masqués.
    """

    return [
        {
            "code": "CANDIDATE_INPUT_MISMATCH",
            "prompt": "features_30_v002, dimension d'entrée 30",
            "actual": "séries brutes T_int/U (NCT, 2 x 240), normalisation train-only",
            "blocking": True,
        },
        {
            "code": "CANDIDATE_OUTPUT_ORDER_MISMATCH",
            "prompt": ["HLC", "Hb_ext", "Hb_mit", "tau_b", "tau_n", "tau_inf"],
            "actual": list(TARGET_LABELS),
            "blocking": True,
        },
    ]


def verify_m4_artifacts(project_root: str | Path, *, recompute_metrics: bool = False) -> dict[str, Any]:
    """Vérifie les artefacts M4 gelés et retourne un rapport structuré.

    Aucune écriture n'est effectuée. Si ``recompute_metrics`` est vrai, les
    métriques internes sont recalculées depuis ``validation_predictions.csv``
    avec :func:`coenergy.evaluation.metrics.evaluate_all`.
    """

    root = Path(project_root)
    directory = run_dir(root)
    checks: dict[str, bool] = {}

    def mark(name: str, condition: bool) -> None:
        checks[name] = bool(condition)

    checkpoint_path = directory / "best_model.pt"
    predictions_path = directory / "validation_predictions.csv"
    normalization_path = directory / "normalization.json"
    config_path = directory / "config.yaml"
    summary_path = directory / "evaluation_summary.json"
    metrics_path = directory / "metrics.json"
    manifest_path = directory / "artifact_manifest.json"
    split_copy_path = directory / "split_manifest.json"

    mark("run_dir_exists", directory.is_dir())
    mark("checkpoint_exists", checkpoint_path.is_file())
    mark("predictions_exists", predictions_path.is_file())
    mark("normalization_exists", normalization_path.is_file())
    mark("config_exists", config_path.is_file())
    mark("evaluation_summary_exists", summary_path.is_file())
    mark("metrics_exists", metrics_path.is_file())
    mark("artifact_manifest_exists", manifest_path.is_file())
    mark("split_copy_exists", split_copy_path.is_file())
    if not all(checks.values()):
        return {
            "overall_status": "FAIL",
            "run_id": M4_RUN_ID,
            "checks": checks,
            "failures": [name for name, ok in checks.items() if not ok],
            "details": {},
        }

    import yaml

    checkpoint_sha = sha256_file(checkpoint_path)
    predictions_sha = sha256_file(predictions_path)
    split_copy_sha = sha256_file(split_copy_path)
    lock_path = root / M4_LOCK_RELATIVE_PATH
    lock_sha = sha256_file(lock_path) if lock_path.is_file() else None
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    evaluation_summary = _load_json(summary_path)
    metrics = _load_json(metrics_path)
    artifact_manifest = _load_json(manifest_path)
    normalization = _load_json(normalization_path)
    split_manifest = _load_json(split_copy_path)

    mark("checkpoint_sha256", checkpoint_sha == M4_CHECKPOINT_SHA256)
    mark("predictions_sha256", predictions_sha == M4_PREDICTIONS_SHA256)
    mark("split_file_sha256", split_copy_sha == M4_SPLIT_FILE_SHA256)
    mark("lock_sha256_unchanged", lock_sha == M4_LOCK_SHA256)
    computed_norm_hash = normalization_hash(normalization)
    mark("normalization_internal_hash", computed_norm_hash == M4_NORMALIZATION_HASH)
    mark(
        "normalization_train_only",
        normalization.get("metadata", {}).get("fit_on") == "train_only"
        and normalization.get("metadata", {}).get("batch_ids") == list(range(1, 29))
        and normalization.get("metadata", {}).get("n_rows_fit") == 1_260_000,
    )
    mark(
        "normalization_split_binding",
        normalization.get("metadata", {}).get("split_manifest_hash")
        == "36c8e01dcfca90c4b116b4ba8a4c9e75e4939d9d0ebea635ad22f0568057e87e",
    )
    mark(
        "normalization_dataset_fingerprint",
        normalization.get("metadata", {}).get("dataset_fingerprint") == M4_DATASET_FINGERPRINT,
    )
    mark(
        "normalization_inputs",
        list(normalization.get("inputs", {}).keys()) == list(INPUT_LABELS)
        and normalization.get("metadata", {}).get("input_channels") == list(INPUT_LABELS)
        and normalization.get("metadata", {}).get("sequence_length") == T,
    )
    mark(
        "normalization_targets_order",
        set(normalization.get("targets", {}).keys()) == set(TARGET_LABELS),
    )

    model = config.get("model", {})
    architecture = model.get("architecture", {})
    encoder = architecture.get("encoder", {})
    mark("config_model_identity", model.get("id") == M4_MODEL_ID and model.get("key") == M4_MODEL_KEY)
    mark(
        "config_architecture",
        architecture.get("input_layout") == "NCT"
        and architecture.get("input_channels") == 2
        and architecture.get("sequence_length") == 240
        and encoder.get("conv_channels") == [32]
        and encoder.get("kernels") == [5]
        and encoder.get("paddings") == [2]
        and encoder.get("pool_sizes") == [1]
        and encoder.get("global_pooling_before_gru") is False
        and architecture.get("hidden_size") == 64
        and architecture.get("num_layers") == 1
        and architecture.get("hb_dim") == 2
        and architecture.get("cdt_dim") == 3
        and architecture.get("hlc_reconstruction") == "HLC = HLC_mit + HLC_ext",
    )
    mark(
        "config_split_binding",
        config.get("data", {}).get("split_manifest_hash") == M4_SPLIT_MANIFEST_HASH
        and config.get("data", {}).get("test_batches_used") is False
        and config.get("training", {}).get("seed") == M4_SEED
        and config.get("test_batches_used") is False,
    )
    mark(
        "config_normalization",
        config.get("normalization", {}).get("fit_on") == "train_only"
        and config.get("normalization", {}).get("hash") == M4_NORMALIZATION_HASH,
    )
    mark(
        "artifact_manifest_identity",
        artifact_manifest.get("run_id") == M4_RUN_ID
        and artifact_manifest.get("contract_model_id") == M4_MODEL_ID
        and artifact_manifest.get("model_key") == M4_MODEL_KEY
        and artifact_manifest.get("seed") == M4_SEED
        and artifact_manifest.get("training_completed") is True
        and artifact_manifest.get("test_used") is False
        and artifact_manifest.get("verification_status") == "VERIFIED"
        and artifact_manifest.get("split_hash") == M4_SPLIT_MANIFEST_HASH
        and artifact_manifest.get("normalization_hash") == M4_NORMALIZATION_HASH,
    )
    manifest_artifacts = {
        item.get("path"): item for item in artifact_manifest.get("artifacts", [])
    }
    mark(
        "artifact_manifest_checkpoint_hash",
        manifest_artifacts.get("best_model.pt", {}).get("sha256") == M4_CHECKPOINT_SHA256,
    )
    mark(
        "artifact_manifest_predictions_hash",
        manifest_artifacts.get("validation_predictions.csv", {}).get("sha256")
        == M4_PREDICTIONS_SHA256,
    )
    mark(
        "evaluation_summary_identity",
        evaluation_summary.get("model_id") == M4_MODEL_ID
        and evaluation_summary.get("model_key") == M4_MODEL_KEY
        and evaluation_summary.get("split_version") == "internal_v001"
        and evaluation_summary.get("split_manifest_hash") == M4_SPLIT_MANIFEST_HASH
        and evaluation_summary.get("normalization_hash") == M4_NORMALIZATION_HASH
        and evaluation_summary.get("normalization_fit_on") == "train_only"
        and evaluation_summary.get("test_used") is False
        and evaluation_summary.get("historical_29_34_used_for_selection") is False
        and evaluation_summary.get("n_rows") == 140_000
        and evaluation_summary.get("n_metrics") == 66
        and evaluation_summary.get("evaluation_ok") is True
        and evaluation_summary.get("checkpoint_sha256") == M4_CHECKPOINT_SHA256,
    )
    mark(
        "split_manifest_identity",
        split_manifest.get("split_version") == "internal_v001"
        and split_manifest.get("hash") == M4_SPLIT_MANIFEST_HASH
        and split_manifest.get("source_batches") == list(range(1, 29))
        and split_manifest.get("n_train_rows") == 1_260_000
        and split_manifest.get("n_val_rows") == 140_000
        and split_manifest.get("test_batches_accessed") is False,
    )
    mark(
        "metrics_internal_values",
        abs(float(metrics.get("mae_HLC", float("nan"))) - 20.868941047286988) < 1e-9
        and abs(float(metrics.get("r2_HLC", float("nan"))) - 0.6318887754648865) < 1e-9
        and all(float(metrics.get(f"pct_positive_{target}", 0.0)) == 100.0 for target in TARGET_LABELS)
        and float(metrics.get("hlc_residual_max_abs", 1.0)) <= 1e-3,
    )

    recomputation: dict[str, Any] | None = None
    if recompute_metrics:
        recomputation = recompute_metrics_from_predictions(predictions_path)
        expected_metrics = {
            f"{metric}_{target}": evaluation_summary["per_target"][target][metric]
            for target in TARGET_LABELS
            for metric in ("mae", "rmse", "r2", "cv_rmse", "nmbe", "bias", "residual_std")
        }
        observed_metrics = recomputation["metrics"]
        max_delta = max(
            abs(float(observed_metrics[key]) - float(value))
            for key, value in expected_metrics.items()
        )
        mark("metrics_recomputed_match", max_delta < 1e-6)
        checks_extra = recomputation["physical_checks"]
        mark(
            "predictions_physical_checks",
            checks_extra["positivity_ok"]
            and checks_extra["hlc_identity_max_abs"] <= 1e-3
            and checks_extra["rows"] == 140_000
            and checks_extra["batches"] == list(range(1, 29))
            and checks_extra["duplicates"] == 0
            and checks_extra["non_finite"] == 0,
        )
        recomputation["max_abs_metric_delta"] = max_delta

    failures = [name for name, ok in checks.items() if not ok]
    report: dict[str, Any] = {
        "overall_status": "PASS" if not failures else "FAIL",
        "run_id": M4_RUN_ID,
        "model_id": M4_MODEL_ID,
        "model_name": M4_MODEL_NAME,
        "checks": checks,
        "failures": failures,
        "hashes": {
            "checkpoint_sha256": checkpoint_sha,
            "predictions_sha256": predictions_sha,
            "split_file_sha256": split_copy_sha,
            "lock_sha256": lock_sha,
            "normalization_internal_hash": computed_norm_hash,
        },
        "metrics_internal": evaluation_summary.get("per_target", {}),
        "extra_metrics_internal": evaluation_summary.get("extra_metrics", {}),
        "definition_conflicts": candidate_definition_conflicts(),
        "actual_definition": ACTUAL_M4_DEFINITION,
        "prompt_definition": PROMPT_CANDIDATE_DEFINITION,
    }
    if recomputation is not None:
        report["recomputation"] = recomputation
    return report


def recompute_metrics_from_predictions(predictions_csv: str | Path) -> dict[str, Any]:
    """Recalcule les métriques et contrôles physiques depuis un CSV interne.

    Le CSV doit exposer les colonnes ``batch_id,row,true_*,pred_*`` pour les six
    cibles. Les lignes hors batches 1–28 sont refusées avant tout calcul.
    """

    import pandas as pd

    path = Path(predictions_csv)
    frame = pd.read_csv(path)
    expected_columns = list(M4_PREDICTION_COLUMNS)
    if list(frame.columns) != expected_columns:
        raise ReleaseM4Error(
            f"Colonnes de prédictions inattendues : {list(frame.columns)}."
        )
    batches = sorted(int(value) for value in frame["batch_id"].unique())
    if batches != list(range(1, 29)):
        raise ReleaseM4Error(
            f"Les prédictions internes doivent couvrir uniquement les batches 1–28 ; reçu {batches}."
        )
    truths = {target: frame[f"true_{target}"].to_numpy(dtype=np.float64) for target in TARGET_LABELS}
    predictions = {
        target: frame[f"pred_{target}"].to_numpy(dtype=np.float64) for target in TARGET_LABELS
    }
    metrics = evaluate_all(truths, predictions)
    for target in TARGET_LABELS:
        residual = predictions[target] - truths[target]
        metrics[f"median_abs_error_{target}"] = float(np.median(np.abs(residual)))
        metrics[f"corr_{target}"] = float(
            np.corrcoef(truths[target], predictions[target])[0, 1]
        )
        metrics[f"std_ratio_{target}"] = float(
            np.std(predictions[target]) / np.std(truths[target])
        )
    hlc_identity = np.abs(
        frame["pred_HLC"].to_numpy(dtype=np.float64)
        - (
            frame["pred_HLC_mit"].to_numpy(dtype=np.float64)
            + frame["pred_HLC_ext"].to_numpy(dtype=np.float64)
        )
    )
    true_hlc_identity = np.abs(
        frame["true_HLC"].to_numpy(dtype=np.float64)
        - (
            frame["true_HLC_mit"].to_numpy(dtype=np.float64)
            + frame["true_HLC_ext"].to_numpy(dtype=np.float64)
        )
    )
    positivity = {
        target: float((predictions[target] > 0).mean() * 100.0) for target in TARGET_LABELS
    }
    non_finite = int(
        sum((~np.isfinite(values)).sum() for values in [*truths.values(), *predictions.values()])
    )
    physical_checks = {
        "rows": len(frame),
        "batches": batches,
        "duplicates": int(frame.duplicated(subset=["batch_id", "row"]).sum()),
        "non_finite": non_finite,
        "positivity_fraction_pct": positivity,
        "positivity_ok": all(value == 100.0 for value in positivity.values()),
        "hlc_identity_max_abs": float(hlc_identity.max()),
        "true_hlc_identity_max_abs": float(true_hlc_identity.max()),
        "hlc_identity_ok": bool(hlc_identity.max() <= 1e-3),
    }
    return {
        "source": str(path),
        "metrics": metrics,
        "physical_checks": physical_checks,
    }


def load_m4_inference_bundle(project_root: str | Path, *, device: str = "cpu") -> dict[str, Any]:
    """Charge le checkpoint M4 gelé et le normalizer train-only pour inférence.

    Le chargement vérifie les hashes du checkpoint et du normalizer avant de
    construire le modèle. Aucune mise à jour de poids, aucun entraînement et
    aucune écriture ne sont effectués. L'état du modèle est ``eval()``.
    """

    root = Path(project_root)
    directory = run_dir(root)
    checkpoint_path = directory / "best_model.pt"
    normalization_path = directory / "normalization.json"
    config_path = directory / "config.yaml"
    if not checkpoint_path.is_file() or not normalization_path.is_file() or not config_path.is_file():
        raise ReleaseM4Error(f"Artefacts M4 incomplets dans {directory}.")
    if sha256_file(checkpoint_path) != M4_CHECKPOINT_SHA256:
        raise ReleaseM4Error("SHA-256 du checkpoint M4 non conforme.")
    normalization = _load_json(normalization_path)
    if normalization_hash(normalization) != M4_NORMALIZATION_HASH:
        raise ReleaseM4Error("Hash du normalizer M4 non conforme.")
    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    targets = normalization["targets"]
    model_config = checkpoint.get("model_config") or config["model"]["architecture"]
    encoder = model_config["encoder"]
    kwargs = {
        "input_channels": int(model_config["input_channels"]),
        "sequence_length": int(model_config["sequence_length"]),
        "conv_channels": list(encoder["conv_channels"]),
        "kernels": list(encoder["kernels"]),
        "paddings": list(encoder["paddings"]),
        "pool_sizes": list(encoder["pool_sizes"]),
        "activation": str(encoder["activation"]),
        "dropout": float(model_config.get("dropout", 0.0)),
        "hidden_size": int(model_config["hidden_size"]),
        "num_layers": int(model_config["num_layers"]),
        "hb_dim": int(model_config["hb_dim"]),
        "cdt_dim": int(model_config["cdt_dim"]),
        "hb_means": (float(targets["HLC_mit"]["mean"]), float(targets["HLC_ext"]["mean"])),
        "cdt_means": (
            float(targets["tau_b"]["mean"]),
            float(targets["tau_n"]["mean"]),
            float(targets["tau_inf"]["mean"]),
        ),
    }
    model = build_model(M4_MODEL_KEY, device=device, validate=True, **kwargs)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise ReleaseM4Error(f"Chargement des poids M4 impossible : {exc}") from exc
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return {
        "model": model,
        "device": torch.device(device),
        "normalization": normalization,
        "config": config,
        "checkpoint_metadata": {
            "epoch": checkpoint.get("epoch"),
            "seed": checkpoint.get("seed"),
            "git_commit": checkpoint.get("git_commit"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "sha256": M4_CHECKPOINT_SHA256,
        },
        "target_labels": list(TARGET_LABELS),
        "input_labels": list(INPUT_LABELS),
        "sequence_length": T,
    }


@torch.no_grad()
def predict_series_physical(
    bundle: Mapping[str, Any],
    series: torch.Tensor | np.ndarray,
) -> dict[str, np.ndarray]:
    """Prédit les six cibles physiques depuis des séries brutes ``(N, 2, 240)``.

    Les séries sont normalisées avec le normalizer train-only gelé. La sortie
    respecte l'ordre canonique ``TARGET_LABELS``, la positivité et l'identité
    ``HLC = HLC_mit + HLC_ext``.
    """

    tensor = torch.as_tensor(series, dtype=torch.float32)
    if tensor.ndim != 3 or tensor.shape[1] != 2 or tensor.shape[2] != T:
        raise ReleaseM4Error(
            f"Séries attendues (N, 2, {T}) ; reçu {tuple(tensor.shape)}."
        )
    if not torch.isfinite(tensor).all():
        raise ReleaseM4Error("Les séries d'entrée contiennent des valeurs non finies.")
    normalization = bundle["normalization"]
    input_stats = normalization["inputs"]
    means = torch.tensor(
        [float(input_stats[label]["mean"]) for label in INPUT_LABELS],
        dtype=torch.float32,
    ).view(1, -1, 1)
    scales = torch.tensor(
        [float(input_stats[label]["std"]) for label in INPUT_LABELS],
        dtype=torch.float32,
    ).view(1, -1, 1)
    device = torch.device(bundle["device"])
    normalized = ((tensor - means) / scales).to(device)
    model = bundle["model"]
    model.eval()
    outputs = model(normalized)
    validate_model_output(outputs, batch_size=int(normalized.shape[0]))
    predictions: dict[str, np.ndarray] = {}
    for target in TARGET_LABELS:
        source, column = OUTPUT_SLICES[target]
        values = outputs[source]
        selected = values.squeeze(1) if column is None else values[:, column]
        predictions[target] = selected.detach().cpu().numpy().astype(np.float64)
    return predictions


def predefined_evaluation_plan() -> dict[str, Any]:
    """Décrit le plan d'évaluation final préspécifié avant toute ouverture.

    Le plan fixe les cibles, métriques, scopes, contrôles physiques et analyses
    Mission 2 A–J. Aucun réentraînement, recalibrage ou choix post-test n'est
    autorisé.
    """

    return {
        "release_id": M4_RELEASE_ID,
        "candidate_run_id": M4_RUN_ID,
        "checkpoint_sha256": M4_CHECKPOINT_SHA256,
        "targets_order": list(TARGET_LABELS),
        "target_units": dict(TARGET_UNITS),
        "test_batches": [35, 36, 37, 38, 39, 40],
        "expected_rows_under_verification": 300_000,
        "metrics": [
            "mae",
            "rmse",
            "r2",
            "bias",
            "nmbe",
            "median_abs_error",
            "p90_abs_error",
            "p95_abs_error",
            "p99_abs_error",
            "max_abs_error",
            "pearson_true_pred",
            "std_ratio_pred_true",
        ],
        "scopes": ["global", "per_target", "per_batch", "per_batch_per_target"],
        "physical_checks": [
            "positivity_all_targets",
            "hlc_identity_HLC_eq_HLC_mit_plus_HLC_ext",
            "finite_values",
            "row_coverage_and_unique_batch_row_keys",
            "batch_coverage_35_40",
        ],
        "mission2": {
            "analyses": list("ABCDEFGHIJ"),
            "module": "coenergy.evaluation.mission2_complete",
            "descriptive_only": True,
            "causal_claim": False,
            "multiple_testing_correction": "benjamini_hochberg",
            "reuse_internal_definitions": True,
        },
        "forbidden": [
            "retraining",
            "recalibration",
            "hyperparameter_tuning",
            "post_test_model_selection",
            "merging_internal_and_final_rows_for_single_metric",
        ],
        "outputs_expected": {
            "release_artifacts_dir": str(M4_RELEASE_OUTPUT_DIR),
            "mission2_dir": "reports/final_test/mission2_m4_v001",
            "report": "docs/reports/release/final_test_report_m4.md",
        },
    }


def run_m4_smoke_test(
    project_root: str | Path,
    *,
    sample_size: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Smoke test reproductible M4 sur ressources autorisées uniquement.

    Contrôles : vérification complète des artefacts (avec recalcul des
    métriques), chargement strict du checkpoint, inférence déterministe sur un
    tenseur synthétique ``(sample_size, 2, 240)``, contrats physiques et refus
    du garde P14 pour les batches 35–40. Aucun batch réel n'est ouvert.
    """

    root = Path(project_root)
    verification = verify_m4_artifacts(root, recompute_metrics=True)
    checks: dict[str, bool] = {
        "artifacts_verified": verification["overall_status"] == "PASS",
    }
    lock_path = root / M4_LOCK_RELATIVE_PATH
    prereq = verify_p13_prerequisites(lock_path)
    checks["p14_guard_blocks_test"] = (
        prereq["test_access_authorized"] is False
        and prereq["access_implemented"] is True
        and prereq["authorization_required"] is True
        and str(prereq["p14_status"]).startswith("authorized_access")
    )
    guard_blocked = False
    try:
        from coenergy.evaluation.final_test_guard import require_test_access

        require_test_access(lock_path=lock_path, target_batch_ids=[35])
    except FinalTestAccessError:
        guard_blocked = True
    checks["require_test_access_refuses_batch_35"] = guard_blocked

    bundle = load_m4_inference_bundle(root, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    synthetic = torch.randn(sample_size, 2, T, generator=generator, dtype=torch.float32)
    first = predict_series_physical(bundle, synthetic)
    second = predict_series_physical(bundle, synthetic)
    checks["deterministic_inference"] = all(
        np.array_equal(first[target], second[target]) for target in TARGET_LABELS
    )
    checks["all_targets_present"] = list(first.keys()) == list(TARGET_LABELS)
    checks["finite_predictions"] = all(
        np.isfinite(first[target]).all() for target in TARGET_LABELS
    )
    checks["positive_predictions"] = all(
        float(first[target].min()) >= 0.0 for target in TARGET_LABELS
    )
    hlc_identity = float(
        np.max(np.abs(first["HLC"] - (first["HLC_mit"] + first["HLC_ext"])))
    )
    checks["hlc_identity"] = hlc_identity <= 1e-3
    checks["shapes"] = all(first[target].shape == (sample_size,) for target in TARGET_LABELS)
    failed = [name for name, ok in checks.items() if not ok]
    return {
        "schema_version": "coenergy_m4_smoke_test_v1",
        "status": "PASS" if not failed else "FAIL",
        "scope": "Artefacts internes M4 (validation 1–28) + tenseur synthétique ; aucun batch 35–40.",
        "checks": checks,
        "failures": failed,
        "sample_size": sample_size,
        "seed": seed,
        "synthetic_input": {"shape": [sample_size, 2, T], "source": "torch.randn déterministe"},
        "hlc_identity_max_abs": hlc_identity,
        "prediction_minima": {target: float(first[target].min()) for target in TARGET_LABELS},
        "artifacts": {
            "run_id": M4_RUN_ID,
            "checkpoint_sha256": M4_CHECKPOINT_SHA256,
            "predictions_sha256": M4_PREDICTIONS_SHA256,
            "normalization_hash": M4_NORMALIZATION_HASH,
            "artifact_verification_status": verification["overall_status"],
            "metrics_recomputation_max_abs_delta": verification.get("recomputation", {}).get(
                "max_abs_metric_delta"
            ),
        },
        "p14": prereq,
    }


__all__ = [
    "ACTUAL_M4_DEFINITION",
    "M4_CHECKPOINT_SHA256",
    "M4_DATASET_FINGERPRINT",
    "M4_LOCK_RELATIVE_PATH",
    "M4_LOCK_SHA256",
    "M4_MODEL_ID",
    "M4_MODEL_KEY",
    "M4_MODEL_NAME",
    "M4_NORMALIZATION_HASH",
    "M4_PREDICTIONS_SHA256",
    "M4_RELEASE_ID",
    "M4_RELEASE_OUTPUT_DIR",
    "M4_RUN_ID",
    "M4_RUN_RELATIVE_DIR",
    "M4_SEED",
    "M4_SPLIT_FILE_SHA256",
    "M4_SPLIT_MANIFEST_HASH",
    "PROMPT_CANDIDATE_DEFINITION",
    "ReleaseM4Error",
    "candidate_definition_conflicts",
    "load_m4_inference_bundle",
    "predefined_evaluation_plan",
    "predict_series_physical",
    "recompute_metrics_from_predictions",
    "run_dir",
    "run_m4_smoke_test",
    "sha256_file",
    "verify_m4_artifacts",
]
