#!/usr/bin/env python
"""CLI commune d'explicabilité Captum/SHAP (P2/P5/P8).

Modes :
- ``--dry-run`` (ou champ ``dry_run: true``) : valide la requête et le plan
  d'échantillonnage sans charger checkpoint ni batch, sans rien écrire ;
- exécution : charge le checkpoint, échantillonne uniquement la validation
  interne 1–28 du manifeste, calcule les attributions pour les six cibles avec
  reprise JSONL/NPZ.

Aucun batch 29–34 ou 35–40 n'est accepté dans l'échantillon. Aucune conclusion
causale n'est produite : les attributions sont des sensibilités du modèle.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
import yaml

from coenergy.data.internal_splits import (
    normalization_binding_hash,
    validate_internal_split,
)
from coenergy.data.schema import TARGET_LABELS
from coenergy.data.series_dataset import SeriesSimulationDataset
from coenergy.explainability import (
    ExplanationContractError,
    ExplanationRequest,
    ExplanationStore,
    build_context,
    compute_input_gradients,
    sample_internal_validation,
)
from coenergy.explainability.campaign import validate_protocol
from coenergy.explainability.captum_adapter import explain_captum
from coenergy.explainability.contracts import CAPTUM_METHODS, SHAP_METHODS
from coenergy.explainability.shap_adapter import explain_shap
from coenergy.training.checkpoint import load_checkpoint
from coenergy.utils.environment import collect_environment


class ExplainabilityRunError(RuntimeError):
    """Configuration ou exécution d'explication invalide."""


def load_config(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ExplainabilityRunError(f"Configuration introuvable : {source}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ExplainabilityRunError("La configuration doit être un mapping YAML/JSON.")
    return dict(payload)


def _resolve(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _versions() -> dict[str, str]:
    import importlib.metadata

    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for package in ("torch", "numpy", "coenergy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def build_request(
    config: Mapping[str, Any],
    *,
    sample_keys: Sequence[Mapping[str, int]],
    split_manifest: Mapping[str, Any],
) -> ExplanationRequest:
    targets = tuple(config.get("targets") or TARGET_LABELS)
    request = ExplanationRequest(
        run_id=str(config.get("run_id") or ""),
        model_key=str(config.get("model_key") or ""),
        method=str(config.get("method") or "input_gradients"),
        baseline=str(config.get("baseline") or "zeros"),
        params=dict(config.get("params") or {}),
        targets=targets,  # type: ignore[arg-type]
        seed=int(config.get("seed", 42)),
        split_manifest_hash=str(split_manifest["hash"]),
        dataset_fingerprint=(
            str(split_manifest.get("dataset_fingerprint"))
            if split_manifest.get("dataset_fingerprint")
            else None
        ),
        normalization_hash=(
            str(split_manifest.get("normalization_hash"))
            if split_manifest.get("normalization_hash")
            else None
        ),
        git_commit=str(config["git_commit"]) if config.get("git_commit") else None,
        sample_keys=[dict(item) for item in sample_keys],
        sample_size=len(sample_keys),
        split_version=str(split_manifest["split_version"]),
        versions={**_versions(), **(dict(config.get("versions") or {}))},
    )
    request.validate()
    return request


def prepare_plan(config: Mapping[str, Any]) -> dict[str, Any]:
    protocol_info: dict[str, Any] | None = None
    if config.get("protocol") is not None:
        from coenergy.explainability.campaign import protocol_fingerprint

        normalized = validate_protocol(config["protocol"])
        protocol_info = {
            "normalized": normalized,
            "fingerprint": protocol_fingerprint(config["protocol"]),
        }
    manifest_path = _resolve(config.get("split_manifest"))
    if manifest_path is None or not manifest_path.is_file():
        raise ExplainabilityRunError("split_manifest requis et doit exister.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    sample_size = int(config.get("sample_size", 200))
    if config.get("sample_keys"):
        keys = [dict(item) for item in config["sample_keys"]]
        if len(keys) != sample_size:
            raise ExplanationContractError("sample_keys et sample_size incohérents.")
        # Validation des clés via le contrat (refuse 29–34 et 35–40).
        request = build_request(config, sample_keys=keys, split_manifest=manifest)
        plan = {
            "strategy": "explicit_keys",
            "keys": request.sample_keys,
            "sample_size": sample_size,
            "available_rows": None,
            "split_manifest_hash": manifest["hash"],
        }
    else:
        data_dir = _resolve(config.get("data_dir"))
        if manifest["strategy"] == "solicitation_regime" and data_dir is None:
            raise ExplainabilityRunError(
                "solicitation_regime exige data_dir pour reconstruire la sélection."
            )
        sampling = sample_internal_validation(
            manifest,
            data_dir,
            sample_size=sample_size,
            seed=int(config.get("seed", 42)),
        )
        request = build_request(config, sample_keys=sampling.keys, split_manifest=manifest)
        plan = {
            "strategy": manifest["strategy"],
            "keys": request.sample_keys,
            "sample_size": sampling.sample_size,
            "available_rows": sampling.available_rows,
            "split_manifest_hash": sampling.split_manifest_hash,
        }
    return {
        "request": request.as_dict(),
        "plan": plan,
        "protocol": protocol_info,
        "split_manifest": {
            "hash": manifest["hash"],
            "split_version": manifest["split_version"],
            "strategy": manifest["strategy"],
        },
    }


def _key_order(
    batch_ids: Sequence[int], selection: Mapping[int, Sequence[int]]
) -> dict[tuple[int, int], int]:
    index: dict[tuple[int, int], int] = {}
    offset = 0
    for batch_id in sorted(batch_ids):
        rows = sorted(int(row) for row in selection.get(batch_id, []))
        for position, row in enumerate(rows):
            index[(int(batch_id), row)] = offset + position
        offset += len(rows)
    return index


def execute_plan(
    config: Mapping[str, Any],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    manifest_path = _resolve(config.get("split_manifest"))
    assert manifest_path is not None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_internal_split(manifest)
    data_dir = _resolve(config.get("data_dir"))
    if data_dir is None:
        raise ExplainabilityRunError("data_dir requis pour l'exécution.")
    sampling = sample_internal_validation(
        manifest,
        data_dir,
        sample_size=int(config.get("sample_size", 200)),
        seed=int(config.get("seed", 42)),
    )
    request = build_request(config, sample_keys=sampling.keys, split_manifest=manifest)
    checkpoint_path = _resolve(config.get("checkpoint"))
    if checkpoint_path is None or not checkpoint_path.is_file():
        raise ExplainabilityRunError("checkpoint requis et doit exister.")

    payload = load_checkpoint(checkpoint_path, map_location="cpu")
    normalization = payload.get("normalization") if isinstance(payload, dict) else None
    if not isinstance(normalization, dict):
        norm_path = _resolve(config.get("normalization"))
        if norm_path is None or not norm_path.is_file():
            raise ExplainabilityRunError("Normalisation introuvable (checkpoint ou config).")
        normalization = json.loads(norm_path.read_text(encoding="utf-8"))
    normalization_meta = normalization.get("metadata", {})
    if (
        manifest.get("normalization_hash")
        and normalization_meta.get("split_manifest_hash")
        and normalization_meta.get("split_manifest_hash")
        != normalization_binding_hash(manifest)
    ):
        raise ExplainabilityRunError(
            "Le normalizer n'a pas été ajusté avec le manifeste de split fourni."
        )

    context = build_context(
        request,
        checkpoint_path=checkpoint_path,
        device=device,
        config=dict(config),
        normalization=normalization,
        layout=config.get("layout"),
    )
    output_dir = _resolve(config.get("output_dir"))
    if output_dir is None:
        raise ExplainabilityRunError("output_dir requis pour l'exécution.")
    store = ExplanationStore(output_dir, run_id=request.run_id)
    store.initialize(
        {
            **context.metadata(),
            "environment": collect_environment(),
            "storage": "jsonl+npz_v1",
        }
    )

    # Index déterministe des clés demandées dans le dataset filtré.
    selection: dict[int, list[int]] = {}
    for key in request.sample_keys or []:
        selection.setdefault(int(key["batch_id"]), []).append(int(key["row"]))
    for batch_id, rows in list(selection.items()):
        selection[batch_id] = sorted(set(rows))
    batch_ids = sorted(selection)
    dataset = SeriesSimulationDataset(
        data_dir,
        batch_ids,
        normalization,
        seed=request.seed,
        row_selection=selection,
    )
    index_by_key = _key_order(batch_ids, selection)
    completed = store.completed_keys()
    options = dict(config.get("params") or {})
    baseline = request.baseline
    computed = 0
    resumed = 0

    def _compute_series(series: torch.Tensor, target: str) -> torch.Tensor:
        if request.method == "input_gradients":
            return compute_input_gradients(
                context.model,
                series,
                target,
                layout=context.layout,
                device=device,
            )
        if request.method in CAPTUM_METHODS:
            return explain_captum(
                context.model,
                series,
                target=target,
                method=request.method,
                layout=context.layout,
                baseline=baseline,
                params=options,
                device=device,
            )
        if request.method in SHAP_METHODS:
            background = config.get("background_series")
            background_tensor = (
                torch.as_tensor(background, dtype=torch.float32)
                if background is not None
                else None
            )
            return explain_shap(
                context.model,
                series,
                target=target,
                method=request.method,
                layout=context.layout,
                background=background_tensor,
                params=options,
                device=device,
            )
        raise ExplainabilityRunError(f"Méthode non prise en charge : {request.method}")

    sample_keys = list(request.sample_keys or [])
    if request.method == "permutation":
        # FeaturePermutation est une méthode intra-batch : les échantillons
        # sont expliqués par lots déterministes (jamais un batch de taille 1).
        raw_batch_size = config.get("permutation_batch_size", options.get("batch_size", 8))
        if (
            not isinstance(raw_batch_size, int)
            or isinstance(raw_batch_size, bool)
            or raw_batch_size < 2
        ):
            raise ExplainabilityRunError("permutation_batch_size doit être un entier >= 2.")
        if len(sample_keys) < 2:
            raise ExplainabilityRunError(
                "La méthode permutation exige au moins deux échantillons dans le plan."
            )
        chunks = [
            list(range(start, min(start + raw_batch_size, len(sample_keys))))
            for start in range(0, len(sample_keys), raw_batch_size)
        ]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        for chunk in chunks:
            for target in request.targets:
                markers = [(index, target, request.method) for index in chunk]
                if all(marker in completed for marker in markers):
                    resumed += len(markers)
                    continue
                series = torch.stack(
                    [
                        dataset[
                            index_by_key[
                                (
                                    int(sample_keys[index]["batch_id"]),
                                    int(sample_keys[index]["row"]),
                                )
                            ]
                        ]["series"]
                        for index in chunk
                    ]
                ).to(dtype=torch.float32, device=device)
                attribution = _compute_series(series, target)
                values_batch = attribution.detach().cpu().numpy()
                if values_batch.ndim != 3 or values_batch.shape[0] != len(chunk):
                    raise ExplainabilityRunError(
                        f"Attribution de forme inattendue {values_batch.shape} pour {target}."
                    )
                for position, sample_index in enumerate(chunk):
                    marker = (sample_index, target, request.method)
                    if marker in completed:
                        resumed += 1
                        continue
                    key = sample_keys[sample_index]
                    store.append_sample(
                        sample_index=sample_index,
                        key={"batch_id": int(key["batch_id"]), "row": int(key["row"])},
                        target=target,
                        method=request.method,
                        attribution=values_batch[position],
                        extra={
                            "layout": context.layout,
                            "baseline": baseline,
                            "permutation_batch_size": len(chunk),
                        },
                    )
                    computed += 1
    else:
        for sample_index, key in enumerate(sample_keys):
            dataset_index = index_by_key[(int(key["batch_id"]), int(key["row"]))]
            for target in request.targets:
                marker = (sample_index, target, request.method)
                if marker in completed:
                    resumed += 1
                    continue
                series = dataset[dataset_index]["series"].unsqueeze(0).to(
                    dtype=torch.float32, device=device
                )
                attribution = _compute_series(series, target)
                values = attribution.detach().cpu().numpy()
                if values.ndim != 3 or values.shape[0] != 1:
                    raise ExplainabilityRunError(
                        f"Attribution de forme inattendue {values.shape} pour {target}."
                    )
                store.append_sample(
                    sample_index=sample_index,
                    key={"batch_id": int(key["batch_id"]), "row": int(key["row"])},
                    target=target,
                    method=request.method,
                    attribution=values[0],
                    extra={"layout": context.layout, "baseline": baseline},
                )
                computed += 1
    expected = [
        (index, target, request.method)
        for index in range(len(request.sample_keys or []))
        for target in request.targets
    ]
    store.assert_complete(expected)
    summary = {
        "run_id": request.run_id,
        "model_key": request.model_key,
        "method": request.method,
        "targets": list(request.targets),
        "sample_size": len(request.sample_keys or []),
        "computed": computed,
        "resumed": resumed,
        "layout": context.layout,
        "checkpoint_sha256": context.checkpoint_sha256,
        "split_manifest_hash": manifest["hash"],
        "output_dir": str(store.root),
        "causal_claim": False,
        "hlc_note": "HLC est dérivée de Hb[:,0]+Hb[:,1] ; son attribution n'est pas indépendante.",
    }
    (store.root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="Plan seulement, aucune écriture (défaut)."
    )
    parser.add_argument("--execute", action="store_true", help="Exécute réellement la campagne.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if args.dry_run and args.execute:
        raise SystemExit("--dry-run et --execute sont mutuellement exclusifs.")
    config = load_config(args.config)
    dry_run = not args.execute
    if dry_run:
        plan = prepare_plan(config)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    summary = execute_plan(config, device=args.device or str(config.get("device", "cpu")))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
