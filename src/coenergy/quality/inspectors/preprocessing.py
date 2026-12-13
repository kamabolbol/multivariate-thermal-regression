"""Inspecteur de preprocessing et de provenance du scaler."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from coenergy.data.dataset import read_partition
from coenergy.data.normalization import (
    DEFAULT_SCALER_PATH,
    SCALER_VERSION,
    load_scaler,
    save_scaler,
    transform_frame,
)
from coenergy.data.paths import FEATURE_ROOT as DEFAULT_FEATURE_ROOT
from coenergy.data.paths import partition_path
from coenergy.data.schema import (
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
)
from coenergy.data.splits import DEFAULT_SPLIT_PATH, load_split_manifest, validate_split_manifest
from coenergy.features.schema import FEATURE_NAMES, FEATURE_VERSION
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport


class PreprocessingInspector(QualityInspector):
    """Valide le scaler, sa provenance train-only et la couche normalisee."""

    domain = Domain.PREPROCESSING

    def inspect(
        self,
        root: str | Path = DEFAULT_FEATURE_ROOT,
        *,
        batch_ids: Sequence[int] | None = None,
        scaler_path: str | Path = DEFAULT_SCALER_PATH,
        split_path: str | Path = DEFAULT_SPLIT_PATH,
        expected_rows: int = N_PER_BATCH,
        sample_rows: int = 20_000,
        model_metadata: dict | str | Path | None = None,
        verify_transformation: bool = True,
    ) -> InspectionReport:
        timer = Timer()
        root = Path(root)
        requested = list(batch_ids or (TRAIN_BATCHES + VAL_BATCHES))
        test_ids = [batch_id for batch_id in requested if batch_id in TEST_BATCHES]
        authorized = [batch_id for batch_id in requested if batch_id not in TEST_BATCHES]
        results = []

        if test_ids:
            results.append(
                self.fail(
                    "PP-009",
                    observed={"requested_test_batches": test_ids},
                    message="Le preprocessing du jeu de test est interdit pendant le developpement.",
                    affected={"batches": test_ids},
                )
            )

        try:
            scaler, meta = load_scaler(scaler_path)
            results.append(
                self.pass_(
                    "PP-001",
                    observed={"path": str(scaler_path), "type": type(scaler).__name__},
                    message="Scaler charge.",
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                self.fail(
                    "PP-001",
                    observed={"path": str(scaler_path), "error": f"{type(exc).__name__}: {exc}"},
                    message="Scaler absent ou illisible.",
                    action="Regenerer le scaler sur le train avant tout entrainement.",
                )
            )
            results.extend(self._missing_scaler_results())
            return self._report(results, authorized, timer, None)

        columns = [str(column) for column in meta.get("columns", [])]
        columns_ok = columns == list(FEATURE_NAMES)
        results.append(
            self.pass_(
                "PP-002",
                observed={"columns": len(columns), "expected": len(FEATURE_NAMES)},
                message="Colonnes du scaler conformes.",
            )
            if columns_ok
            else self.fail(
                "PP-002",
                observed={"columns": columns, "expected": list(FEATURE_NAMES)},
                message="Colonnes, ordre ou nombre de features non conformes.",
                action="Ne pas entrainer avec ce scaler.",
            )
        )

        mean = np.asarray(getattr(scaler, "mean_", []), dtype=float)
        scale = np.asarray(getattr(scaler, "scale_", []), dtype=float)
        var = np.asarray(getattr(scaler, "var_", []), dtype=float)
        parameters_ok = (
            mean.shape == scale.shape == var.shape == (FEATURE_NAMES.__len__(),)
            and np.isfinite(mean).all()
            and np.isfinite(scale).all()
            and np.isfinite(var).all()
            and (scale > self.config.threshold("scaler_scale_min")).all()
            and (var >= 0).all()
        )
        results.append(
            self.pass_(
                "PP-003",
                observed={
                    "mean_abs_max": float(np.abs(mean).max()) if mean.size else None,
                    "scale_min": float(scale.min()) if scale.size else None,
                    "var_min": float(var.min()) if var.size else None,
                },
                message="Parametres ajustes finis et positifs.",
            )
            if parameters_ok
            else self.fail(
                "PP-003",
                observed={
                    "mean_shape": list(mean.shape),
                    "scale_shape": list(scale.shape),
                    "var_shape": list(var.shape),
                    "finite": bool(np.isfinite(mean).all() and np.isfinite(scale).all()),
                    "scale_min": float(scale.min()) if scale.size else None,
                },
                message="Parametres du scaler invalides.",
            )
        )

        train_ids = [int(value) for value in meta.get("train_batch_ids", [])]
        provenance_ok = train_ids == TRAIN_BATCHES and not (
            set(train_ids) & set(VAL_BATCHES) or set(train_ids) & set(TEST_BATCHES)
        )
        results.append(
            self.pass_(
                "PP-004",
                observed={"train_batch_ids": train_ids, "n_train": len(train_ids)},
                message="Scaler ajuste sur le train uniquement.",
            )
            if provenance_ok
            else self.fail(
                "PP-004",
                observed={
                    "train_batch_ids": train_ids,
                    "expected": TRAIN_BATCHES,
                    "val_overlap": sorted(set(train_ids) & set(VAL_BATCHES)),
                    "test_overlap": sorted(set(train_ids) & set(TEST_BATCHES)),
                },
                message="Provenance du scaler invalide : fuite de validation ou de test.",
                action="Bloquer l'entrainement et regenerer le scaler.",
            )
        )

        n_rows_fit = int(meta.get("n_rows_fit", 0))
        n_samples_seen = int(meta.get("n_samples_seen", 0))
        dataset_hash = meta.get("dataset_hash") or meta.get("dataset_manifest_sha256")
        volume_ok = n_rows_fit == len(train_ids) * expected_rows == n_samples_seen
        if not volume_ok:
            results.append(
                self.fail(
                    "PP-005",
                    observed={
                        "n_rows_fit": n_rows_fit,
                        "n_samples_seen": n_samples_seen,
                        "expected": len(train_ids) * expected_rows,
                    },
                    message="Volume d'ajustement incoherent avec le train.",
                )
            )
        elif not dataset_hash:
            results.append(
                self.warn(
                    "PP-005",
                    observed={"n_rows_fit": n_rows_fit, "dataset_hash": None},
                    message="Volume coherent, mais aucun hash de dataset n'est trace dans le scaler.",
                    action="Ajouter le hash du manifeste au scaler lors d'une prochaine regeneration.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "PP-005",
                    observed={"n_rows_fit": n_rows_fit, "dataset_hash": dataset_hash},
                    message="Volume et hash d'ajustement traces.",
                )
            )

        results.append(self._roundtrip(scaler, meta, scaler_path))
        results.extend(
            self._transformation_results(
                root,
                authorized,
                scaler,
                columns,
                expected_rows=expected_rows,
                sample_rows=sample_rows,
                enabled=verify_transformation,
            )
        )
        results.append(self._split_result(split_path, train_ids, authorized))
        results.append(self._model_compatibility(model_metadata))

        return self._report(results, authorized, timer, meta)

    def _roundtrip(self, scaler, meta, scaler_path):
        try:
            with tempfile.TemporaryDirectory(prefix="cqaf_scaler_") as directory:
                destination = Path(directory) / "scaler.json"
                save_scaler(scaler, meta, destination)
                reloaded, _ = load_scaler(destination)
                same = all(
                    np.allclose(
                        np.asarray(getattr(scaler, attribute), dtype=float),
                        np.asarray(getattr(reloaded, attribute), dtype=float),
                        rtol=0,
                        atol=self.config.threshold("scaler_mean_tolerance"),
                    )
                    for attribute in ("mean_", "scale_", "var_")
                )
            return (
                self.pass_(
                    "PP-006", observed={"path": str(scaler_path)}, message="Round-trip stable."
                )
                if same
                else self.fail("PP-006", message="Le round-trip du scaler modifie les parametres.")
            )
        except Exception as exc:  # noqa: BLE001
            return self.fail(
                "PP-006",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Round-trip du scaler impossible.",
            )

    def _transformation_results(
        self,
        root,
        authorized,
        scaler,
        columns,
        *,
        expected_rows,
        sample_rows,
        enabled,
    ):
        if not enabled:
            return [
                self.not_applicable(
                    "PP-007", message="Verification de transformation non demandee."
                ),
                self.not_applicable("PP-008", message="Verification des cibles non demandee."),
            ]
        if not authorized:
            return [
                self.skip("PP-007", message="Aucun batch autorise."),
                self.skip("PP-008", message="Aucun batch autorise."),
            ]
        transform_problems: dict[int, dict[str, float]] = {}
        target_problems: dict[int, list[str]] = {}
        checked = 0
        for batch_id in authorized:
            raw_path = partition_path(root, batch_id, layer="raw")
            normalized_path = partition_path(root, batch_id, layer="normalized")
            if not raw_path.is_file() or not normalized_path.is_file():
                continue
            raw = read_partition(root, batch_id, layer="raw")
            normalized = read_partition(root, batch_id, layer="normalized")
            if len(raw) != len(normalized):
                transform_problems[batch_id] = {
                    "rows_raw": len(raw),
                    "rows_normalized": len(normalized),
                }
                continue
            if sample_rows and len(raw) > sample_rows:
                indices = np.linspace(0, len(raw) - 1, sample_rows).astype(np.int64)
                raw_sample = raw.iloc[indices].reset_index(drop=True)
                normalized_sample = normalized.iloc[indices].reset_index(drop=True)
            else:
                raw_sample = raw
                normalized_sample = normalized
            transformed = transform_frame(raw_sample, scaler, columns)
            expected = normalized_sample[columns].to_numpy(dtype=np.float64)
            observed = transformed[columns].to_numpy(dtype=np.float64)
            difference = float(np.max(np.abs(expected - observed))) if expected.size else 0.0
            transform_problems[batch_id] = {"max_abs_diff": difference}
            for target in TARGET_LABELS:
                if not np.array_equal(
                    raw_sample[target].to_numpy(),
                    normalized_sample[target].to_numpy(),
                    equal_nan=True,
                ):
                    target_problems.setdefault(batch_id, []).append(target)
            checked += 1
            del raw, normalized, raw_sample, normalized_sample, transformed

        tolerance = self.config.threshold("transform_atol")
        worst = max(
            (item.get("max_abs_diff", 0.0) for item in transform_problems.values()), default=0.0
        )
        if checked == 0:
            transform_result = self.skip("PP-007", message="Aucune paire raw/normalized lisible.")
            target_result = self.skip("PP-008", message="Aucune paire raw/normalized lisible.")
        elif worst > tolerance:
            transform_result = self.fail(
                "PP-007",
                observed={
                    "max_abs_diff": worst,
                    "tolerance": tolerance,
                    "per_batch": transform_problems,
                },
                message="La transformation recalculee diverge du Parquet normalise.",
                affected={"batches": sorted(transform_problems)},
            )
            target_result = (
                self.fail(
                    "PP-008",
                    observed=target_problems,
                    message="Les cibles ont ete modifiees par la normalisation.",
                    affected={"batches": sorted(target_problems)},
                )
                if target_problems
                else self.pass_("PP-008", observed={"batches": checked})
            )
        elif target_problems:
            transform_result = self.pass_(
                "PP-007",
                observed={"max_abs_diff": worst, "tolerance": tolerance},
                message="Transformation reproductible.",
            )
            target_result = self.fail(
                "PP-008",
                observed=target_problems,
                message="Les cibles ont ete modifiees par la normalisation.",
                affected={"batches": sorted(target_problems)},
            )
        else:
            transform_result = self.pass_(
                "PP-007",
                observed={"max_abs_diff": worst, "tolerance": tolerance},
                message="Transformation reproductible.",
            )
            target_result = self.pass_(
                "PP-008", observed={"batches": checked}, message="Cibles inchangees."
            )
        return [transform_result, target_result]

    def _split_result(self, split_path, train_ids, authorized):
        try:
            manifest = load_split_manifest(split_path)
        except Exception as exc:  # noqa: BLE001
            return self.fail(
                "PP-009",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Manifeste de split absent ou invalide.",
            )
        problems = validate_split_manifest(manifest)
        test_overlap = sorted(set(train_ids) & set(TEST_BATCHES))
        if problems or test_overlap:
            return self.fail(
                "PP-009",
                observed={"problems": problems, "test_overlap": test_overlap},
                message="Separation des splits invalide.",
                affected={"batches": test_overlap},
            )
        return self.pass_(
            "PP-009",
            observed={
                "train": len(manifest["train"]["batch_ids"]),
                "validation": len(manifest["validation"]["batch_ids"]),
            },
            message="Splits separes et test verrouille.",
        )

    def _model_compatibility(self, model_metadata):
        if model_metadata is None:
            return self.not_applicable(
                "PP-010",
                message="Aucun metadonnee modele fournie ; compatibilite M0/M1 non verifiee.",
            )
        if isinstance(model_metadata, (str, Path)):
            try:
                payload = json.loads(Path(model_metadata).read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                return self.fail(
                    "PP-010",
                    observed={"error": f"{type(exc).__name__}: {exc}"},
                    message="Metadonnees modele illisibles.",
                )
        else:
            payload = dict(model_metadata)
        expected = {
            "feature_version": FEATURE_VERSION,
            "scaler_version": SCALER_VERSION,
            "feature_count": len(FEATURE_NAMES),
        }
        problems = {
            key: {"expected": value, "observed": payload.get(key)}
            for key, value in expected.items()
            if payload.get(key) != value
        }
        return (
            self.pass_("PP-010", observed=expected, message="Contrat de preprocessing identique.")
            if not problems
            else self.fail(
                "PP-010",
                observed=problems,
                message="Les modeles compares n'utilisent pas le meme preprocessing.",
            )
        )

    def _missing_scaler_results(self):
        return [
            self.skip(rule_id, message="Scaler indisponible.")
            for rule_id in (
                "PP-002",
                "PP-003",
                "PP-004",
                "PP-005",
                "PP-006",
                "PP-007",
                "PP-008",
                "PP-009",
                "PP-010",
            )
        ]

    def _report(self, results, authorized, timer, meta):
        return self.make_report(
            results,
            target="preprocessing_scaler",
            dataset_version=self.project_config.data.dataset_version,
            dataset_hash=(meta or {}).get("dataset_hash"),
            feature_version=FEATURE_VERSION,
            batch_scope=authorized,
            metadata={"inspection_duration_ms": round(timer.elapsed_ms, 3)},
        )


__all__ = ["DEFAULT_FEATURE_ROOT", "PreprocessingInspector"]
