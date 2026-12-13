"""Inspecteur de qualite des donnees brutes de simulation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from coenergy.data.loader import batch_path, load_batch
from coenergy.data.schema import (
    N_PER_BATCH,
    SOLICITATION_FIELD_NAMES,
    TEST_BATCHES,
    T,
)
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport, Status

TENSOR_ATTRIBUTES = (
    "HLC",
    "Hb",
    "CDT",
    "indoor_temperature",
    "indoor_U",
    "solicitation",
)
REQUIRED_ATTRIBUTES = TENSOR_ATTRIBUTES + ("solicitation_field_names", "Hb_labels")


class DataQualityInspector(QualityInspector):
    """Controle structurel, numerique, statistique et physique des batchs."""

    domain = Domain.DATA

    def inspect(
        self,
        batch_ids: list[int],
        *,
        batch_dir: str | Path | None = None,
        expected_t: int = T,
        expected_n: int = N_PER_BATCH,
        sample_size: int | None = 10_000,
        allow_test: bool = False,
        loader: Callable[[int], Any] | None = None,
    ) -> InspectionReport:
        timer = Timer()
        requested = [int(batch_id) for batch_id in batch_ids]
        test_ids = [batch_id for batch_id in requested if batch_id in TEST_BATCHES]
        authorized = [batch_id for batch_id in requested if batch_id not in TEST_BATCHES]
        if allow_test:
            authorized.extend(test_ids)

        file_missing: list[int] = []
        load_errors: dict[int, str] = {}
        key_issues: dict[int, list[str]] = {}
        shape_issues: dict[int, list[str]] = {}
        dtype_issues: dict[int, list[str]] = {}
        nan_count = 0
        inf_count = 0
        total_values = 0
        constant_counts: dict[str, int] = {"T_int": 0, "U": 0}
        negative_counts: dict[str, int] = {}
        range_issues: list[str] = []
        physical_tolerance = self.config.threshold("physical_tolerance")
        hlc_max_error = 0.0
        hlc_violations = 0
        n_rows_total = 0
        batch_summaries: list[dict[str, Any]] = []
        channel_means: dict[str, list[float]] = {"T_int": [], "U": []}
        outlier_rates: list[float] = []
        loaded_batches: list[int] = []

        for batch_id in authorized:
            if loader is None:
                try:
                    path = (
                        batch_path(batch_id, batch_dir)
                        if batch_dir is not None
                        else batch_path(batch_id)
                    )
                except FileNotFoundError as exc:
                    file_missing.append(batch_id)
                    load_errors[batch_id] = str(exc)
                    continue
                if not path.is_file():
                    file_missing.append(batch_id)
                    continue
                try:
                    batch = load_batch(batch_id, path.parent, allow_test=allow_test)
                except Exception as exc:  # noqa: BLE001 - toute erreur devient une preuve
                    load_errors[batch_id] = f"{type(exc).__name__}: {exc}"
                    continue
            else:
                try:
                    batch = loader(batch_id)
                except Exception as exc:  # noqa: BLE001
                    load_errors[batch_id] = f"{type(exc).__name__}: {exc}"
                    continue

            missing = [name for name in REQUIRED_ATTRIBUTES if not hasattr(batch, name)]
            if missing:
                key_issues[batch_id] = missing
                continue

            loaded_batches.append(batch_id)
            tensors = {name: _as_tensor(getattr(batch, name)) for name in TENSOR_ATTRIBUTES}
            n = int(tensors["HLC"].shape[0]) if tensors["HLC"].ndim >= 1 else 0
            n_rows_total += n

            shape_problems = _shape_problems(tensors, n=n, expected_t=expected_t)
            if shape_problems:
                shape_issues[batch_id] = shape_problems

            for name, tensor in tensors.items():
                if not _is_floating(tensor):
                    dtype_issues.setdefault(batch_id, []).append(f"{name}:{tensor.dtype}")

            for name, tensor in tensors.items():
                if tensor.numel() == 0:
                    continue
                nan_count += int(torch.isnan(tensor).sum().item())
                inf_count += int(torch.isinf(tensor).sum().item())
                total_values += int(tensor.numel())

            for channel, attribute in (("T_int", "indoor_temperature"), ("U", "indoor_U")):
                values = tensors[attribute]
                if values.ndim == 2 and values.shape[1] >= 2:
                    row_std = values.to(torch.float64).std(dim=1, unbiased=False)
                    constant_counts[channel] += int((row_std <= 1.0e-12).sum().item())
                    channel_means[channel].append(float(values.to(torch.float64).mean().item()))
                if values.numel():
                    flat = values.to(torch.float64).flatten()
                    sample = _sample(flat, sample_size)
                    q25 = float(torch.quantile(sample, 0.25).item())
                    q75 = float(torch.quantile(sample, 0.75).item())
                    iqr = q75 - q25
                    if iqr > 0:
                        outliers = ((sample < q25 - 1.5 * iqr) | (sample > q75 + 1.5 * iqr)).sum()
                        outlier_rates.append(float(outliers.item()) / max(sample.numel(), 1))

            for name in ("HLC", "Hb", "CDT", "indoor_U"):
                tensor = tensors[name]
                negatives = int((tensor < 0).sum().item())
                if negatives:
                    negative_counts[name] = negative_counts.get(name, 0) + negatives
                if name in ("HLC", "Hb", "CDT"):
                    zeros = int((tensor == 0).sum().item())
                    if zeros:
                        negative_counts[f"{name}_zero"] = (
                            negative_counts.get(f"{name}_zero", 0) + zeros
                        )

            temperature = tensors["indoor_temperature"]
            if temperature.numel() and (
                float(temperature.min().item()) < -100.0 or float(temperature.max().item()) > 100.0
            ):
                range_issues.append(f"batch {batch_id}: T_int hors [-100, 100]")
            power = tensors["indoor_U"]
            if power.numel() and float(power.max().item()) > 1.0e6:
                range_issues.append(f"batch {batch_id}: U > 1e6 W")

            hlc = tensors["HLC"]
            hb = tensors["Hb"]
            if hlc.numel() and hb.ndim == 2 and hb.shape[1] == 2 and hlc.shape[0] == hb.shape[0]:
                error = (hlc.to(torch.float64) - hb.to(torch.float64).sum(dim=1)).abs()
                hlc_max_error = max(hlc_max_error, float(error.max().item()))
                hlc_violations += int((error >= physical_tolerance).sum().item())

            batch_summaries.append(
                {
                    "batch_id": batch_id,
                    "n_simulations": n,
                    "n_timesteps": int(tensors["indoor_temperature"].shape[1])
                    if tensors["indoor_temperature"].ndim == 2
                    else None,
                    "HLC_mean": _mean(hlc),
                    "CDT_mean": [_mean(tensors["CDT"][:, index]) for index in range(3)]
                    if tensors["CDT"].ndim == 2 and tensors["CDT"].shape[1] == 3
                    else None,
                    "T_int_mean": _mean(temperature),
                    "U_mean": _mean(power),
                    "U_max": float(power.max().item()) if power.numel() else None,
                }
            )
            del batch, tensors

        results = []
        if test_ids and not allow_test:
            results.append(
                self.fail(
                    "DQ-011",
                    observed={"requested_test_batches": test_ids},
                    message="Acces au jeu de test interdit pendant le developpement CQAF.",
                    affected={"batches": test_ids},
                    action="Retirer les batchs 35-40 de la commande ; utiliser 1-34.",
                    duration_ms=timer.elapsed_ms,
                )
            )
        elif test_ids and allow_test:
            results.append(
                self.warn(
                    "DQ-011",
                    observed={"test_batches": test_ids},
                    message="Acces au test explicitement autorise ; a reserver a l'evaluation finale.",
                    affected={"batches": test_ids},
                    action="Verifier que le scaler et le modele sont geles.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "DQ-011",
                    observed={"requested_batches": requested},
                    message="Aucun batch de test demande.",
                )
            )

        if file_missing or (load_errors and not loaded_batches):
            results.append(
                self.fail(
                    "DQ-001",
                    observed={"missing_batches": file_missing, "load_errors": load_errors},
                    message="Fichiers absents ou aucun batch n'a pu etre charge.",
                    affected={"batches": sorted(set(file_missing) | set(load_errors))},
                    action="Verifier Batchs/ et la compatibilite pickle des fichiers.",
                )
            )
        elif load_errors:
            results.append(
                self.warn(
                    "DQ-001",
                    observed={"loaded_batches": loaded_batches, "load_errors": load_errors},
                    message="Certains batchs ont echoue apres d'autres chargements.",
                    affected={"batches": sorted(load_errors)},
                    action="Examiner chaque erreur avant de poursuivre.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "DQ-001",
                    observed={"loaded_batches": loaded_batches},
                    message="Fichiers demandes trouves et charges.",
                )
            )

        if key_issues:
            results.append(
                self.fail(
                    "DQ-002",
                    observed=key_issues,
                    message="Attributs obligatoires manquants.",
                    affected={"batches": sorted(key_issues)},
                    action="Ne pas utiliser ces batchs ; verifier le format source.",
                )
            )
        elif not loaded_batches:
            results.append(
                self.skip(
                    "DQ-002",
                    message="Structure non verifiee : aucun batch charge.",
                    affected={"load_errors": load_errors},
                )
            )
        else:
            results.append(self.pass_("DQ-002", observed={"batches": loaded_batches}))

        results.extend(
            _aggregate_rule(
                self,
                "DQ-003",
                shape_issues,
                "Dimensions non conformes.",
                "Corriger le batch ou le contrat de dimensions.",
                inspectable=bool(loaded_batches),
            )
        )
        results.extend(
            _aggregate_rule(
                self,
                "DQ-004",
                dtype_issues,
                "Types numeriques inattendus.",
                "Convertir explicitement en flottant avant calcul.",
                inspectable=bool(loaded_batches),
            )
        )

        nan_fraction = nan_count / total_values if total_values else 0.0
        inf_fraction = inf_count / total_values if total_values else 0.0
        if total_values == 0:
            results.append(self.skip("DQ-005", message="Aucune valeur numerique inspectee."))
        elif nan_fraction > self.config.threshold(
            "nan_fraction_max"
        ) or inf_fraction > self.config.threshold("inf_fraction_max"):
            results.append(
                self.fail(
                    "DQ-005",
                    observed={
                        "nan": nan_count,
                        "inf": inf_count,
                        "values": total_values,
                        "nan_fraction": nan_fraction,
                        "inf_fraction": inf_fraction,
                    },
                    message="Valeurs NaN ou infinies detectees.",
                    affected={"batches": loaded_batches},
                    action="Bloquer la materialisation ; localiser les simulations fautives.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "DQ-005",
                    observed={"nan": 0, "inf": 0, "values": total_values},
                    message="Aucune valeur NaN ou infinie.",
                )
            )

        if not loaded_batches:
            results.append(self.skip("DQ-006", message="Aucun batch charge."))
        elif constant_counts["T_int"] or constant_counts["U"]:
            results.append(
                self.warn(
                    "DQ-006",
                    observed=constant_counts,
                    message="Series constantes detectees ; observation non bloquante.",
                    affected={"batches": loaded_batches},
                    action="Documenter ces simulations ; ne pas les supprimer automatiquement.",
                )
            )
        else:
            results.append(
                self.pass_("DQ-006", observed=constant_counts, message="Aucune serie constante.")
            )

        physical_problems = {
            "negative_counts": negative_counts,
            "range_issues": range_issues,
        }
        if not loaded_batches:
            results.append(self.skip("DQ-007", message="Aucun batch charge."))
        elif negative_counts or range_issues:
            results.append(
                self.fail(
                    "DQ-007",
                    observed=physical_problems,
                    message="Valeurs physiquement invalides detectees.",
                    affected={"batches": loaded_batches},
                    action="Bloquer l'ingestion de ces batchs.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "DQ-007",
                    observed={"negative_counts": {}, "range_issues": []},
                    message="Positivite et plages respectees.",
                )
            )

        if not loaded_batches:
            results.append(self.skip("DQ-008", message="Aucun batch charge."))
        elif hlc_violations:
            results.append(
                self.fail(
                    "DQ-008",
                    observed={
                        "max_abs_error": hlc_max_error,
                        "violations": hlc_violations,
                        "tolerance": physical_tolerance,
                    },
                    message="Contrainte HLC = HLC_mit + HLC_ext violee.",
                    affected={"batches": loaded_batches},
                    action="Bloquer l'ingestion ; investiguer la generation des cibles.",
                )
            )
        else:
            results.append(
                self.pass_(
                    "DQ-008",
                    observed={"max_abs_error": hlc_max_error, "tolerance": physical_tolerance},
                    message="Contrainte physique respectee.",
                )
            )

        if not loaded_batches:
            results.append(
                self.skip("DQ-009", message="Aucune donnee pour resumer les distributions.")
            )
            results.append(
                self.skip("DQ-010", message="Aucun batch charge pour verifier la derive.")
            )
        else:
            outlier_rate = max(outlier_rates) if outlier_rates else 0.0
            results.append(
                self.emit(
                    "DQ-009",
                    Status.WARNING
                    if outlier_rate > self.config.threshold("outlier_rate_warn")
                    else Status.PASS,
                    observed={
                        "max_outlier_rate_sample": outlier_rate,
                        "batch_summaries": batch_summaries,
                    },
                    message="Distribution et valeurs extremes resumees."
                    if outlier_rate <= self.config.threshold("outlier_rate_warn")
                    else "Taux d'outliers eleve sur l'echantillon ; revue recommandee.",
                    action="Conserver les donnees ; analyser les queues avant toute decision.",
                )
            )
            drift = _batch_drift(channel_means)
            size_mismatch = [
                summary["batch_id"]
                for summary in batch_summaries
                if expected_n and summary["n_simulations"] != expected_n
            ]
            drift_warning = any(
                value > self.config.threshold("batch_drift_z_max") for value in drift.values()
            )
            if size_mismatch or drift_warning:
                results.append(
                    self.warn(
                        "DQ-010",
                        observed={
                            "size_mismatch": size_mismatch,
                            "max_abs_z": drift,
                            "expected_n": expected_n,
                        },
                        message="Taille de batch ou derive inter-batchs atypique.",
                        affected={"batches": size_mismatch},
                        action="Verifier le manifeste et la generation des batchs.",
                    )
                )
            else:
                results.append(
                    self.pass_(
                        "DQ-010",
                        observed={"size_mismatch": [], "max_abs_z": drift},
                        message="Identification et stabilite inter-batchs conformes.",
                    )
                )

        return self.make_report(
            results,
            target="raw_simulation_batches",
            dataset_version=self.project_config.data.dataset_version,
            feature_version=None,
            batch_scope=authorized,
            metadata={
                "requested_batches": requested,
                "loaded_batches": loaded_batches,
                "n_rows_inspected": n_rows_total,
                "inspection_duration_ms": round(timer.elapsed_ms, 3),
                "threshold_rationales": {
                    key: self.config.rationales.get(key, "") for key in ("batch_drift_z_max",)
                },
            },
        )


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach()
    return torch.as_tensor(value)


def _is_floating(tensor: torch.Tensor) -> bool:
    return tensor.is_floating_point() or tensor.dtype in (torch.float16, torch.bfloat16)


def _shape_problems(tensors: dict[str, torch.Tensor], *, n: int, expected_t: int) -> list[str]:
    problems: list[str] = []
    expected = {
        "HLC": (n,),
        "Hb": (n, 2),
        "CDT": (n, 3),
        "indoor_temperature": (n, expected_t),
        "indoor_U": (n, expected_t),
        "solicitation": (n, len(SOLICITATION_FIELD_NAMES)),
    }
    for name, shape in expected.items():
        if tuple(tensors[name].shape) != shape:
            problems.append(f"{name}: {tuple(tensors[name].shape)} != {shape}")
    return problems


def _mean(tensor: torch.Tensor) -> float | None:
    if tensor.numel() == 0:
        return None
    return float(tensor.to(torch.float64).mean().item())


def _sample(tensor: torch.Tensor, sample_size: int | None) -> torch.Tensor:
    if sample_size is None or tensor.numel() <= sample_size:
        return tensor
    indices = torch.linspace(0, tensor.numel() - 1, sample_size).long()
    return tensor[indices]


def _batch_drift(channel_means: dict[str, list[float]]) -> dict[str, float]:
    drift: dict[str, float] = {}
    for channel, means in channel_means.items():
        if len(means) < 2:
            drift[channel] = 0.0
            continue
        values = np.asarray(means, dtype=float)
        std = float(values.std(ddof=0))
        if std <= 1.0e-12:
            drift[channel] = 0.0
        else:
            drift[channel] = float(np.abs((values - values.mean()) / std).max())
    return drift


def _aggregate_rule(
    inspector: DataQualityInspector,
    rule_id: str,
    issues: dict[int, list[str]],
    message: str,
    action: str,
    *,
    inspectable: bool,
) -> list:
    if not inspectable:
        return [inspector.skip(rule_id, message="Aucun batch charge pour cette verification.")]
    if not issues:
        return [inspector.pass_(rule_id, observed={"issues": {}}, message="Conforme.")]
    return [
        inspector.fail(
            rule_id,
            observed=issues,
            message=message,
            affected={"batches": sorted(issues)},
            action=action,
        )
    ]


__all__ = ["DataQualityInspector"]
