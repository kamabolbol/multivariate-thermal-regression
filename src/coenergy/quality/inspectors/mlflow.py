"""Inspecteur du store MLflow : contrats d'experience, provenance, artefacts.

L'inspection est strictement en lecture seule : aucun run, tag, metrique ou
artefact n'est cree, modifie ou supprime.
"""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport

METRIC_ALIASES = {
    "n_rows": ("n_rows", "n_rows_fit"),
}


class MlflowQualityInspector(QualityInspector):
    """Audite les runs MLflow sans jamais alterer le store."""

    domain = Domain.MLFLOW

    def inspect(
        self,
        *,
        experiment_keys: list[str] | None = None,
        run_ids: list[str] | None = None,
        tracking_uri: str | None = None,
        verify_artifacts: bool = False,
        max_runs: int = 500,
    ) -> InspectionReport:
        timer = Timer()
        results: list[Any] = []
        tracking = self.project_config.tracking
        uri = tracking_uri or tracking.tracking_uri
        declared = dict(tracking.experiments)

        # MLflow 3 refuse le backend filesystem sans opt-in explicite. Le
        # projet utilise deja un store fichier ; CQAF ne fait que le lire.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        try:
            from mlflow.tracking import MlflowClient
        except Exception as exc:  # noqa: BLE001
            results.append(
                self.fail(
                    "MF-001",
                    observed={"error": f"{type(exc).__name__}: {exc}"},
                    message="MLflow n'est pas importable.",
                    action="Installer MLflow avant toute inspection de tracking.",
                )
            )
            return self._report(results, [], timer)

        try:
            client = MlflowClient(tracking_uri=uri)
            import mlflow

            previous = mlflow.get_tracking_uri()
            mlflow.set_tracking_uri(uri)
            effective = mlflow.get_tracking_uri()
            mlflow.set_tracking_uri(previous)
        except Exception as exc:  # noqa: BLE001
            results.append(
                self.fail(
                    "MF-001",
                    observed={"tracking_uri": uri, "error": f"{type(exc).__name__}: {exc}"},
                    message="Store MLflow inaccessible.",
                    action="Verifier configs/mlflow.yaml et le store.",
                )
            )
            return self._report(results, [], timer)

        expected_uri = _normalise_uri(uri)
        project_uri = _normalise_uri(tracking.tracking_uri)
        observed = _normalise_uri(effective)
        results.append(
            self.pass_(
                "MF-001",
                observed={
                    "audited_uri": expected_uri,
                    "project_uri": project_uri,
                    "effective": observed,
                },
                message="URI de tracking coherente avec la cible inspectee.",
            )
            if expected_uri == observed
            else self.fail(
                "MF-001",
                observed={
                    "audited_uri": expected_uri,
                    "project_uri": project_uri,
                    "effective": observed,
                },
                message="L'URI active differe de la cible demandee.",
            )
        )

        try:
            experiments = client.search_experiments()
        except Exception as exc:  # noqa: BLE001
            results.append(
                self.fail(
                    "MF-002",
                    observed={"error": f"{type(exc).__name__}: {exc}"},
                    message="Inventaire des experiences impossible.",
                )
            )
            return self._report(results, [], timer)

        by_name = {experiment.name: experiment for experiment in experiments}
        declared_names = list(declared.values())
        missing_experiments = [name for name in declared_names if name not in by_name]
        orphan_experiments = sorted(
            experiment.name
            for experiment in experiments
            if experiment.name not in declared_names and experiment.experiment_id != "0"
        )
        inventory = {
            "declared": declared_names,
            "missing": missing_experiments,
            "orphans": orphan_experiments,
            "observed": sorted(by_name),
        }
        if missing_experiments:
            results.append(
                self.fail(
                    "MF-002",
                    observed=inventory,
                    message="Des experiences declarees sont absentes du store.",
                    action="Creer les experiences manquantes au prochain run legitime.",
                )
            )
        elif orphan_experiments:
            results.append(
                self.warn(
                    "MF-002",
                    observed=inventory,
                    message="Des experiences non declarees existent dans le store.",
                    action="Documenter ou archiver ces experiences avec accord explicite.",
                )
            )
        else:
            results.append(self.pass_("MF-002", observed=inventory, message="Inventaire coherent."))

        experiment_ids = [by_name[name].experiment_id for name in declared_names if name in by_name]
        if experiment_keys:
            selected = []
            for key in experiment_keys:
                name = declared.get(key)
                if name is None or name not in by_name:
                    continue
                selected.append(by_name[name].experiment_id)
            experiment_ids = selected

        runs: list[Any] = []
        if experiment_ids:
            try:
                runs = client.search_runs(
                    experiment_ids,
                    order_by=["attributes.start_time DESC"],
                    max_results=max_runs,
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    self.fail(
                        "MF-002",
                        observed={"error": f"{type(exc).__name__}: {exc}"},
                        message="Recherche des runs impossible.",
                    )
                )
        if run_ids:
            wanted = set(run_ids)
            runs = [run for run in runs if run.info.run_id in wanted]
            known = {run.info.run_id for run in runs}
            absent = sorted(wanted - known)
            if absent:
                results.append(
                    self.warn(
                        "MF-002",
                        observed={"requested_run_ids": sorted(wanted), "absent": absent},
                        message="Certains runs demandes sont introuvables.",
                    )
                )

        run_summaries = [
            _summarise_run(client, run, verify_artifacts=verify_artifacts) for run in runs
        ]
        results.extend(self._contract_results(run_summaries))
        results.append(self._incomplete_result(run_summaries))
        results.append(self._duplicate_result(run_summaries))
        results.append(self._checkpoint_result(run_summaries))
        results.append(self._reload_result(run_summaries))
        results.append(self._hash_result(run_summaries, verify_artifacts))

        return self._report(results, run_summaries, timer)

    # ------------------------------------------------------------------
    def _contract_results(self, runs: list[dict[str, Any]]) -> list:
        # Un run echoue ou en cours ne peut pas satisfaire un contrat de
        # completude ; il est traite separement par MF-017.
        runs = [run for run in runs if run["status"] == "FINISHED"]
        if not runs:
            return [
                self.skip(rule_id, message="Aucun run termine dans le perimetre inspecte.")
                for rule_id in (
                    "MF-003",
                    "MF-004",
                    "MF-005",
                    "MF-006",
                    "MF-007",
                    "MF-008",
                    "MF-010",
                    "MF-011",
                    "MF-013",
                )
            ]

        required_params = self.config.contract_list("required_params")
        required_metrics = self.config.contract_list("required_metrics")
        required_tags = self.config.contract_list("required_tags")
        dataset_params = self.config.contract_list("dataset_params")
        split_params = self.config.contract_list("split_params")

        missing_params = {
            run["run_id"]: [name for name in required_params if name not in run["params"]]
            for run in runs
        }
        missing_params = {key: value for key, value in missing_params.items() if value}

        metric_gaps: dict[str, list[str]] = {}
        for run in runs:
            missing = []
            for name in required_metrics:
                aliases = METRIC_ALIASES.get(name, (name,))
                if not any(alias in run["metrics"] for alias in aliases):
                    missing.append(name)
            if missing:
                metric_gaps[run["run_id"]] = missing

        missing_tags = {
            run["run_id"]: [name for name in required_tags if name not in run["tags"]]
            for run in runs
        }
        missing_tags = {key: value for key, value in missing_tags.items() if value}

        provenance_gaps: dict[str, list[str]] = {}
        provenance_warnings: dict[str, list[str]] = {}
        for run in runs:
            present = [
                name for name in dataset_params if name in run["params"] or name in run["tags"]
            ]
            if present:
                continue
            if run["pipeline"] == "feature_engineering":
                provenance_gaps[run["run_id"]] = list(dataset_params)
            else:
                provenance_warnings[run["run_id"]] = list(dataset_params)

        feature_gaps = {
            run["run_id"]: sorted(
                {
                    token
                    for token in ("feature_version",)
                    if token not in run["params"] and token not in run["tags"]
                }
            )
            for run in runs
        }
        feature_gaps = {key: value for key, value in feature_gaps.items() if value}

        split_gaps: dict[str, list[str]] = {}
        for run in runs:
            tokens = set(run["params"]) | set(run["tags"])
            if not (tokens & set(split_params)) and not (
                tokens & {"split_version", "batch_ids", "scaler_train_batches"}
            ):
                split_gaps[run["run_id"]] = list(split_params)

        seed_problems = {
            run["run_id"]: run["params"].get("seed")
            for run in runs
            if str(run["params"].get("seed")) != "42"
        }
        git_missing = {
            run["run_id"]: "git_commit" for run in runs if "git_commit" not in run["tags"]
        }
        dirty_runs = {
            run["run_id"]: run["tags"].get("git_dirty")
            for run in runs
            if str(run["tags"].get("git_dirty", "")).lower() == "true"
        }
        no_artifacts = {
            run["run_id"]: run["run_name"]
            for run in runs
            if run["status"] == "FINISHED" and not run["artifacts"]
        }

        results = []
        results.append(
            self.fail(
                "MF-003",
                observed=missing_params,
                message="Parametres obligatoires absents de certains runs.",
                affected={"runs": sorted(missing_params)},
            )
            if missing_params
            else self.pass_("MF-003", observed={"runs": len(runs)}, message="Parametres presents.")
        )
        results.append(
            self.fail(
                "MF-004",
                observed=metric_gaps,
                message="Metriques obligatoires absentes de certains runs.",
                affected={"runs": sorted(metric_gaps)},
            )
            if metric_gaps
            else self.pass_("MF-004", observed={"runs": len(runs)}, message="Metriques presentes.")
        )
        results.append(
            self.fail(
                "MF-005",
                observed=missing_tags,
                message="Tags obligatoires absents de certains runs.",
                affected={"runs": sorted(missing_tags)},
            )
            if missing_tags
            else self.pass_("MF-005", observed={"runs": len(runs)}, message="Tags presents.")
        )
        if provenance_gaps:
            results.append(
                self.fail(
                    "MF-006",
                    observed={"missing": provenance_gaps, "warning": provenance_warnings},
                    message="Provenance du dataset absente sur un run de features.",
                    affected={"runs": sorted(provenance_gaps)},
                )
            )
        elif provenance_warnings:
            results.append(
                self.warn(
                    "MF-006",
                    observed={"warning": provenance_warnings},
                    message="Provenance du dataset partielle sur des runs de pipeline.",
                )
            )
        else:
            results.append(self.pass_("MF-006", observed={"runs": len(runs)}))
        results.append(
            self.fail(
                "MF-007",
                observed=feature_gaps,
                message="Version de features absente.",
                affected={"runs": sorted(feature_gaps)},
            )
            if feature_gaps
            else self.pass_("MF-007", observed={"runs": len(runs)})
        )
        results.append(
            self.fail(
                "MF-008",
                observed=split_gaps,
                message="Information de split absente.",
                affected={"runs": sorted(split_gaps)},
            )
            if split_gaps
            else self.pass_("MF-008", observed={"runs": len(runs)})
        )

        model_runs = [run for run in runs if run["is_model_run"]]
        results.append(
            self.not_applicable("MF-009", message="Aucun run de modele dans le perimetre.")
            if not model_runs
            else self.pass_(
                "MF-009",
                observed={
                    "runs": len(model_runs),
                    "models": sorted({run["tags"].get("model_id") for run in model_runs}),
                },
                message="Configuration de modele tracee.",
            )
        )
        results.append(
            self.fail(
                "MF-010",
                observed={"runs": seed_problems},
                message="Seed absente ou differente de 42.",
                affected={"runs": sorted(seed_problems)},
            )
            if seed_problems
            else self.pass_("MF-010", observed={"seed": 42}, message="Seed tracee et conforme.")
        )
        if git_missing:
            results.append(
                self.fail(
                    "MF-011",
                    observed={"missing": git_missing, "dirty": dirty_runs},
                    message="Commit Git absent de certains runs.",
                    affected={"runs": sorted(git_missing)},
                )
            )
        elif dirty_runs:
            results.append(
                self.warn(
                    "MF-011",
                    observed={"dirty_runs": dirty_runs},
                    message="Des runs proviennent d'un arbre Git sale.",
                    action="Rejouer les runs critiques sur un commit propre avant release.",
                )
            )
        else:
            results.append(
                self.pass_("MF-011", observed={"runs": len(runs)}, message="Code trace.")
            )
        environment_gaps = {
            run["run_id"]: [
                name
                for name in ("python_version", "torch_version", "mlflow_version")
                if name not in run["tags"]
            ]
            for run in runs
            if any(
                name not in run["tags"]
                for name in ("python_version", "torch_version", "mlflow_version")
            )
        }
        results.append(
            self.warn(
                "MF-012",
                observed={"gaps": environment_gaps},
                message="Environnement d'execution partiellement trace.",
                action="Completer les tags d'environnement au prochain run.",
            )
            if environment_gaps
            else self.pass_(
                "MF-012",
                observed={"python_version": True, "torch_version": True, "mlflow_version": True},
                message="Environnement d'execution trace.",
            )
        )
        results.append(
            self.fail(
                "MF-013",
                observed=no_artifacts,
                message="Des runs termines ne contiennent aucun artefact.",
                affected={"runs": sorted(no_artifacts)},
            )
            if no_artifacts
            else self.pass_("MF-013", observed={"runs": len(runs)})
        )
        return results

    def _incomplete_result(self, runs: list[dict[str, Any]]):
        running = {
            run["run_id"]: run["run_name"]
            for run in runs
            if run["status"] == "RUNNING" or run.get("end_time") is None
        }
        failed = {
            run["run_id"]: run["status"] for run in runs if run["status"] in {"FAILED", "KILLED"}
        }
        if running:
            return self.fail(
                "MF-017",
                observed={"running": running, "failed": failed},
                message="Des runs sont encore en cours ou sans date de fin.",
                action="Terminer ou marquer explicitement ces runs.",
            )
        if failed:
            return self.warn(
                "MF-017",
                observed={"failed": failed},
                message="Des runs historiques ont echoue ; les runs termines restent exploitables.",
            )
        return self.pass_("MF-017", observed={"runs": len(runs)}, message="Runs termines.")

    def _duplicate_result(self, runs: list[dict[str, Any]]):
        groups: dict[tuple, list[str]] = defaultdict(list)
        for run in runs:
            key = (
                run["run_name"],
                tuple(sorted((name, str(value)) for name, value in run["params"].items())),
            )
            groups[key].append(run["run_id"])
        duplicates = {
            f"{group[0]} ({len(group[1])} parametres)": len(ids)
            for group, ids in groups.items()
            if len(ids) > 1
        }
        if not duplicates:
            return self.pass_("MF-018", observed={"duplicates": 0}, message="Aucun doublon.")
        return self.warn(
            "MF-018",
            observed={"duplicates": duplicates, "runs": len(runs)},
            message="Des runs identiques (nom et parametres) sont presents.",
            action="Ne rien supprimer sans accord ; documenter l'origine des doublons.",
        )

    def _checkpoint_result(self, runs: list[dict[str, Any]]):
        model_runs = [run for run in runs if run["is_model_run"]]
        if not model_runs:
            return self.not_applicable(
                "MF-014", message="Aucun run de modele ; aucun checkpoint attendu."
            )
        tokens = tuple(
            token.lower() for token in self.config.contract_list("checkpoint_artifact_tokens")
        )
        missing = {
            run["run_id"]: run["run_name"]
            for run in model_runs
            if not any(
                any(token in path.lower() for token in tokens) for path in run["artifact_paths"]
            )
        }
        if missing:
            return self.fail(
                "MF-014",
                observed=missing,
                message="Checkpoint absent des artefacts d'un run de modele.",
                affected={"runs": sorted(missing)},
            )
        return self.pass_("MF-014", observed={"model_runs": len(model_runs)})

    def _reload_result(self, runs: list[dict[str, Any]]):
        model_runs = [run for run in runs if run["is_model_run"]]
        if not model_runs:
            return self.not_applicable("MF-015", message="Aucun modele logge a recharger.")
        # Sans API de restauration explicite, on verifie au moins la presence
        # des metadonnees MLmodel dans les artefacts.
        missing = {
            run["run_id"]: run["run_name"]
            for run in model_runs
            if not any(path.endswith("MLmodel") for path in run["artifact_paths"])
        }
        if missing:
            return self.warn(
                "MF-015",
                observed=missing,
                message="Metadonnees de modele absentes ; rechargement non verifie.",
            )
        return self.pass_("MF-015", observed={"model_runs": len(model_runs)})

    def _hash_result(self, runs: list[dict[str, Any]], verify_artifacts: bool):
        if not verify_artifacts:
            return self.not_applicable(
                "MF-016", message="Hachage des artefacts non demande (option --verify-artifacts)."
            )
        hashed = {
            run["run_id"]: run.get("artifact_hashes", {}) for run in runs if run["artifact_hashes"]
        }
        return (
            self.pass_(
                "MF-016",
                observed={
                    "runs": len(hashed),
                    "artifacts": sum(len(value) for value in hashed.values()),
                },
            )
            if hashed
            else self.warn("MF-016", message="Aucun artefact local n'a pu etre hashe.")
        )

    def _report(self, results, runs, timer):
        return self.make_report(
            results,
            target="mlflow_tracking_store",
            dataset_version=self.project_config.data.dataset_version,
            feature_version=self.project_config.features.feature_version,
            metadata={
                "tracking_uri": self.project_config.tracking.tracking_uri,
                "n_runs": len(runs),
                "experiments": sorted({run["experiment_name"] for run in runs}),
                "inspection_duration_ms": round(timer.elapsed_ms, 3),
            },
        )


def _summarise_run(client, run, *, verify_artifacts: bool) -> dict[str, Any]:
    tags = dict(run.data.tags)
    params = dict(run.data.params)
    metrics = dict(run.data.metrics)
    artifacts: list[str] = []
    artifact_hashes: dict[str, str] = {}
    artifact_error: str | None = None
    artifact_base = getattr(run.info, "artifact_uri", "") or ""
    try:
        stack = [""]
        while stack:
            path = stack.pop()
            for item in client.list_artifacts(run.info.run_id, path):
                if item.is_dir:
                    stack.append(item.path)
                else:
                    artifacts.append(item.path)
                    if verify_artifacts:
                        digest = _hash_artifact(item, artifact_base)
                        if digest:
                            artifact_hashes[item.path] = digest
    except Exception as exc:  # noqa: BLE001 - un artefact illisible ne doit pas casser l'audit
        artifact_error = f"{type(exc).__name__}: {exc}"
    model_run = any(
        token in tags for token in ("model_id", "model_name", "model_type")
    ) or tags.get("pipeline") in {"training", "model_training"}
    return {
        "run_id": run.info.run_id,
        "run_name": tags.get("mlflow.runName") or run.info.run_name or run.info.run_id[:8],
        "experiment_name": tags.get("mlflow.experimentName", ""),
        "status": run.info.status,
        "end_time": run.info.end_time,
        "params": params,
        "metrics": metrics,
        "tags": tags,
        "artifacts": artifacts,
        "artifact_paths": artifacts,
        "artifact_hashes": artifact_hashes,
        "artifact_error": artifact_error,
        "pipeline": tags.get("pipeline", ""),
        "is_model_run": model_run,
    }


def _hash_artifact(item, artifact_base: str) -> str | None:
    path_value = str(item.path)
    if artifact_base:
        path_value = artifact_base.rstrip("/") + "/" + path_value
    parsed = urlparse(path_value)
    if parsed.scheme not in ("", "file"):
        return None
    path = Path(unquote(parsed.path))
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_uri(uri: str) -> str:
    parsed = urlparse(str(uri))
    if parsed.scheme == "file":
        return str(Path(unquote(parsed.path)).resolve())
    return str(uri).rstrip("/")


__all__ = ["MlflowQualityInspector"]
