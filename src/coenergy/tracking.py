"""Moteur central MLflow — registre dynamique des modèles.

Toute la configuration de tracking provient de :mod:`coenergy.config`
(``configs/mlflow.yaml``). Ce module ne lit jamais un YAML directement.
"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from coenergy.config import load_project_config
from coenergy.models.registry import REGISTRY_PATH
from coenergy.models.registry import load_registry as _load_registry

# MLflow 3 bloque le backend filesystem par défaut. Le contournement est
# volontaire, local au processus et documenté dans docs/reproducibility.md ; il
# doit être posé AVANT tout import MLflow ou toute création de store. Le backend
# par défaut du projet est SQLite (configs/mlflow.yaml), pour lequel cette
# variable n'est pas nécessaire.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


# ---------------------------------------------------------------------------
# Registre des modèles
# ---------------------------------------------------------------------------
def load_model_registry() -> dict:
    """Retourne le registre sous forme de dictionnaires sérialisables.

    La validation et le parsing vivent dans :mod:`coenergy.models.registry` :
    une seule implémentation fait autorité.
    """

    return {
        key: {
            "id": record.model_id,
            "name": record.name,
            "family": record.family,
            "version": record.version,
            "description": record.description,
            "architecture": record.architecture,
            "module": record.module,
            "class": record.class_name,
            "default_config": record.default_config,
        }
        for key, record in _load_registry().items()
    }


def get_model_tags(model_key: str) -> dict:
    """Retourne les tags MLflow d'un modèle depuis le registre."""
    registry = load_model_registry()
    if model_key not in registry:
        raise ValueError(f"Modèle inconnu : '{model_key}'. Disponibles : {list(registry.keys())}")
    model = registry[model_key]
    return {
        "project": "CoEnergy",
        "model_id": model["id"],
        "model_type": model_key,
        "model_name": model["name"],
        "model_family": model["family"],
        "model_version": model["version"],
    }


# ---------------------------------------------------------------------------
# Tags d'environnement
# ---------------------------------------------------------------------------
def _runtime_environment_tags() -> dict[str, Any]:
    """Tags runtime Python/PyTorch/CUDA/MLflow, sans dépendance à Git."""

    import mlflow
    import torch

    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "mlflow_version": mlflow.__version__,
    }


def get_env_tags(
    project_root: str | Path | None = None,
    *,
    lineage_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tags d'environnement (provenance, python, torch, cuda, gpu, mlflow).

    La provenance provient de Git si ``.git`` est présent, sinon du manifeste
    ``SNAPSHOT_PROVENANCE.json``. En l'absence des deux, une erreur bloquante
    est levée : aucun fallback silencieux vers ``unversioned``.

    ``git_dirty`` conserve sa sémantique historique d'état de l'arbre de travail
    Git runtime. Sans Git, il vaut ``"unknown"`` (jamais ``"false"``) ; l'état
    du code source est porté séparément par ``source_tree_clean``.
    """

    from coenergy.lineage import resolve_provenance

    snapshot = lineage_snapshot or resolve_provenance(project_root=project_root, include_diff=False)
    dirty = snapshot.get("dirty")
    git_dirty = "unknown" if dirty is None else str(bool(dirty))
    tags: dict[str, Any] = {
        "git_commit": str(snapshot["commit"]),
        "git_parent_commit": str(snapshot["parent_commit"]),
        "git_branch": str(snapshot["branch"]),
        "git_dirty": git_dirty,
        "provenance_source": str(snapshot["provenance_source"]),
        "git_available": str(bool(snapshot["git_available"])),
        "git_history_included": str(bool(snapshot["git_history_included"])),
        "parent_verification": str(snapshot["parent_verification"]),
        "source_tree_clean": str(bool(snapshot["source_tree_clean"])),
    }
    tags.update(_runtime_environment_tags())
    return tags


# ---------------------------------------------------------------------------
# Configuration MLflow
# ---------------------------------------------------------------------------
def get_tracking_uri() -> str:
    """Lit l'URI absolu (surcharge explicite de profil d'exécution acceptée).

    ``COENERGY_MLFLOW_TRACKING_URI`` est posée uniquement par les scripts
    lorsqu'un profil d'exécution explicite (local/Kaggle) est sélectionné.
    Sans surcharge, le comportement historique de ``configs/mlflow.yaml`` est
    strictement conservé.
    """

    override = os.environ.get("COENERGY_MLFLOW_TRACKING_URI", "").strip()
    if override:
        return override
    return load_project_config().tracking.tracking_uri


def _sqlite_database_path(tracking_uri: str) -> Path | None:
    """Chemin fichier d'une URI SQLite SQLAlchemy (``sqlite:///...``)."""

    if not tracking_uri.startswith("sqlite:///"):
        return None
    raw = tracking_uri[len("sqlite:///"):]
    if raw in {"", ":memory:"}:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def configure_mlflow_environment(tracking_uri: str | None = None) -> dict[str, Any]:
    """Pose/valide l'environnement MLflow AVANT tout import ou accès au store.

    Centralise le backend et évite le recours à un import MLflow précoce dans
    les scripts. Retourne le rapport de validation du backend.
    """

    report = validate_mlflow_backend(tracking_uri)
    if report["backend"] == "file":
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    elif report["backend"] == "sqlite":
        path = _sqlite_database_path(report["tracking_uri"])
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
    return report


def validate_mlflow_backend(tracking_uri: str | None = None) -> dict[str, Any]:
    """Validation explicite du backend MLflow avant toute utilisation.

    Le backend fichier est autorisé uniquement via la variable locale au
    processus ``MLFLOW_ALLOW_FILE_STORE=true`` (posée ici avant le store).
    SQLite est le backend portable privilégié ; la variable fichier n'est pas
    modifiée pour SQLite.
    """

    uri = tracking_uri or get_tracking_uri()
    if not isinstance(uri, str) or not uri.strip():
        raise RuntimeError("URI de tracking MLflow vide.")
    is_file = uri.startswith("file:")
    if is_file:
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    backend = "file" if is_file else "sqlite" if uri.startswith("sqlite:") else "remote"
    allowed = os.environ.get("MLFLOW_ALLOW_FILE_STORE", "").lower() in {"1", "true", "yes"}
    if is_file and not allowed:
        raise RuntimeError(
            "Backend MLflow fichier refusé : MLFLOW_ALLOW_FILE_STORE doit valoir true "
            "dans ce processus."
        )
    return {
        "tracking_uri": uri,
        "backend": backend,
        "allow_file_store": bool(allowed),
    }


def get_artifact_root() -> str | None:
    """Racine d'artefacts MLflow (séparée du tracking SQLite), surchargable."""

    override = os.environ.get("COENERGY_MLFLOW_ARTIFACT_ROOT", "").strip()
    if override:
        if "://" in override:
            return override
        return Path(override).expanduser().resolve().as_uri()
    return load_project_config().tracking.artifact_root


def setup_mlflow(
    experiment_key: str = "sprint1_baselines",
    *,
    experiment_name: str | None = None,
):
    """Configure MLflow : validation backend + tracking URI + expérience.

    La configuration du backend et des variables d'environnement est faite
    avant le premier import de ``mlflow``. L'expérience est créée si nécessaire
    avec la racine d'artefacts configurée (``artifact_root``), ce qui découple
    les métadonnées SQLite des artefacts sur disque.
    """

    tracking = load_project_config().tracking
    backend = configure_mlflow_environment(get_tracking_uri())

    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(backend["tracking_uri"])
    client = MlflowClient(tracking_uri=backend["tracking_uri"])
    name = experiment_name or tracking.experiment_name(experiment_key)
    existing = client.get_experiment_by_name(name)
    if existing is None:
        artifact_root = get_artifact_root()
        kwargs: dict[str, Any] = {}
        if artifact_root:
            kwargs["artifact_location"] = artifact_root
        experiment_id = client.create_experiment(name, **kwargs)
    else:
        experiment_id = existing.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return mlflow


@contextmanager
def start_model_run(
    model_key: str,
    experiment_key: str = "sprint1_baselines",
    run_name: str | None = None,
    extra_tags: dict | None = None,
    *,
    experiment_name: str | None = None,
):
    """Context manager : démarre un run avec tags automatiques depuis le TOML.

    Exemple :
        with start_model_run("mlp") as run:
            mlflow.log_param("lr", 1e-3)
            mlflow.log_metric("val_mae_HLC", 8.2)
    """
    import mlflow

    setup_mlflow(experiment_key, experiment_name=experiment_name)

    tags: dict[str, Any] = {**get_model_tags(model_key), **get_env_tags()}
    tags.update(_protected_and_reserved(extra_tags, set(tags)))

    model_name = tags["model_name"]
    with mlflow.start_run(run_name=run_name or model_name) as run:
        mlflow.set_tags(tags)
        yield run


def _protected_and_reserved(extra_tags: dict | None, existing: set[str]) -> dict:
    """Valide et retourne ``extra_tags`` (refus des tags protégés et réservés)."""

    if not extra_tags:
        return {}
    protected = existing.intersection(extra_tags)
    if protected:
        raise ValueError(f"Tags protégés : {sorted(protected)}")
    reserved = {key for key in extra_tags if key.startswith("mlflow.")}
    if reserved:
        raise ValueError(f"Tags réservés MLflow : {sorted(reserved)}")
    return dict(extra_tags)


@contextmanager
def start_pipeline_run(
    experiment_key: str,
    run_name: str,
    extra_tags: dict | None = None,
):
    """Context manager pour un run de pipeline (sans modèle du registre).

    Utilisé par le Feature Engineering : mêmes garde-fous que
    :func:`start_model_run` (tags d'environnement, tags protégés/réservés),
    mais sans exiger une clé de modèle.
    """

    import mlflow

    setup_mlflow(experiment_key)

    tags: dict[str, Any] = get_env_tags()
    tags.update(_protected_and_reserved(extra_tags, set(tags)))
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        yield run


# ---------------------------------------------------------------------------
# Sérialisation des modèles
# ---------------------------------------------------------------------------
def log_model_pickle(model, artifact_path: str = "model", input_example=None):
    """Logge un modèle PyTorch avec pickle (accepte un batch de taille variable).

    Args:
        model : modèle PyTorch.
        artifact_path : nom de l'artefact dans le run (``name`` en MLflow 3).
        input_example : exemple d'entrée optionnel. Par défaut, tenseur
            ``(1, 2, 240)`` adapté aux modèles sur séries brutes. Pour un MLP
            sur features (M1), passer ``torch.randn(1, 30)``.
    """
    import mlflow
    import torch

    if input_example is None:
        input_example = torch.randn(1, 2, 240)

    parameters = inspect.signature(mlflow.pytorch.log_model).parameters
    keyword = "name" if "name" in parameters else "artifact_path"
    mlflow.pytorch.log_model(
        model,
        **{keyword: artifact_path},
        serialization_format="pickle",
        input_example=input_example,
    )


# ---------------------------------------------------------------------------
# Smoke test autonome (ne touche jamais le store du projet)
# ---------------------------------------------------------------------------
def run_smoke_test(
    tracking_uri: str | None = None,
    *,
    keep_run: bool = False,
) -> dict[str, Any]:
    """Vérifie de bout en bout que MLflow enregistre ET restitue.

    Le test est **indépendant de tout entraînement** et s'exécute par défaut
    dans un répertoire temporaire : le store du projet n'est jamais modifié.

    Args:
        tracking_uri : URI cible. Par défaut, un FileStore temporaire.
        keep_run : conserve le run créé (diagnostic manuel).

    Returns:
        dict avec ``run_id``, ``experiment_id``, ``checks`` et ``tracking_uri``.

    Raises:
        RuntimeError : si l'une des vérifications échoue.
    """
    temporary_dir: tempfile.TemporaryDirectory | None = None

    if tracking_uri is None:
        temporary_dir = tempfile.TemporaryDirectory(prefix="coenergy_mlflow_smoke_")
        tracking_uri = Path(temporary_dir.name).as_uri()

    configure_mlflow_environment(tracking_uri)
    import mlflow
    from mlflow.tracking import MlflowClient

    previous_uri = mlflow.get_tracking_uri()

    experiment_name = f"smoke_{uuid.uuid4().hex[:12]}"
    run_id: str | None = None
    experiment_id: str | None = None
    checks: dict[str, bool] = {}

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient()
        experiment_id = client.create_experiment(experiment_name)

        with tempfile.TemporaryDirectory(prefix="coenergy_smoke_artifact_") as artifact_dir:
            artifact = Path(artifact_dir) / "smoke_artifact.txt"
            artifact.write_text("coenergy smoke test\n", encoding="utf-8")

            with mlflow.start_run(experiment_id=experiment_id, run_name="smoke_run") as run:
                mlflow.log_param("smoke_param", 42)
                mlflow.log_metric("smoke_metric", 0.5)
                mlflow.set_tag("smoke_tag", "ok")
                mlflow.log_artifact(str(artifact))
                run_id = run.info.run_id

        stored = client.get_run(run_id)
        artifacts = client.list_artifacts(run_id)
        checks = {
            "experiment_created": stored.info.experiment_id == experiment_id,
            "param_retrieved": stored.data.params.get("smoke_param") == "42",
            "metric_retrieved": abs(stored.data.metrics.get("smoke_metric", -1.0) - 0.5) < 1e-12,
            "tag_retrieved": stored.data.tags.get("smoke_tag") == "ok",
            "artifact_retrieved": any(item.path == "smoke_artifact.txt" for item in artifacts),
        }
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise RuntimeError(f"Smoke test MLflow échoué : {failed}")

        return {
            "tracking_uri": tracking_uri,
            "experiment_id": experiment_id,
            "experiment_name": experiment_name,
            "run_id": run_id,
            "checks": checks,
        }
    finally:
        if not keep_run and experiment_id is not None:
            try:
                if run_id:
                    client.delete_run(run_id)
                client.delete_experiment(experiment_id)
            except Exception as exc:  # noqa: BLE001 - nettoyage best effort
                logging.getLogger(__name__).debug("Nettoyage smoke test ignoré : %s", exc)
        mlflow.set_tracking_uri(previous_uri)
        if temporary_dir is not None:
            temporary_dir.cleanup()


__all__ = [
    "REGISTRY_PATH",
    "configure_mlflow_environment",
    "get_artifact_root",
    "get_env_tags",
    "get_model_tags",
    "get_tracking_uri",
    "load_model_registry",
    "log_model_pickle",
    "run_smoke_test",
    "setup_mlflow",
    "start_model_run",
    "start_pipeline_run",
    "validate_mlflow_backend",
]
