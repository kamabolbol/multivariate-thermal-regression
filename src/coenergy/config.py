"""Configuration centralisée et validée du projet CoEnergy.

Ce module est l'unique point d'accès aux fichiers de configuration. Aucun
module métier ne doit lire un YAML directement.

Sources
-------
- ``configs/data.yaml``        : dimensions, splits, normalisation
- ``configs/features.yaml``    : famille et décompte des features
- ``configs/model.yaml``       : architecture M1
- ``configs/training.yaml``    : optimisation, loss, diagnostics
- ``configs/experiment.yaml``  : nommage des runs, artefacts obligatoires
- ``configs/mlflow.yaml``      : URI de tracking et noms d'expériences
- ``configs/model_registry.toml`` : identité des modèles (via ``tracking``)

Le chargement est mis en cache (``lru_cache``) : un processus lit la
configuration une fois. Utiliser :func:`reload_project_config` après une
modification à chaud (tests, notebooks).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from coenergy.data.schema import (
    DEFAULT_SEED,
    HB_LABELS,
    N_INPUT_CHANNELS,
    N_PER_BATCH,
    TARGET_LABELS,
    TEST_BATCHES,
    TRAIN_BATCHES,
    VAL_BATCHES,
    T,
)
from coenergy.features.schema import FEATURE_COUNT as _SCHEMA_FEATURE_COUNT
from coenergy.features.schema import FEATURE_NAMES as _SCHEMA_FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

DATA_CONFIG_PATH = CONFIG_DIR / "data.yaml"
FEATURES_CONFIG_PATH = CONFIG_DIR / "features.yaml"
MODEL_CONFIG_PATH = CONFIG_DIR / "model.yaml"
TRAINING_CONFIG_PATH = CONFIG_DIR / "training.yaml"
EXPERIMENT_CONFIG_PATH = CONFIG_DIR / "experiment.yaml"
MLFLOW_CONFIG_PATH = CONFIG_DIR / "mlflow.yaml"


class ConfigError(ValueError):
    """Configuration absente, invalide ou incohérente avec le contrat de données."""


# ---------------------------------------------------------------------------
# Lecture YAML
# ---------------------------------------------------------------------------
def load_yaml(path: str | Path) -> dict[str, Any]:
    """Charge un YAML et vérifie que la racine est un mapping.

    Raises:
        ConfigError: fichier absent, YAML invalide ou racine non-mapping.
    """

    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML invalide dans {path} : {exc}") from exc
    if not isinstance(content, dict):
        raise ConfigError(f"{path} doit contenir un mapping YAML en racine.")
    return content


def _require(mapping: Any, keys: tuple[str, ...], context: str) -> dict[str, Any]:
    if not isinstance(mapping, dict):
        raise ConfigError(f"{context} doit être un mapping.")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigError(f"Clés manquantes dans {context} : {missing}")
    return mapping


def _get(mapping: dict[str, Any], dotted: str, context: str) -> Any:
    node: Any = mapping
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Clé absente : '{dotted}' dans {context}")
        node = node[part]
    return node


# ---------------------------------------------------------------------------
# Structures typées
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NormalizationConfig:
    method: str
    ddof: int
    epsilon: float
    fit_on: str
    inputs: dict[str, Any]
    targets: dict[str, Any]


@dataclass(frozen=True)
class DataConfig:
    project: str
    sprint: str
    dataset_version: str
    split_version: str
    batch_dir: Path
    n_per_batch: int
    sequence_length: int
    input_channels: list[str]
    input_dim: int
    target_labels: list[str]
    hb_labels: list[str]
    cdt_labels: list[str]
    active_solicitation: list[str]
    train_batch_ids: list[int]
    val_batch_ids: list[int]
    test_batch_ids: list[int]
    test_used_in_sprint_1: bool
    normalization: NormalizationConfig

    @property
    def all_batch_ids(self) -> list[int]:
        return sorted(self.train_batch_ids + self.val_batch_ids + self.test_batch_ids)


@dataclass(frozen=True)
class FeatureFamilyConfig:
    channels: list[str]
    per_channel: list[str]
    count_per_channel: int
    total: int


@dataclass(frozen=True)
class FeaturesConfig:
    feature_version: str
    feature_count: int
    statistical: FeatureFamilyConfig
    temporal: FeatureFamilyConfig
    heating: FeatureFamilyConfig
    physical: FeatureFamilyConfig
    conventions: dict[str, Any]

    @property
    def families(self) -> tuple[FeatureFamilyConfig, ...]:
        return (self.statistical, self.temporal, self.heating, self.physical)

    @property
    def feature_names(self) -> list[str]:
        """Noms canoniques : ``<canal>__<feature>`` dans l'ordre déclaré."""

        names: list[str] = []
        for family in self.families:
            for channel in family.channels:
                for feature in family.per_channel:
                    names.append(f"{channel}__{feature}")
        return names


@dataclass(frozen=True)
class ModelConfig:
    name: str
    family: str
    version: str
    input_dim: int
    hidden_dim: int
    embedding_dim: int
    activation: str
    heads: dict[str, Any]
    output_order: list[str]


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    batch_size: int
    optimizer: str
    lr: float
    weight_decay: float
    epochs: int
    patience: int
    grad_clip: float
    scheduler: str
    scheduler_factor: float
    scheduler_patience: int
    device: str
    deterministic: bool
    loss_name: str
    loss_beta: float
    loss_weights: dict[str, float]
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class ExperimentConfig:
    run_naming: dict[str, str]
    tags: dict[str, Any]
    paths: dict[str, str]
    mandatory_artifacts: list[str]
    tracking_source: str


@dataclass(frozen=True)
class TrackingConfig:
    tracking_uri: str
    experiments: dict[str, str]
    artifact_root: str | None = None

    def experiment_name(self, key: str) -> str:
        """Traduit une clé courte (``sprint1_mlp``) en nom MLflow."""

        try:
            return self.experiments[key]
        except KeyError as exc:
            raise ConfigError(
                f"Expérience inconnue : '{key}'. Disponibles : {sorted(self.experiments)}"
            ) from exc

    def key_for_name(self, name: str) -> str:
        for key, value in self.experiments.items():
            if value == name:
                return key
        raise ConfigError(f"Nom d'expérience inconnu : '{name}'")


@dataclass(frozen=True)
class ProjectConfig:
    data: DataConfig
    features: FeaturesConfig
    model: ModelConfig
    training: TrainingConfig
    experiment: ExperimentConfig
    tracking: TrackingConfig
    loaded_at: str


# ---------------------------------------------------------------------------
# Constructeurs unitaires
# ---------------------------------------------------------------------------
def load_data_config(path: str | Path = DATA_CONFIG_PATH) -> DataConfig:
    raw = load_yaml(path)
    context = str(path)
    _require(raw, ("project", "sprint", "dataset_version", "split_version", "data"), context)
    data = _require(
        raw["data"],
        (
            "batch_dir",
            "n_per_batch",
            "sequence_length",
            "input_channels",
            "input_dim",
            "target_labels",
            "hb_labels",
            "cdt_labels",
            "active_solicitation",
            "train_batch_ids",
            "val_batch_ids",
            "test_batch_ids",
            "test_used_in_sprint_1",
        ),
        f"{context}:data",
    )
    norm = _require(
        raw.get("normalization", {}),
        ("method", "ddof", "epsilon", "fit_on", "inputs", "targets"),
        f"{context}:normalization",
    )
    batch_dir = Path(data["batch_dir"])
    if not batch_dir.is_absolute():
        batch_dir = PROJECT_ROOT / batch_dir
    return DataConfig(
        project=str(raw["project"]),
        sprint=str(raw["sprint"]),
        dataset_version=str(raw["dataset_version"]),
        split_version=str(raw["split_version"]),
        batch_dir=batch_dir,
        n_per_batch=int(data["n_per_batch"]),
        sequence_length=int(data["sequence_length"]),
        input_channels=list(data["input_channels"]),
        input_dim=int(data["input_dim"]),
        target_labels=list(data["target_labels"]),
        hb_labels=list(data["hb_labels"]),
        cdt_labels=list(data["cdt_labels"]),
        active_solicitation=list(data["active_solicitation"]),
        train_batch_ids=[int(value) for value in data["train_batch_ids"]],
        val_batch_ids=[int(value) for value in data["val_batch_ids"]],
        test_batch_ids=[int(value) for value in data["test_batch_ids"]],
        test_used_in_sprint_1=bool(data["test_used_in_sprint_1"]),
        normalization=NormalizationConfig(
            method=str(norm["method"]),
            ddof=int(norm["ddof"]),
            epsilon=float(norm["epsilon"]),
            fit_on=str(norm["fit_on"]),
            inputs=dict(norm["inputs"]),
            targets=dict(norm["targets"]),
        ),
    )


def _load_feature_family(raw: dict[str, Any], name: str, context: str) -> FeatureFamilyConfig:
    family = _require(
        raw.get(name, {}),
        ("channels", "per_channel", "count_per_channel", "total"),
        f"{context}:{name}",
    )
    channels = list(family["channels"])
    per_channel = list(family["per_channel"])
    count = int(family["count_per_channel"])
    total = int(family["total"])
    if count != len(per_channel):
        raise ConfigError(
            f"{context}:{name}.count_per_channel={count} incohérent avec "
            f"per_channel ({len(per_channel)} entrées)"
        )
    if total != count * len(channels):
        raise ConfigError(
            f"{context}:{name}.total={total} incohérent avec "
            f"{count} × {len(channels)} canaux = {count * len(channels)}"
        )
    return FeatureFamilyConfig(
        channels=channels,
        per_channel=per_channel,
        count_per_channel=count,
        total=total,
    )


def load_features_config(path: str | Path = FEATURES_CONFIG_PATH) -> FeaturesConfig:
    raw = load_yaml(path)
    context = str(path)
    _require(
        raw,
        ("feature_version", "feature_count", "statistical", "temporal", "heating", "physical"),
        context,
    )
    statistical = _load_feature_family(raw, "statistical", context)
    temporal = _load_feature_family(raw, "temporal", context)
    heating = _load_feature_family(raw, "heating", context)
    physical = _load_feature_family(raw, "physical", context)
    feature_count = int(raw["feature_count"])
    total = statistical.total + temporal.total + heating.total + physical.total
    if feature_count != total:
        raise ConfigError(f"{context}:feature_count={feature_count} ≠ somme des familles = {total}")
    return FeaturesConfig(
        feature_version=str(raw["feature_version"]),
        feature_count=feature_count,
        statistical=statistical,
        temporal=temporal,
        heating=heating,
        physical=physical,
        conventions=dict(raw.get("conventions", {})),
    )


def load_model_config(path: str | Path = MODEL_CONFIG_PATH) -> ModelConfig:
    raw = load_yaml(path)
    context = str(path)
    model = _require(
        raw.get("model", {}),
        (
            "name",
            "family",
            "version",
            "input_dim",
            "hidden_dim",
            "embedding_dim",
            "activation",
            "heads",
            "output_order",
        ),
        f"{context}:model",
    )
    return ModelConfig(
        name=str(model["name"]),
        family=str(model["family"]),
        version=str(model["version"]),
        input_dim=int(model["input_dim"]),
        hidden_dim=int(model["hidden_dim"]),
        embedding_dim=int(model["embedding_dim"]),
        activation=str(model["activation"]),
        heads=dict(model["heads"]),
        output_order=list(model["output_order"]),
    )


def _parse_training_config(raw: dict[str, Any], context: str) -> TrainingConfig:
    _require(raw, ("seed", "data", "training", "loss"), context)
    data = _require(raw["data"], ("batch_size",), f"{context}:data")
    training = _require(
        raw["training"],
        (
            "optimizer",
            "lr",
            "weight_decay",
            "epochs",
            "patience",
            "grad_clip",
            "scheduler",
            "scheduler_factor",
            "scheduler_patience",
            "device",
            "deterministic",
        ),
        f"{context}:training",
    )
    loss = _require(raw["loss"], ("name", "beta", "weights"), f"{context}:loss")
    return TrainingConfig(
        seed=int(raw["seed"]),
        batch_size=int(data["batch_size"]),
        optimizer=str(training["optimizer"]),
        lr=float(training["lr"]),
        weight_decay=float(training["weight_decay"]),
        epochs=int(training["epochs"]),
        patience=int(training["patience"]),
        grad_clip=float(training["grad_clip"]),
        scheduler=str(training["scheduler"]),
        scheduler_factor=float(training["scheduler_factor"]),
        scheduler_patience=int(training["scheduler_patience"]),
        device=str(training["device"]),
        deterministic=bool(training["deterministic"]),
        loss_name=str(loss["name"]),
        loss_beta=float(loss["beta"]),
        loss_weights={key: float(value) for key, value in loss["weights"].items()},
        diagnostics=dict(raw.get("diagnostics", {})),
    )


def load_training_config(path: str | Path = TRAINING_CONFIG_PATH) -> TrainingConfig:
    return _parse_training_config(load_yaml(path), str(path))


def load_experiment_config(path: str | Path = EXPERIMENT_CONFIG_PATH) -> ExperimentConfig:
    raw = load_yaml(path)
    context = str(path)
    _require(
        raw,
        ("run_naming", "tags", "paths", "mandatory_artifacts", "tracking"),
        context,
    )
    tracking = _require(raw["tracking"], ("source",), f"{context}:tracking")
    return ExperimentConfig(
        run_naming=dict(raw["run_naming"]),
        tags=dict(raw["tags"]),
        paths=dict(raw["paths"]),
        mandatory_artifacts=[str(item) for item in raw["mandatory_artifacts"]],
        tracking_source=str(tracking["source"]),
    )


def _resolve_tracking_uri(uri: str, context: str) -> str:
    """Résout l'URI de tracking de façon portable.

    Accepte :

    - ``file:///chemin/absolu`` ou un chemin relatif au projet (ex. ``mlruns``) ;
    - ``sqlite:///chemin/relatif.db`` ou ``sqlite:////chemin/absolu.db``
      (SQLite est le backend par défaut recommandé) ;
    - toute autre URI distante explicite (conservée telle quelle).
    """

    if uri.startswith("sqlite:///"):
        raw_path = uri[len("sqlite:///"):]
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        resolved = path.resolve()
        # SQLAlchemy attend sqlite:////chemin/absolu (4 slashes) pour un
        # chemin absolu POSIX.
        return f"sqlite:///{resolved.as_posix()}"
    if uri.startswith("file:///"):
        path = Path(uri.removeprefix("file://"))
    elif "://" in uri:
        return uri
    else:
        path = Path(uri).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    return path.resolve().as_uri()


def _resolve_artifact_root(value: Any, context: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}:artifact_root doit être un chemin non vide.")
    if "://" in value:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve().as_uri()


def load_tracking_config(path: str | Path = MLFLOW_CONFIG_PATH) -> TrackingConfig:
    raw = load_yaml(path)
    context = str(path)
    _require(raw, ("tracking_uri", "experiments"), context)
    uri = str(raw["tracking_uri"])
    experiments = raw["experiments"]
    if not isinstance(experiments, dict) or not experiments:
        raise ConfigError(f"{context}:experiments doit être un mapping non vide.")
    names = [str(value) for value in experiments.values()]
    if len(names) != len(set(names)):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise ConfigError(f"{context}: noms d'expériences dupliqués : {duplicates}")
    return TrackingConfig(
        tracking_uri=_resolve_tracking_uri(uri, context),
        experiments={str(key): str(value) for key, value in experiments.items()},
        artifact_root=_resolve_artifact_root(raw.get("artifact_root"), context),
    )


# ---------------------------------------------------------------------------
# Configuration M2 (CNN1D sur séries brutes)
# ---------------------------------------------------------------------------
M2_DEFAULT_CONFIG_PATH = CONFIG_DIR / "models" / "m2_cnn1d.yaml"
M2_100E_CONFIG_PATH = CONFIG_DIR / "models" / "m2_cnn1d_100e.yaml"


@dataclass(frozen=True)
class M2ModelConfig:
    key: str
    input_channels: int
    sequence_length: int
    conv_channels: tuple[int, ...]
    kernels: tuple[int, ...]
    paddings: tuple[int, ...]
    pool_sizes: tuple[int | None, ...]
    activation: str
    dropout: float
    output_dim: int
    hb_dim: int
    cdt_dim: int
    output_activation: str
    hlc_reconstruction: str

    def model_kwargs(self) -> dict[str, Any]:
        """Arguments transmis à ``ThermalCNN1D`` (hors moyennes de têtes)."""

        return {
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "conv_channels": self.conv_channels,
            "kernels": self.kernels,
            "paddings": self.paddings,
            "pool_sizes": self.pool_sizes,
            "activation": self.activation,
            "dropout": self.dropout,
            "hb_dim": self.hb_dim,
            "cdt_dim": self.cdt_dim,
        }


@dataclass(frozen=True)
class M2DataConfig:
    dataset_id: str
    dataset_version: str
    split_name: str
    train_batch_ids: list[int]
    val_batch_ids: list[int]
    test_batch_ids: list[int]


@dataclass(frozen=True)
class M2NormalizationConfig:
    method: str
    fit_on: str
    ddof: int
    epsilon: float


@dataclass(frozen=True)
class M2Config:
    model: M2ModelConfig
    data: M2DataConfig
    training: TrainingConfig
    normalization: M2NormalizationConfig
    checkpoint_root: Path
    save_last: bool
    mlflow_experiment_name: str
    default_run_name: str
    source_path: str


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_m2_config(path: str | Path = M2_DEFAULT_CONFIG_PATH) -> M2Config:
    """Charge et valide la configuration M2 (CNN1D sur séries brutes).

    Le schéma du bloc entraînement reprend celui de ``configs/training.yaml``
    (clés ``seed``, ``data.batch_size``, ``training``, ``loss``) via
    :func:`_parse_training_config`. Les dimensions et les splits sont validés
    contre le contrat :mod:`coenergy.data.schema`.
    """

    source = Path(path)
    raw = load_yaml(source)
    context = str(source)
    _require(
        raw,
        ("seed", "data", "model", "training", "loss", "normalization", "checkpointing", "mlflow"),
        context,
    )

    model = _require(
        raw["model"],
        (
            "key",
            "input_channels",
            "sequence_length",
            "conv_channels",
            "kernels",
            "paddings",
            "pool_sizes",
            "activation",
            "dropout",
            "output_dim",
            "hb_dim",
            "cdt_dim",
            "output_activation",
            "hlc_reconstruction",
        ),
        f"{context}:model",
    )
    conv_channels = tuple(int(value) for value in model["conv_channels"])
    kernels = tuple(int(value) for value in model["kernels"])
    paddings = tuple(int(value) for value in model["paddings"])
    pool_sizes = tuple(None if value is None else int(value) for value in model["pool_sizes"])
    if str(model["key"]) != "cnn1d":
        raise ConfigError(f"{context}:model.key doit valoir 'cnn1d'.")
    if int(model["input_channels"]) != N_INPUT_CHANNELS:
        raise ConfigError(
            f"{context}:model.input_channels={model['input_channels']} ≠ {N_INPUT_CHANNELS}."
        )
    if int(model["sequence_length"]) != T:
        raise ConfigError(f"{context}:model.sequence_length={model['sequence_length']} ≠ T={T}.")
    if not conv_channels or not (
        len(conv_channels) == len(kernels) == len(paddings) == len(pool_sizes)
    ):
        raise ConfigError(
            f"{context}:model: conv_channels, kernels, paddings et pool_sizes "
            "doivent avoir la même longueur non nulle."
        )
    if any(value <= 0 for value in conv_channels) or any(
        value <= 0 or value % 2 == 0 for value in kernels
    ):
        raise ConfigError(f"{context}:model: canaux > 0 et noyaux impairs positifs requis.")
    if int(model["output_dim"]) != len(TARGET_LABELS):
        raise ConfigError(
            f"{context}:model.output_dim={model['output_dim']} ≠ {len(TARGET_LABELS)}."
        )
    if int(model["hb_dim"]) != 2 or int(model["cdt_dim"]) != 3:
        raise ConfigError(f"{context}:model: hb_dim=2 et cdt_dim=3 requis.")
    if str(model["output_activation"]) != "softplus":
        raise ConfigError(f"{context}:model.output_activation doit valoir 'softplus'.")
    if str(model["hlc_reconstruction"]) != "HLC = HLC_mit + HLC_ext":
        raise ConfigError(
            f"{context}:model.hlc_reconstruction doit valoir 'HLC = HLC_mit + HLC_ext'."
        )

    data = _require(
        raw["data"],
        (
            "dataset_id",
            "dataset_version",
            "split_name",
            "train_batch_ids",
            "val_batch_ids",
            "test_batch_ids",
        ),
        f"{context}:data",
    )
    train_ids = [int(value) for value in data["train_batch_ids"]]
    val_ids = [int(value) for value in data["val_batch_ids"]]
    test_ids = [int(value) for value in data["test_batch_ids"]]
    if train_ids != TRAIN_BATCHES or val_ids != VAL_BATCHES or test_ids != TEST_BATCHES:
        raise ConfigError(
            f"{context}:data: les splits doivent être exactement "
            f"train={TRAIN_BATCHES}, validation={VAL_BATCHES}, test={TEST_BATCHES}."
        )

    normalization = _require(
        raw["normalization"], ("method", "fit_on", "ddof", "epsilon"), f"{context}:normalization"
    )
    if str(normalization["method"]) != "standard":
        raise ConfigError(f"{context}:normalization.method doit valoir 'standard'.")
    if str(normalization["fit_on"]) != "train_only":
        raise ConfigError(f"{context}:normalization.fit_on doit valoir 'train_only'.")
    if float(normalization["epsilon"]) <= 0:
        raise ConfigError(f"{context}:normalization.epsilon doit être > 0.")

    checkpointing = _require(
        raw["checkpointing"], ("root", "save_last"), f"{context}:checkpointing"
    )
    mlflow_raw = _require(raw["mlflow"], ("experiment_name", "run_name"), f"{context}:mlflow")
    if not str(mlflow_raw["experiment_name"]).strip():
        raise ConfigError(f"{context}:mlflow.experiment_name ne doit pas être vide.")

    training = _parse_training_config(raw, context)
    if training.seed < 0 or training.batch_size <= 0 or training.epochs <= 0:
        raise ConfigError(f"{context}: seed >= 0, batch_size > 0 et epochs > 0 requis.")
    if training.patience < 0:
        raise ConfigError(f"{context}: training.patience doit être >= 0.")
    unknown_loss_keys = set(training.loss_weights) - {"HLC", "Hb", "CDT"}
    if unknown_loss_keys:
        raise ConfigError(
            f"{context}:loss.weights contient des clés inconnues : {sorted(unknown_loss_keys)}"
        )

    return M2Config(
        model=M2ModelConfig(
            key=str(model["key"]),
            input_channels=int(model["input_channels"]),
            sequence_length=int(model["sequence_length"]),
            conv_channels=conv_channels,
            kernels=kernels,
            paddings=paddings,
            pool_sizes=pool_sizes,
            activation=str(model["activation"]),
            dropout=float(model["dropout"]),
            output_dim=int(model["output_dim"]),
            hb_dim=int(model["hb_dim"]),
            cdt_dim=int(model["cdt_dim"]),
            output_activation=str(model["output_activation"]),
            hlc_reconstruction=str(model["hlc_reconstruction"]),
        ),
        data=M2DataConfig(
            dataset_id=str(data["dataset_id"]),
            dataset_version=str(data["dataset_version"]),
            split_name=str(data["split_name"]),
            train_batch_ids=train_ids,
            val_batch_ids=val_ids,
            test_batch_ids=test_ids,
        ),
        training=training,
        normalization=M2NormalizationConfig(
            method=str(normalization["method"]),
            fit_on=str(normalization["fit_on"]),
            ddof=int(normalization["ddof"]),
            epsilon=float(normalization["epsilon"]),
        ),
        checkpoint_root=_resolve_project_path(checkpointing["root"]),
        save_last=bool(checkpointing["save_last"]),
        mlflow_experiment_name=str(mlflow_raw["experiment_name"]),
        default_run_name=str(mlflow_raw["run_name"]),
        source_path=str(source),
    )


# ---------------------------------------------------------------------------
# Configuration générique séries (M3 GRU, M4 CNN1D-GRU, futurs modèles)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeriesModelConfig:
    """Configuration modèle générique ; ``kwargs`` est filtré par la factory."""

    key: str
    input_layout: str
    kwargs: dict[str, Any]

    def model_kwargs(self) -> dict[str, Any]:
        return dict(self.kwargs)


@dataclass(frozen=True)
class SeriesDataConfig:
    dataset_id: str
    dataset_version: str
    split_name: str
    split_manifest: Path
    test_batch_ids: list[int]
    batch_size: int


@dataclass(frozen=True)
class SeriesConfig:
    model: SeriesModelConfig
    data: SeriesDataConfig
    training: TrainingConfig
    normalization: M2NormalizationConfig
    checkpoint_root: Path
    save_last: bool
    mlflow_experiment_name: str
    default_run_name: str
    source_path: str
    execution_environment: str = "local"
    resource_policy: dict[str, Any] = field(default_factory=dict)


_SERIES_MODEL_CONTROL_KEYS = {
    "key",
    "input_layout",
    "output_dim",
    "output_activation",
    "hlc_reconstruction",
}


def load_series_config(path: str | Path) -> SeriesConfig:
    """Charge une configuration de modèle séries sur split interne 1–28.

    Les configs M2 historiques restent chargées par :func:`load_m2_config` ;
    ce parseur générique ne relâche aucune contrainte M2 et n'accepte que des
    manifestes de split interne 1–28 (29–40 refusés).
    """

    source = Path(path)
    raw = load_yaml(source)
    context = str(source)
    _require(
        raw,
        ("seed", "data", "model", "training", "loss", "normalization", "checkpointing", "mlflow"),
        context,
    )
    model_raw = _require(raw["model"], ("key",), f"{context}:model")
    model_key = str(model_raw["key"])
    from coenergy.models.registry import RegistryError, get_model_record

    try:
        record = get_model_record(model_key)
    except RegistryError as exc:
        raise ConfigError(f"{context}:model.key inconnu : {model_key!r}.") from exc
    if not record.implemented:
        raise ConfigError(f"{context}:model.key={model_key!r} déclaré mais non implémenté.")
    default_layout = "NTC" if model_key in {"gru", "lstm"} else "NCT"
    input_layout = str(model_raw.get("input_layout", default_layout)).upper()
    if input_layout not in {"NCT", "NTC"}:
        raise ConfigError(f"{context}:model.input_layout doit valoir NCT ou NTC.")
    if model_key in {"gru", "lstm"} and input_layout != "NTC":
        raise ConfigError(f"{context}:model.input_layout='NTC' requis pour {model_key}.")
    if model_key in {"cnn1d", "cnn_gru"} and input_layout != "NCT":
        raise ConfigError(f"{context}:model.input_layout='NCT' requis pour {model_key}.")
    if "input_channels" in model_raw and int(model_raw["input_channels"]) != N_INPUT_CHANNELS:
        raise ConfigError(f"{context}:model.input_channels doit valoir {N_INPUT_CHANNELS}.")
    if "sequence_length" in model_raw and int(model_raw["sequence_length"]) != T:
        raise ConfigError(f"{context}:model.sequence_length doit valoir {T}.")
    if "output_dim" in model_raw and int(model_raw["output_dim"]) != len(TARGET_LABELS):
        raise ConfigError(f"{context}:model.output_dim doit valoir {len(TARGET_LABELS)}.")
    if "hb_dim" in model_raw and int(model_raw["hb_dim"]) != 2:
        raise ConfigError(f"{context}:model.hb_dim doit valoir 2.")
    if "cdt_dim" in model_raw and int(model_raw["cdt_dim"]) != 3:
        raise ConfigError(f"{context}:model.cdt_dim doit valoir 3.")
    if "output_activation" in model_raw and str(model_raw["output_activation"]) != "softplus":
        raise ConfigError(f"{context}:model.output_activation doit valoir 'softplus'.")
    if (
        "hlc_reconstruction" in model_raw
        and str(model_raw["hlc_reconstruction"]) != "HLC = HLC_mit + HLC_ext"
    ):
        raise ConfigError(
            f"{context}:model.hlc_reconstruction doit valoir 'HLC = HLC_mit + HLC_ext'."
        )
    kwargs = {
        str(key): value
        for key, value in model_raw.items()
        if key not in _SERIES_MODEL_CONTROL_KEYS
    }
    if "dropout" in kwargs and not 0.0 <= float(kwargs["dropout"]) < 1.0:
        raise ConfigError(f"{context}:model.dropout doit appartenir à [0, 1[.")

    data_raw = _require(
        raw["data"],
        ("dataset_id", "dataset_version", "split_name", "split_manifest", "batch_size"),
        f"{context}:data",
    )
    manifest_path = _resolve_project_path(data_raw["split_manifest"])
    if not manifest_path.is_file():
        raise ConfigError(f"{context}:data.split_manifest introuvable : {manifest_path}")
    test_ids = [int(value) for value in data_raw.get("test_batch_ids", TEST_BATCHES)]
    if test_ids != TEST_BATCHES:
        raise ConfigError(
            f"{context}:data.test_batch_ids doit rester {TEST_BATCHES} (jamais utilisés)."
        )
    if int(data_raw["batch_size"]) <= 0:
        raise ConfigError(f"{context}:data.batch_size doit être > 0.")

    normalization = _require(
        raw["normalization"], ("method", "fit_on", "ddof", "epsilon"), f"{context}:normalization"
    )
    if str(normalization["method"]) != "standard":
        raise ConfigError(f"{context}:normalization.method doit valoir 'standard'.")
    if str(normalization["fit_on"]) != "train_only":
        raise ConfigError(f"{context}:normalization.fit_on doit valoir 'train_only'.")
    if float(normalization["epsilon"]) <= 0:
        raise ConfigError(f"{context}:normalization.epsilon doit être > 0.")

    checkpointing = _require(
        raw["checkpointing"], ("root", "save_last"), f"{context}:checkpointing"
    )
    mlflow_raw = _require(raw["mlflow"], ("experiment_name", "run_name"), f"{context}:mlflow")
    if not str(mlflow_raw["experiment_name"]).strip() or not str(mlflow_raw["run_name"]).strip():
        raise ConfigError(f"{context}:mlflow.experiment_name/run_name ne doivent pas être vides.")

    training = _parse_training_config(raw, context)
    if training.seed < 0 or training.batch_size <= 0 or training.epochs <= 0:
        raise ConfigError(f"{context}: seed >= 0, batch_size > 0 et epochs > 0 requis.")
    if training.patience < 0:
        raise ConfigError(f"{context}: training.patience doit être >= 0.")
    unknown_loss_keys = set(training.loss_weights) - {"HLC", "Hb", "CDT"}
    if unknown_loss_keys:
        raise ConfigError(
            f"{context}:loss.weights contient des clés inconnues : {sorted(unknown_loss_keys)}"
        )
    execution = raw.get("execution", {})
    if execution is None:
        execution = {}
    if not isinstance(execution, dict):
        raise ConfigError(f"{context}:execution doit être un mapping.")
    environment = str(execution.get("environment", "local")).lower()
    if environment not in {"local", "kaggle"}:
        raise ConfigError(f"{context}:execution.environment doit valoir 'local' ou 'kaggle'.")
    resource_policy = {
        str(key): value
        for key, value in execution.items()
        if key != "environment"
    }
    return SeriesConfig(
        model=SeriesModelConfig(key=model_key, input_layout=input_layout, kwargs=kwargs),
        data=SeriesDataConfig(
            dataset_id=str(data_raw["dataset_id"]),
            dataset_version=str(data_raw["dataset_version"]),
            split_name=str(data_raw["split_name"]),
            split_manifest=manifest_path,
            test_batch_ids=test_ids,
            batch_size=int(data_raw["batch_size"]),
        ),
        training=training,
        normalization=M2NormalizationConfig(
            method=str(normalization["method"]),
            fit_on=str(normalization["fit_on"]),
            ddof=int(normalization["ddof"]),
            epsilon=float(normalization["epsilon"]),
        ),
        checkpoint_root=_resolve_project_path(checkpointing["root"]),
        save_last=bool(checkpointing["save_last"]),
        mlflow_experiment_name=str(mlflow_raw["experiment_name"]),
        default_run_name=str(mlflow_raw["run_name"]),
        source_path=str(source),
        execution_environment=environment,
        resource_policy=resource_policy,
    )


# ---------------------------------------------------------------------------
# Validation de cohérence inter-fichiers
# ---------------------------------------------------------------------------
def validate_consistency(
    data: DataConfig,
    features: FeaturesConfig,
    model: ModelConfig,
    training: TrainingConfig,
    experiment: ExperimentConfig,
    tracking: TrackingConfig,
) -> None:
    """Vérifie que les six configurations racontent la même histoire.

    Toute divergence est une ``ConfigError`` : mieux vaut échouer au
    démarrage que produire un run silencieusement faux.
    """

    problems: list[str] = []

    # --- Contrat de données -------------------------------------------------
    if data.n_per_batch != N_PER_BATCH:
        problems.append(f"n_per_batch={data.n_per_batch} ≠ schema N_PER_BATCH={N_PER_BATCH}")
    if data.sequence_length != T:
        problems.append(f"sequence_length={data.sequence_length} ≠ schema T={T}")
    if data.input_dim != N_INPUT_CHANNELS:
        problems.append(f"input_dim={data.input_dim} ≠ schema N_INPUT_CHANNELS={N_INPUT_CHANNELS}")
    if data.target_labels != TARGET_LABELS:
        problems.append(f"target_labels={data.target_labels} ≠ schema TARGET_LABELS")
    if data.hb_labels != HB_LABELS:
        problems.append(f"hb_labels={data.hb_labels} ≠ schema HB_LABELS={HB_LABELS}")
    if data.train_batch_ids != TRAIN_BATCHES:
        problems.append("train_batch_ids divergent de schema.TRAIN_BATCHES")
    if data.val_batch_ids != VAL_BATCHES:
        problems.append("val_batch_ids divergent de schema.VAL_BATCHES")
    if data.test_batch_ids != TEST_BATCHES:
        problems.append("test_batch_ids divergent de schema.TEST_BATCHES")
    if data.test_used_in_sprint_1:
        problems.append("test_used_in_sprint_1=true interdit pendant le Sprint 1")

    splits = (set(data.train_batch_ids), set(data.val_batch_ids), set(data.test_batch_ids))
    if splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2]:
        problems.append("les splits train/validation/test ne sont pas disjoints")

    # --- Features ⇄ modèle --------------------------------------------------
    family_total = sum(family.total for family in features.families)
    if features.feature_count != family_total:
        problems.append(
            f"feature_count={features.feature_count} ≠ somme des familles={family_total}"
        )
    if features.feature_count != _SCHEMA_FEATURE_COUNT:
        problems.append(
            f"features.yaml feature_count={features.feature_count} ≠ "
            f"features.schema FEATURE_COUNT={_SCHEMA_FEATURE_COUNT}"
        )
    if features.feature_names != list(_SCHEMA_FEATURE_NAMES):
        problems.append(
            "features.yaml et features.schema déclarent des listes de features différentes"
        )
    if model.input_dim != features.feature_count:
        problems.append(
            f"model.input_dim={model.input_dim} ≠ feature_count={features.feature_count}"
        )
    if model.output_order != TARGET_LABELS:
        problems.append(f"model.output_order={model.output_order} ≠ TARGET_LABELS")

    # --- Entraînement ------------------------------------------------------
    if training.seed != DEFAULT_SEED:
        problems.append(f"training.seed={training.seed} ≠ schema DEFAULT_SEED={DEFAULT_SEED}")
    unknown_loss_keys = set(training.loss_weights) - {"HLC", "Hb", "CDT"}
    if unknown_loss_keys:
        problems.append(f"loss.weights contient des clés inconnues : {sorted(unknown_loss_keys)}")

    # --- Tracking ⇄ expériences --------------------------------------------
    source = Path(experiment.tracking_source)
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    if not source.is_file():
        problems.append(f"experiment.tracking.source introuvable : {source}")
    elif source.resolve() != MLFLOW_CONFIG_PATH.resolve():
        problems.append(
            f"experiment.tracking.source doit pointer vers configs/mlflow.yaml (reçu {source})"
        )
    if not tracking.experiments:
        problems.append("aucune expérience MLflow déclarée")

    if problems:
        details = "\n".join(f"  - {problem}" for problem in problems)
        raise ConfigError(f"Incohérences de configuration :\n{details}")


# ---------------------------------------------------------------------------
# Agrégat
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_project_config() -> ProjectConfig:
    """Charge, valide et met en cache l'ensemble de la configuration."""

    data = load_data_config()
    features = load_features_config()
    model = load_model_config()
    training = load_training_config()
    experiment = load_experiment_config()
    tracking = load_tracking_config()
    validate_consistency(data, features, model, training, experiment, tracking)
    return ProjectConfig(
        data=data,
        features=features,
        model=model,
        training=training,
        experiment=experiment,
        tracking=tracking,
        loaded_at=datetime.now(UTC).isoformat(),
    )


def reload_project_config() -> ProjectConfig:
    """Vide le cache et recharge la configuration (tests, notebooks)."""

    load_project_config.cache_clear()
    return load_project_config()


__all__ = [
    "CONFIG_DIR",
    "M2_100E_CONFIG_PATH",
    "M2_DEFAULT_CONFIG_PATH",
    "PROJECT_ROOT",
    "ConfigError",
    "DataConfig",
    "ExperimentConfig",
    "FeatureFamilyConfig",
    "FeaturesConfig",
    "M2Config",
    "M2DataConfig",
    "M2ModelConfig",
    "M2NormalizationConfig",
    "ModelConfig",
    "NormalizationConfig",
    "ProjectConfig",
    "SeriesConfig",
    "SeriesDataConfig",
    "SeriesModelConfig",
    "TrackingConfig",
    "TrainingConfig",
    "load_data_config",
    "load_experiment_config",
    "load_features_config",
    "load_m2_config",
    "load_model_config",
    "load_project_config",
    "load_series_config",
    "load_tracking_config",
    "load_training_config",
    "load_yaml",
    "reload_project_config",
    "validate_consistency",
]
