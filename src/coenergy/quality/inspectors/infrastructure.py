"""Inspecteur d'infrastructure : ressources, sante des services et artefacts.

Aucune dependance obligatoire a Airflow ou Streamlit. Les integrations sont
detectees paresseusment et signalees ``NOT_APPLICABLE`` si elles sont absentes.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path
from typing import Any

from coenergy.config import PROJECT_ROOT
from coenergy.quality.inspectors.base import QualityInspector, Timer
from coenergy.quality.types import Domain, InspectionReport

GIB = 1024**3
TEMP_SUFFIXES = {".tmp", ".part", ".incomplete", ".crdownload", ".download"}


class InfrastructureInspector(QualityInspector):
    """Surveille les ressources et l'etat des services sans modifier l'hote."""

    domain = Domain.INFRASTRUCTURE

    def inspect(
        self,
        *,
        root: str | Path | None = None,
        checkpoint_dirs: list[str | Path] | None = None,
        measure_duration: bool = True,
    ) -> InspectionReport:
        timer = Timer()
        root = Path(root or PROJECT_ROOT)
        results = [
            self._cpu(),
            self._ram(),
            self._gpu(),
            self._vram(),
            self._disk(root),
        ]
        results.append(self._mlflow_health())
        results.append(self._airflow_health())
        results.append(self._jobs(root, checkpoint_dirs))
        results.append(self._artifact_sync(root))
        results.append(self._network())
        results.append(self._colab())
        if measure_duration:
            elapsed = timer.elapsed_ms / 1000.0
            limit = self.config.threshold("max_inspection_seconds")
            results.append(
                self.pass_(
                    "IN-006",
                    observed={"duration_seconds": round(elapsed, 3), "limit": limit},
                    message="Duree d'inspection maitrisee.",
                )
                if elapsed <= limit
                else self.warn(
                    "IN-006",
                    observed={"duration_seconds": round(elapsed, 3), "limit": limit},
                    message="Inspection plus longue que prevu.",
                )
            )
        else:
            results.append(self.not_applicable("IN-006", message="Mesure de duree desactivee."))
        return self.make_report(
            results,
            target="runtime_infrastructure",
            dataset_version=self.project_config.data.dataset_version,
            feature_version=self.project_config.features.feature_version,
            metadata={
                "root": str(root),
                "inspection_duration_ms": round(timer.elapsed_ms, 3),
            },
        )

    # ------------------------------------------------------------------
    def _cpu(self):
        try:
            load = os.getloadavg()
            # os.cpu_count peut inclure les threads ; /proc est plus fiable sur Linux.
            cores = _cpu_count()
            ratio = float(load[0]) / max(cores, 1)
            return (
                self.pass_(
                    "IN-001",
                    observed={"load_1m": load[0], "cores": cores, "ratio": round(ratio, 3)},
                    message="Charge CPU mesuree.",
                )
                if ratio <= 1.0
                else self.warn(
                    "IN-001",
                    observed={"load_1m": load[0], "cores": cores, "ratio": round(ratio, 3)},
                    message="Charge CPU elevee ; eviter de lancer un entrainement concurrent.",
                )
            )
        except (OSError, AttributeError) as exc:
            return self.skip(
                "IN-001",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Charge CPU indisponible sur cette plateforme.",
            )

    def _ram(self):
        try:
            available = _available_ram_bytes()
        except OSError as exc:
            return self.skip(
                "IN-002",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Memoire disponible illisible.",
            )
        free_gib = available / GIB
        minimum = self.config.threshold("min_free_ram_gib")
        return (
            self.pass_(
                "IN-002",
                observed={"free_gib": round(free_gib, 2), "min_gib": minimum},
                message="RAM libre suffisante.",
            )
            if free_gib >= minimum
            else self.fail(
                "IN-002",
                observed={"free_gib": round(free_gib, 2), "min_gib": minimum},
                message="RAM libre insuffisante pour une inspection ou un entrainement.",
                action="Liberer de la memoire avant de poursuivre.",
            )
        )

    def _gpu(self):
        try:
            import torch
        except Exception as exc:  # noqa: BLE001
            return self.skip(
                "IN-003",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="PyTorch indisponible.",
            )
        if not torch.cuda.is_available():
            return self.not_applicable(
                "IN-003", observed={"cuda": False}, message="Aucun GPU CUDA detecte."
            )
        try:
            name = torch.cuda.get_device_name(0)
            count = torch.cuda.device_count()
            return self.pass_(
                "IN-003",
                observed={"cuda": True, "devices": count, "name": name},
                message="GPU detecte.",
            )
        except Exception as exc:  # noqa: BLE001
            return self.warn(
                "IN-003",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="GPU declare mais non interrogeable.",
            )

    def _vram(self):
        try:
            import torch
        except ImportError:
            return self.not_applicable("IN-004", message="PyTorch indisponible.")
        if not torch.cuda.is_available():
            return self.not_applicable("IN-004", message="Pas de GPU CUDA.")
        try:
            free, total = torch.cuda.mem_get_info(0)
            return self.pass_(
                "IN-004",
                observed={
                    "free_gib": round(free / GIB, 2),
                    "total_gib": round(total / GIB, 2),
                    "used_gib": round((total - free) / GIB, 2),
                },
                message="VRAM interrogee.",
            )
        except Exception as exc:  # noqa: BLE001
            return self.skip(
                "IN-004",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="VRAM indisponible.",
            )

    def _disk(self, root: Path):
        try:
            usage = shutil.disk_usage(root)
        except OSError as exc:
            return self.skip(
                "IN-005",
                observed={"error": f"{type(exc).__name__}: {exc}"},
                message="Espace disque illisible.",
            )
        free_gib = usage.free / GIB
        minimum = self.config.threshold("min_free_disk_gib")
        return (
            self.pass_(
                "IN-005",
                observed={"free_gib": round(free_gib, 2), "min_gib": minimum},
                message="Espace disque suffisant.",
            )
            if free_gib >= minimum
            else self.fail(
                "IN-005",
                observed={"free_gib": round(free_gib, 2), "min_gib": minimum},
                message="Espace disque insuffisant.",
                action="Liberer de l'espace avant toute ecriture d'artefact.",
            )
        )

    def _mlflow_health(self):
        uri = self.project_config.tracking.tracking_uri
        # Le projet utilise explicitement un store fichier (cf. tracking.py).
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=uri)
            experiments = client.search_experiments()
            return self.pass_(
                "IN-007",
                observed={"tracking_uri": uri, "experiments": len(experiments)},
                message="Store MLflow accessible.",
            )
        except Exception as exc:  # noqa: BLE001
            return self.fail(
                "IN-007",
                observed={"tracking_uri": uri, "error": f"{type(exc).__name__}: {exc}"},
                message="Store MLflow inaccessible.",
                action="Verifier configs/mlflow.yaml et les droits du store.",
            )

    def _airflow_health(self):
        detected = (
            bool(os.environ.get("AIRFLOW_HOME")) or importlib.util.find_spec("airflow") is not None
        )
        if not detected:
            return self.not_applicable(
                "IN-008", observed={"airflow": False}, message="Airflow non installe ni configure."
            )
        # Aucune orchestration n'est declaree dans le depot : on signale la
        # detection sans tenter de joindre un service qui n'existe pas.
        return self.warn(
            "IN-008",
            observed={"airflow": True, "AIRFLOW_HOME": os.environ.get("AIRFLOW_HOME")},
            message="Airflow detecte mais aucune integration CQAF n'est activee.",
            action="Configurer un adaptateur explicite avant de compter sur ce controle.",
        )

    def _jobs(self, root: Path, checkpoint_dirs):
        problems: dict[str, Any] = {}
        found = 0
        for directory in checkpoint_dirs or [
            root / "artifacts",
            root / "checkpoints",
            root / "models",
        ]:
            path = Path(directory)
            if not path.is_dir():
                continue
            for item in path.rglob("*"):
                if item.is_file() and item.suffix.lower() in {".pt", ".pth", ".ckpt"}:
                    found += 1
        running_marker = root / "artifacts" / "running"
        if running_marker.is_dir() and any(running_marker.iterdir()):
            problems["active_marker"] = [str(item.name) for item in running_marker.iterdir()]
        if problems:
            return self.warn(
                "IN-009",
                observed={"checkpoints": found, "problems": problems},
                message="Marqueurs de job actifs ou checkpoints incomplets.",
            )
        return self.pass_(
            "IN-009",
            observed={"checkpoints": found},
            message="Aucun job interrompu detecte."
            if found
            else "Aucun checkpoint attendu a ce stade.",
        )

    def _artifact_sync(self, root: Path):
        temporary = []
        for base in (root / "artifacts", root / "mlruns", root / "data" / "processed"):
            if not base.is_dir():
                continue
            for item in base.rglob("*"):
                if item.is_file() and item.suffix.lower() in TEMP_SUFFIXES:
                    temporary.append(str(item))
                    if len(temporary) >= 50:
                        break
            if len(temporary) >= 50:
                break
        if temporary:
            return self.warn(
                "IN-010",
                observed={"temporary_files": temporary},
                message="Fichiers temporaires d'artefacts detectes.",
                action="Verifier la fin des ecritures ; ne pas supprimer sans accord.",
            )
        return self.pass_(
            "IN-010", observed={"temporary_files": 0}, message="Artefacts synchronises."
        )

    def _network(self):
        # Le projet n'exige aucune connectivite externe : ne pas bloquer sur le reseau.
        return self.not_applicable(
            "IN-011",
            observed={"required": False},
            message="Aucune connectivite externe obligatoire pour CQAF.",
        )

    def _colab(self):
        is_colab = bool(os.environ.get("COLAB_RELEASE_TAG")) or Path("/content").is_dir()
        if not is_colab:
            return self.not_applicable("IN-012", message="Execution hors Colab.")
        return self.pass_(
            "IN-012",
            observed={
                "COLAB_RELEASE_TAG": os.environ.get("COLAB_RELEASE_TAG"),
                "gpu": os.environ.get("COLAB_GPU"),
            },
            message="Metadonnees Colab inspectees.",
        )


def _cpu_count() -> int:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("cpu cores"):
                return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


def _available_ram_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * size)
    except (ValueError, OSError) as exc:
        raise OSError("Memoire disponible inconnue") from exc


__all__ = ["InfrastructureInspector"]
