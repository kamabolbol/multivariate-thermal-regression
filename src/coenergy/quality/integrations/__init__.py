"""Adaptateurs optionnels et paresseux pour l'orchestration et l'UI.

Le coeur CQAF ne depend d'aucun de ces outils. Importer
``coenergy.quality.integrations`` n'importe ni Airflow ni Streamlit.
"""

from coenergy.quality.integrations.airflow import airflow_quality_task, quality_gate_callable
from coenergy.quality.integrations.streamlit import render_quality_center

__all__ = ["airflow_quality_task", "quality_gate_callable", "render_quality_center"]
