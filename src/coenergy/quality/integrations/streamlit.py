"""Adaptateur Streamlit optionnel pour un centre qualite en lecture seule."""

from __future__ import annotations

from typing import Any

from coenergy.quality.engine import QualityEngine


def render_quality_center(engine: QualityEngine, *, st: Any = None) -> dict[str, Any]:
    """Rend l'historique qualite avec Streamlit, sans modifier aucun rapport.

    ``st`` peut etre injecte dans les tests. Sans injection, Streamlit est
    importe paresseusement ; le coeur CQAF n'en depend jamais.
    """

    if st is None:
        import streamlit as st  # type: ignore[no-redef]

    records = engine.store.history()
    st.title("CoEnergy — Centre qualite")
    st.caption("Lecture seule : aucun rapport n'est modifie depuis cette interface.")
    if not records:
        st.info("Aucune inspection archivee.")
        return {"count": 0, "records": []}

    counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}
    for record in records:
        decision = str(record.get("decision", ""))
        if decision in counts:
            counts[decision] += 1
    columns = st.columns(3)
    for column, label in zip(columns, counts, strict=True):
        column.metric(label, counts[label])

    st.subheader("Historique")
    st.dataframe(
        [
            {
                "inspection_id": record.get("inspection_id"),
                "date": record.get("created_at"),
                "domaine": record.get("domain"),
                "decision": record.get("decision"),
                "score": record.get("quality_score"),
            }
            for record in records
        ],
        use_container_width=True,
    )

    selected = st.selectbox(
        "Rapport",
        options=[record.get("inspection_id") for record in records],
    )
    if selected:
        payload = engine.store.load(str(selected))
        st.json(payload)
    return {"count": len(records), "records": records}


__all__ = ["render_quality_center"]
