# H12 — Mise à jour obligatoire du README

- **Date UTC** : 2026-12-20T14:57:30+00:00
- **Verdict** : **`UPDATED_AND_VERIFIED`**
- **README** : `README.md` (SHA-256 `99dd8ebb2f8f0b7f6054ff1a88317996f97163391b0651bf1e635822759af526`, 179 lignes)

## Sections mises à jour

- Présentation scientifique, architecture réelle `src/coenergy/`, environnement reproductible uv/CI.
- Protocole des données 1–28 / 29–34 / 35–40 et état réel des accès test (campagne locale unique vérifiée, autorisation H6 distincte, données brutes non publiées).
- Matrice M0–M5 : code présent, instanciable, entraînement vérifié, test indépendant local vérifié et Kaggle distant non vérifié.
- Campagne finale : protocole, P14/G07, hashes, inférence sans entraînement, métriques, 25 figures PNG/PDF, vérification indépendante, incident/reprise, limites.
- Distinction explicite local vs Kaggle distant : préparation/soumission H6 non présentée comme exécution distante réussie.
- Quatre livrables officiels : notebook assessment, architecture Python modulaire, `pyproject.toml`, `uv.lock`.
- Limites scientifiques, Optuna/SHAP/Captum, identifiabilité, licences/droits et perspectives.

## Vérifications

- Liens internes vérifiés : **2**, manquants : **0**.
- Fichiers référencés vérifiés : **22**, manquants : **0**.
- Commandes vérifiées dans l'environnement : `uv lock --check`, `uv sync --locked` + extras, `uv run python --version`, `uv pip check`, `ruff check src tests scripts`, `pytest -q`, `ci_checks`.
- Aucun motif de secret détecté dans le README ; aucune donnée brute de test ni token.
- Aucun vainqueur global proclamé ; résultats historiques préservés.
- Note : `reports/kaggle/final_test_campaign/report.json` et certains manifestes locaux contenant des chemins absolus ne sont pas publiés dans le commit ; les rapports/tables/figures sélectionnés le sont via l'allowlist H11.
