# Explicabilité Captum et SHAP — index court

> Index de navigation. Les résultats réels et leurs limites sont dans les campagnes archivées ; aucun résultat supplémentaire n'est fabriqué ici.

## Implémentation et contrats

- Adaptateurs paresseux : `src/coenergy/explainability/captum_adapter.py`, `shap_adapter.py`, contrats et stockage dans `src/coenergy/explainability/`.
- Extras optionnels déclarés dans `pyproject.toml` : `explain-captum` (`captum==0.8.0`), `explain-shap` (`shap==0.47.0`).
- Méthodes Captum supportées : `integrated_gradients`, `occlusion`, `feature_ablation`, `permutation`.
- Méthodes SHAP supportées : `shap_deep`, `shap_gradient`, `shap_permutation`, `shap_kernel`.
- `HLC` étant reconstruit par `HLC_mit + HLC_ext`, son attribution est **dérivée** et non indépendante.

## Campagnes et preuves

- Campagne de référence p29 v2 : [`reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json`](../reports/kaggle/raw/p29_explainability_v2/output/explainability/reports/campaign_report.json) et `campaign_report.md` (même dossier).
- Résultats archivés p29 v2 : 27 tentatives, **24 succès**, **3 échecs `shap_deep`** documentés (`background requis pour shap_deep` pour M3/M4/M5), `device=cpu`, `sample_size=8`, `seed=42`, `window_size=10`, stabilité `integrated_gradients` exacte (`max_abs_diff=0.0`) sur les comparaisons archivées.
- Campagne historique p29 v1 : partielle (15 succès / 27 tentatives, 12 échecs, device CUDA, stabilité M3/M5 non satisfaite) ; conservée séparément dans `reports/kaggle/raw/p29_explainability_v1/`.
- Rapports d'analyse antérieurs : `reports/explainability/` (sorties agrégées et figures), `docs/guides/kaggle_notebook_safety.md` et `docs/guides/kaggle_notebook_audit.md` pour les règles de sécurité.
- Inventaire initial : [`reports/finalization/experiments_inventory.md`](reports/finalization/experiments_inventory.md).

## Limites

- Les 3 échecs `shap_deep` ne sont ni masqués ni contournés.
- Les attributions sont descriptives (`causal_claim=false`) et ne démontrent pas de relations causales ; la colinéarité limite l'interprétation individualisée.
- La lecture/exploitation des preuves brutes Kaggle reste soumise à la politique de stockage ; elles ne sont pas publiées par défaut dans Git.
