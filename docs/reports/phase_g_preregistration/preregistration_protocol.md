# Pré-enregistrement scientifique — future campagne indépendante M0–M5

- **Date de création réelle** : 2026-12-20 (`2026-12-20T12:26:58+00:00`)
- **Phase** : G1 — pré-enregistrement documentaire et technique
- **Statut du document** : `PRE_REGISTERED_DURING_PHASE_G`
- **Portée** : préparation de la future évaluation indépendante des six modèles M0–M5 ; **aucune campagne finale exécutée, aucun batch 35–40 ouvert, aucun résultat final observé**.
- **Autorisation utilisateur** : la préparation de campagne est autorisée ; elle **ne remplace pas** les gates techniques ni l’autorisation officielle de release.

## 1. État de gouvernance au moment du pré-enregistrement

- Verrou P13 : `configs/final_protocol.lock.json`, SHA `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`, `test_access_authorized=False`, `selected_candidate=None`, `release_run_ids=[]`.
- Split interne : `configs/splits/internal_v001.json`, SHA `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`, hash manifeste `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`, strategie `row_random`, seed `42`, 1260000 train / 140000 validation.
- Normalisation : hash `db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28`, fit train-only sur batches 1–28, 1400000 lignes ; cibles non normalisées.
- Gates G01–G15 : `{'PASS': 11, 'PASS_WITH_WARNINGS': 1, 'FAIL': 1, 'BLOCKED': 1, 'NOT_EXECUTED': 1}` ; G05 `PASS_WITH_WARNINGS`, G07 `FAIL`, G10 `BLOCKED`, G15 `NOT_EXECUTED`.
- Release M4 `coenergy_m4_release_v001` : `CANDIDATE_FROZEN` / `BLOCKED` ; proposition `coenergy_m4_release_v002_proposed` : `PROPOSED_NOT_ACTIVATED`.
- Autorisation : `NOT_GRANTED` ; intégration : `REPORT_INTEGRATION_BLOCKED` ; **test final interdit tant que toutes les gates ne sont pas satisfaites**.

## 2. Cohorte pré-enregistrée M0–M5

Cohorte de **benchmark indépendant** : six modèles internes vérifiés (`6/6 VERIFIED`), sans sélection officielle de release. M0 reste la baseline de référence ; M4 est le candidat historique gelé `v001` mais sa release est `BLOCKED` ; aucune sélection rétroactive n’est autorisée.

| ID | Modèle | Classe Python | Run ID complet | Paramètres | Checkpoint | SHA-256 checkpoint |
|---|---|---|---|---:|---|---|
| M0 | `M0_MeanBaseline` | `MeanBaseline` | `5e5bfd62a8b4432eaba8b047656ee783` | 0 | not_applicable | `n/a` |
| M1 | `M1_MLP` | `ThermalModel` | `39d01d12caed4b8f98d56cd0841e1875` | 4229 | verified | `38a1ce69888b25a18e8eef639f345c83bd14c71323b4770eb78c5e81564d765c` |
| M2 | `M2_CNN1D` | `ThermalCNN1D` | `229e22fcdfa246c2b6e0b52cab2a1cca` | 36581 | verified | `921e5a9b2c0b8f83c9bf9cc3cd7f303d10ad65d52151aaac4114a150d64b2549` |
| M3 | `M3_GRU` | `ThermalGRU` | `6a1a98273fd647479506680ffdc408e9` | 13381 | verified | `c59f0cead5b6d981ff5ebe5e3659f9ae5424230a8acfedc2f60d7c41d65d47e8` |
| M4 | `M4_CNNGru` | `ThermalCNNGru` | `381c3194a2ab4888a0fabe1de1938e45` | 19557 | verified | `0b228228e18bed44666a360c9f582486150c0b8d41b6e0b2d320044007e7ca72` |
| M5 | `M5_LSTM` | `ThermalLSTM` | `d3cb2752452940199829214975909c57` | 17733 | verified | `3448c8ca4927c0c84c32d3a915ec7336ce0590a14322aa0156291cc619188370` |

- Détail structuré : `model_cohort_manifest.json`.
- M0 : pas de checkpoint (0 paramètre, moyenne baseline).
- M1–M5 : checkpoints vérifiés par SHA-256 (copies identiques au hash du rapport de validation) sans modification ; détail `model_checkpoint_audit.json`.
- Divergences documentées : historique M0 indisponible ; libellé `local_cpu` M0/M1 vs archive Kaggle CPU (`Python 3.13.18`, `torch 2.11.0+cpu`) ; M0 config historique `output_activation: softplus` déclarative non appliquée (buffers positifs) ; M2 coquille de boîtier historique ; M4 G05 `PASS_WITH_WARNINGS`.

## 3. Protocole des données et des sorties

- Entrées : `indoor_temperature` (`T_int`, °C) et `indoor_U` (`U`, W), 240 pas de 120 s (8 h), layouts `NCT` ou `NTC` selon modèle.
- Sorties dans l’ordre canonique : `HLC`, `HLC_mit`, `HLC_ext` (W/K), `tau_b`, `tau_n`, `tau_inf` (h).
- Contrainte structurelle : `HLC = HLC_mit + HLC_ext` ; positivité requise ; tolérance de contrôle héritée `0.001 W/K`.
- Unités : convention du dépôt conservée, les constantes de temps sont en **heures** ; aucune conversion silencieuse.
- Rôles : batches 1–28 = développement/protocole interne ; 29–34 = analyses historiques distinctes (pas de sélection) ; 35–40 = test indépendant verrouillé et non ouvert.
- Manifeste de données : `data_protocol_manifest.json` ; hashes des fichiers de protocole inclus dans les manifestes.

## 4. Métriques et critères pré-enregistrés

- Définitions détaillées : `metric_definitions.json` et `metric_comparison_protocol.md`.
- Métriques principales : MAE, MSE, RMSE, R², biais moyen, erreur absolue médiane, quantiles p90/p95/p99, max absolu, CV(RMSE), NMBE, erreur relative (lorsque mathématiquement définie).
- Cohérence physique : positivité, identité HLC, fréquence de violation, écart max/MAE d’identité.
- Robustesse : métriques par batch, moyenne/écart-type/min/max/CV inter-batch, dispersion, stabilité par sous-populations définies avant évaluation.
- Statuts : `INHERITED_PROTOCOL` pour les définitions du code existant ; `PRE_REGISTERED_DURING_PHASE_G` pour les agrégats/compléments ajoutés ici ; `PROPOSED_NOT_APPROVED` pour toute proposition de seuil non validée. **Aucun seuil d’acceptation de performance officiel n’est inventé.**
- Règle de lecture héritée par cible : MAE croissant, puis RMSE, |NMBE|, R² ; aucun score global unique. Elle ne constitue pas une sélection officielle de release.

## 5. Règles d’interprétation et anti-sélection rétroactive

- Aucun modèle n’est déclaré gagnant ni candidat sélectionné en Phase G (`selected_candidate=null`, `official_release_candidate_selected_at_phase_g=null`).
- Les résultats futurs du benchmark M0–M5 ne pourront pas modifier les métriques, critères, cohorte ou seuils après observation.
- La sélection officielle de release, si elle est un jour demandée, relève d’une décision humaine distincte et d’un protocole approuvé avant le test ; elle ne peut pas être déduite rétroactivement du benchmark.
- Toute comparaison future devra séparer : fait mesuré, résultat repris d’archive, interprétation, hypothèse, limite, résultat non disponible.

## 6. Plan d’exécution futur et conditions d’arrêt

Voir `future_campaign_execution_plan.md`. En résumé : prérequis gates → validation P14 officielle → autorisation → vérification des hashes → chargement contrôlé des données finales uniquement après autorisation → inférence des six modèles pré-enregistrés → métriques → contrôles physiques → analyses par batch → figures → rapport comparatif → audit de provenance → vérification indépendante. **Si une gate obligatoire est FAIL/BLOCKED ou si P14 n’est pas officiellement validé, la campagne s’arrête avant toute ouverture des données finales.**

## 7. Livrables et hachage

- `preregistration_protocol.md` (ce document)
- `model_cohort_manifest.json`
- `metric_definitions.json`
- `metric_comparison_protocol.md`
- `model_checkpoint_audit.json`
- `data_protocol_manifest.json`
- `future_campaign_execution_plan.md`
- `preregistration_validation.json` (validation et hashes des livrables de pré-enregistrement)

**Aucun résultat 35–40 n’a été utilisé, calculé ou consulté pour produire ce pré-enregistrement.**
