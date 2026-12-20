# Phase F1 — Executive summary de l'audit scientifique M2 CNN1D

> Date : 2026-12-16
> Run analysé : `M2_CNN1D_FULL_ab14dcc_seed42` / `4c078872c82a4a88bf669e44cb1bb0d0`
> Commit : `ab14dcc51427ed6374972b1a311636c158f40479`
> Validation 29–34 (300 000 lignes) — **pas un test indépendant**.
> Dataset final 35–40 : **non attaché, non chargé, non inspecté**.
> Aucun réentraînement, aucun changement de checkpoint, M0/M1 non modifiés.
> Script reproductible : `reports/m2_scientific_analysis/analyze_m2.py`
> Commande : `.venv/bin/python reports/m2_scientific_analysis/analyze_m2.py --artifacts-dir /tmp/opencode/kfull_out`

## Statut final

**`ANALYSIS_COMPLETE`**

Tous les artefacts nécessaires à l'analyse étaient disponibles et intègres :
44/44 contrôles d'intégrité PASS, 0 FAIL. 15 figures et 12 tableaux ont été
produits, ainsi que les sept autres rapports thématiques.

## Constats solides (faits observés)

1. **Intégrité conforme.** SHA-256 des checkpoints et du normalizer conformes
   aux valeurs du rapport ; 300 000 prédictions et 300 000 résidus ; 6 cibles ;
   aucune NaN/Inf ; `row` 0..299 999 contigus ; métriques CSV/JSON/MLflow
   cohérentes (écart max CSV↔JSON 0,00077 dû à l'arrondi à 3 décimales) ;
   lineage `dirty = false`, `test_used = false` ; normalizer `fit_on =
   train_only`, `n_rows_fit = 1 400 000`, fingerprint approuvé.
2. **Cohérence physique structurelle conforme.** Avant sérialisation, résidu
   HLC max `1,526e-05` < `1e-3`, taux de violation 0,0, positivité 100 % ;
   identité `HLC = HLC_mit + HLC_ext` garantie par construction. Sur CSV
   arrondi, résidu max `1,000e-3` (artefact d'arrondi, aucune violation
   réelle).
3. **Performance de validation.** HLC : MAE 26,54 W/K, RMSE 32,87, R² 0,416.
   HLC_ext est la cible la mieux apprise (R² 0,702, MAE 13,75) ; HLC_mit la
   moins bien apprise (R² 0,0786, MAE 21,37) ; tau_b/tau_n/tau_inf R² ≈
   0,43–0,44.
4. **Sous-dispersion / régression vers la moyenne.** Pour toutes les cibles,
   σ_prédit / σ_réel = 0,27 à 0,83 et les pentes OLS prédit~réel sont
   nettement < 1. Les déciles bas sont surestimés, les déciles hauts
   sous-estimés ; les erreurs sont en U (minimum vers le décile 6).
5. **`HLC_mit` est quasi non appris.** Prédiction quasi constante (variance
   prédite = 7,1 % de la variance réelle, pente OLS 0,075, corrélation
   résidu–réel −0,964). MAE 21,37 vs 22,42 pour une constante « moyenne de
   validation » (oracle) et 22,43 pour M0. `HLC_mit` porte 63,5 % de la
   variance résiduelle HLC.
6. **Uniformité inter-batch.** Sur les batches 29–34, CV inter-batch de la
   MAE ≤ 0,29 % pour toutes les cibles ; aucune anomalie de batch détectée
   (sous réserve de l'affectation par blocs contigus, sans `batch_id` dans
   le CSV).
7. **Convergence incomplète.** `val_loss` minimale à l'epoch 30/30, early
   stopping non déclenché, 13 améliorations successives, validation bruitée
   (pics jusqu'à 2,864), LR réduit à `5e-4` (epoch 20) et `2,5e-4`
   (epoch 25), écart final val−train `−0,00547`. Le budget de 30 epochs est
   saturé et probablement insuffisant (hypothèse de sous-entraînement).
8. **Comparaison M0/M1/M2 descriptive.** M2 obtient des MAE/RMSE plus bas et
   des R² plus élevés que M0 et M1 sur les six cibles, notamment HLC
   (MAE 26,54 vs 28,81 vs 35,17) et HLC_ext (13,75 vs 17,61 vs 28,60), mais
   avec un seul seed et des protocoles différents : **aucune preuve de
   supériorité scientifique**.
9. **Explicabilité faisable mais non exécutée.** Modèle léger (36 581
   paramètres) ; benchmark synthétique : IG/Occlusion/permutation sur
   1 000 lignes = quelques minutes au plus. `captum` et `shap` ne sont pas
   installés ; `scikit-learn` oui. Aucune attribution n'a été lancée.

## Limites

- La validation 29–34 a servi à l'early stopping et à la sélection du
  checkpoint (M1/M2) : les métriques sont optimistes par construction.
- Un seul seed (42), aucune variance inter-seed ni intervalle de confiance.
- Aucun test indépendant n'a été utilisé (interdit ici : batches 35–40).
- La comparaison M0/M1/M2 mélange architectures, entrées et budgets
  d'entraînement ; M1 est `dirty = True`, M2 propre.
- L'explicabilité est une étude de faisabilité, pas un résultat
  d'attribution ; les attributions ne sont pas des relations causales.
- Le mapping lignes→batches est reconstruit par blocs contigus de 50 000
  lignes (pas de colonne `batch_id` dans le CSV).
- Une ré-inférence du checkpoint sur les données de développement n'a pas été
  relancée ; la correspondance prédictions/checkpoint est vérifiée par
  hashes et cohérence documentaire.
- Le rapport `m2_full_training_report.md` avait utilisé `true - pred` dans un
  paragraphe descriptif alors que le fichier/métriques utilisent
  `pred - true` ; correction documentaire à prévoir, sans impact sur les
  métriques.

## Problèmes prioritaires

1. **`HLC_mit` quasi constant** (R² 0,0786) : principal responsable de
   l'erreur HLC (63,5 % de la variance résiduelle). Impact fort sur la
   qualité physique du modèle.
2. **Régression vers la moyenne / sous-dispersion** sur les six cibles :
   queues et extrêmes mal prédits (1 % des cas = 7,4–14,3 % de l'erreur
   quadratique).
3. **Budget d'epochs saturé** : meilleure epoch = 30/30, early stopping non
   déclenché ; hypothèse de sous-entraînement à tester dans un run séparé.
4. **Bruit de validation** : pics isolés importants, sélection du checkpoint
   sur un signal bruité.
5. **Convention de signe des résidus** : à harmoniser dans la documentation.

## Analyses complémentaires nécessaires (F2)

1. **Explicabilité pilote** : 200 lignes stratifiées (33–34 par batch,
   déciles couverts), puis 1 000 lignes si stable ; Captum IG (50 pas,
   2 baselines) + Occlusion par fenêtres + permutation par canaux/fenêtres ;
   analyser `indoor_temperature` et `indoor_U` séparément, les 240 pas et les
   fenêtres temporelles. Vérifier complétude et stabilité avant toute
   interprétation.
2. **Diagnostic `HLC_mit`** : analyser sa prévisibilité intrinsèque et la
   répartition `HLC_mit`/`HLC_ext` (identifiabilité des composantes) avant de
   proposer une modification de modèle ou de loss.
3. **Analyse de calibration/sous-dispersion** : quantifier la régression vers
   la moyenne et tester l'effet de mécanismes de calibration ou de pertes
   adaptées dans un protocole séparé.
4. **Protocole multi-seed** : si autorisé plus tard, plusieurs seeds et
   intervalles de confiance pour comparer M0/M1/M2 de façon robuste.

## Recommandations pour F2/F3

- **F2** : exécuter l'explicabilité pilote et le diagnostic `HLC_mit` sans
  modifier le modèle ; conserver le run `4c078872…` comme référence intacte.
- **F2/F3** : si un nouvel entraînement est décidé, pré-enregistrer le
  protocole (plafond d'epochs plus élevé, patience, règle de sélection du
  checkpoint, seeds multiples) avant de lancer quoi que ce soit ; ne pas
  modifier silencieusement les hyperparamètres.
- **F2/F3** : ajouter `batch_id` et une précision numérique supérieure aux
  exports de prédictions ; harmoniser la convention de signe des résidus.
- **Toujours** : ne pas utiliser les batches 35–40 avant gel du protocole et
  décision explicite ; ne pas présenter la validation comme un test
  indépendant ; ne pas conclure à la supériorité de M2 à partir d'un seul
  seed.

## Décision finale

**`ANALYSIS_COMPLETE`** — l'analyse demandée a pu être menée intégralement sur
les artefacts disponibles. Les conclusions ci-dessus sont fondées sur des
preuves vérifiables et reproductibles ; les hypothèses et recommandations sont
explicitement distinguées des faits observés.
