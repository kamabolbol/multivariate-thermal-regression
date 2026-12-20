# Phase F1 — Faisabilité et coût de l'explicabilité (CNN1D)

> Validation 29–34 ; **aucune attribution n'a été exécutée dans cette phase**.
> Seule une évaluation de faisabilité et un benchmark synthétique de passages
> avant/arrière ont été réalisés. Aucun réentraînement, aucune lecture du
> dataset final-test. Les attributions ne sont **pas** des relations causales.

## 1. Modèle et entrées à expliquer

- `ThermalCNN1D`, **36 581 paramètres entraînables**, checkpoint
  `best_model.pt` (SHA-256 `3f0ae01d…4dda`), epoch 30, seed 42.
- Entrée : tenseur `(B, 2, 240)` normalisé avec le normalizer train-only :
  - canal 0 : `indoor_temperature` (`T_int`) ;
  - canal 1 : `indoor_U` (`U`) ;
  - 240 pas temporels.
- Sorties : `HLC` (reconstruit comme somme de `Hb[:, 0]` et `Hb[:, 1]`),
  `Hb` (2 composantes : `HLC_mit`, `HLC_ext`) et `CDT` (3 composantes :
  `tau_b`, `tau_n`, `tau_inf`). Les sorties physiques dérivent de la
  dénormalisation par les statistiques train-only.
- Architecture : 3 blocs Conv1d(2→32→64→128) + BatchNorm + ReLU + pooling,
  `AdaptiveAvgPool1d(1)`, têtes linéaires 128→2 et 128→3, Softplus plancher.
  Pas de dropout (0.0), 36 581 paramètres : modèle très léger.

## 2. Paquets et prérequis

| Paquet | Présent dans l'environnement local | Commentaire |
|---|---|---|
| `captum` | **non** | non installé ; installation requise pour IG/Occlusion |
| `shap` | **non** | non installé ; installation à évaluer |
| `scikit-learn` | oui | suffisant pour permutation importance |
| PyTorch | oui (`2.6.0+cu124`) | forward/backward et hooks utilisables |

Aucune installation n'a été faite pendant l'audit. Les coûts ci-dessous sont
donc des ordres de grandeur mesurés sur tenseurs synthétiques.

## 3. Benchmark synthétique de coût (sans données réelles)

Mesures locales sur le checkpoint chargé en mode `eval`, entrée aléatoire
`(B, 2, 240)`, 10–30 répétitions après warm-up. GPU local : NVIDIA GeForce RTX
3050 6GB Laptop GPU (indicatif ; une T4 Kaggle est du même ordre de grandeur,
sans garantie exacte). Aucune inférence sur les batches 29–34 n'a été faite
ici.

| Opération | CPU | GPU local (RTX 3050) |
|---|---:|---:|
| Forward batch 128 | 0,0338 ms/échantillon | 0,0099 ms/échantillon |
| Forward+backward batch 32 | 0,2308 ms/échantillon | 0,0532 ms/échantillon |
| Forward+backward batch 128 | 0,2258 ms/échantillon | 0,0320 ms/échantillon |
| IG 50 pas, 1 000 échantillons (batché, hors surcoût data/Captum) | ~0,19 min | ~0,03 min |
| IG 50 pas, 1 000 échantillons (un échantillon à la fois, dominant surcoût) | ~1,88 min | ~2,37 min |
| Occlusion 240 pas unitaires, 1 000 échantillons (batché 128) | ~0,14 min | ~0,04 min |
| Occlusion 24 fenêtres de 10 pas, 1 000 échantillons (batché 128) | ~0,014 min | ~0,004 min |

**Interprétation :** le coût de calcul des méthodes gradient/occlusion est
très faible pour ce modèle (36 k paramètres, séquence 240). Le facteur limitant
est surtout le chargement des données, la mise en forme des lots et le surcoût
logiciel de Captum/SHAP, pas le GPU. Sur un échantillon de 1 000 lignes, même
avec 10–100× de surcoût, on reste en minutes, pas en heures.

## 4. Évaluation par méthode

### 4.1 Captum — Integrated Gradients

- **Faisabilité :** élevée, sous réserve d'installer `captum` (ou
  implémentation locale équivalente).
- **Coût :** 50 pas × forward+backward par échantillon = ~0,03–0,19 min pour
  1 000 échantillons batchés sur le benchmark ; prévoir 0,5–2 min avec le
  surcoût Captum et 6 sorties à attribuer. Utiliser impérativement un batch
  d'échantillons (`internal_batch_size`) pour éviter le surcoût « un par un »
  observé sur GPU (~2,4 min pour 1 000).
- **Points de méthode :**
  - définir une baseline explicite : zéro dans l'espace normalisé correspond
    aux statistiques train, pas à une température physique de 0 K ;
  - analyser les **5 sorties indépendantes** (`HLC` est la somme des 2 `Hb` ;
    attribuer `HLC` en plus crée une redondance) ;
  - tester la stabilité : 2 baselines (zéro normalisé, moyenne train),
    2 nombres de pas (25 vs 50), éventuellement 2 seeds d'échantillonnage ;
  - IG satisfait la complétude (somme des attributions ≈ sortie − baseline) :
    vérifier cette complétude sur un petit lot.

### 4.2 Captum — Occlusion

- **Faisabilité :** élevée ; ne requiert que des forwards.
- **Coût :** très faible en mode batché (~0,04 min pour 240 pas unitaires ×
  1 000 sur GPU local ; ~0,004 min pour 24 fenêtres de 10 pas). Prévoir
  plusieurs passes si l'on veut des fenêtres chevauchantes.
- **Points de méthode :**
  - l'occlusion unitaire sur 240 pas permet de localiser les instants
    importants ;
  - l'occlusion par **fenêtres temporelles** (par ex. 12 ou 24 fenêtres de
    10–20 pas) est plus robuste et plus lisible pour les séries ;
  - occlure séparément les canaux `indoor_temperature` et `indoor_U` (ou par
    fenêtre × canal) pour répondre à la question « quel canal et quel moment
    comptent » ;
  - la valeur d'occlusion (zéro normalisé, moyenne, bruit) change
    l'interprétation : documenter le choix.

### 4.3 Permutation importance

- **Faisabilité :** élevée ; `scikit-learn` est déjà présent. Nécessite les
  données de validation réelles (non chargées ici).
- **Coût :** forwards uniquement. Pour 1 000 échantillons, 2 groupes
  (canaux) × 10–20 répétitions = 20–40 passes batchées de 1 000 lignes :
  négligeable (quelques secondes à dizaines de secondes selon chargement).
  Pour 24 fenêtres × 10 répétitions = 240 passes batchées : ordre de grandeur
  quelques minutes au plus, à mesurer avec le chargement des batches.
- **Points de méthode :**
  - permuter des groupes structurés (canal complet ou fenêtre temporelle),
    pas des pas isolés ;
  - la permutation casse la structure temporelle et les corrélations entre
    canaux : c'est une importance de **sensibilité du modèle**, pas une
    causalité ;
  - utiliser les mêmes groupes pour toutes les cibles afin de comparer.

### 4.4 SHAP avec un explainer compatible CNN1D

- **Faisabilité :** moyenne à faible sans travail supplémentaire ;
  `shap` n'est pas installé.
- **Options :**
  - `DeepExplainer` / `GradientExplainer` : compatibles CNN1D via gradients,
    mais nécessitent un choix de background de référence (par ex. 100–500
    échantillons stratifiés) et peuvent être fragiles avec BatchNorm/Softplus ;
  - `KernelExplainer` ou `PermutationExplainer` sur des groupes (2 canaux ou
    12–24 fenêtres) : plus robuste conceptuellement mais beaucoup plus coûteux
    (rééchantillonnage par coalition ; typiquement des milliers d'évaluations
    pour 24 groupes, à réserver à 100–300 échantillons) ;
  - SHAP sur 480 features brutes (2×240) est déconseillé : explosion
    combinatoire et interprétation temporelle difficile.
- **Recommandation :** ne pas en faire la première méthode ; privilégier IG +
  occlusion + permutation par groupes, puis éventuellement un SHAP par
  fenêtres sur un petit échantillon.

## 5. Plan d'échantillonnage recommandé (pour F2)

Ne pas lancer l'explicabilité sur 300 000 lignes sans justification.

1. **Pilote : 200 lignes de validation** stratifiées : ~33–34 lignes par
   batch 29–34, elles-mêmes réparties sur les déciles de chaque cible (ou
   échantillonnage aléatoire stratifié par batch + décile HLC), seed fixé.
   Objectif : valider la stabilité des attributions et les temps réels.
2. **Échantillon principal : 1 000 lignes** stratifiées (≈ 167 par batch,
   couvrant les déciles et les queues), seed fixé et documenté.
3. Analyses séparées :
   - canal 0 `indoor_temperature` vs canal 1 `indoor_U` ;
   - 240 pas temporels (occlusion unitaire ou IG agrégé par pas) ;
   - fenêtres temporelles (24 fenêtres de 10 pas, ou 12 de 20 pas) ;
   - comparaison des profils entre cibles et entre batches.
4. Critères de qualité avant interprétation : complétude IG, stabilité
   inter-baselines/répétitions, cohérence occlusion vs IG, absence
   d'extrapolation à des relations causales.

## 6. Conclusion

L'explicabilité est **techniquement et économiquement faisable** sur un
échantillon de 200–1 000 lignes de validation : le modèle est petit et les
coûts mesurés sont de l'ordre de quelques minutes au plus par méthode.
`captum` et `shap` ne sont pas installés ; l'installation de `captum` est le
seul prérequis pour IG/Occlusion, la permutation importance est réalisable avec
`scikit-learn`. Aucune analyse d'attribution n'a été exécutée dans cette phase
F1 : il s'agit d'une étude de faisabilité.

Tables : [analysis_summary.json](tables/analysis_summary.json) (clé
`explainability_benchmark`).
