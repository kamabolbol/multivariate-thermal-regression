# H11 — Audit de l'allowlist de commit campagne M0–M5

- **Date UTC** : 2026-12-20T14:57:52+00:00
- **Verdict** : **`READY`**
- **Commit prévu** : `feat: add reproducible M0-M5 final evaluation campaign`
- **Branche de base** : `experiment/m2-cnn1d-kaggle` — HEAD de base `bf6c7639e2a21b76572eb3235427cfd37c4d5c24`

## Synthèse

- Fichiers classés `ALLOW` : **104** (dont auto-exclusion de hash pour H11), taille totale ~`17.50 Mo`.
- Fichiers candidats classés `EXCLUDE` : **22** + groupes exclus (prédictions, bundle binaire H6, raw Kaggle, Batchs).
- Scan secrets dans les fichiers ALLOW : **0** hit(s) ; scan chemins locaux : **0** hit(s).
- Aucun batch brut 35–40 ni prédiction test dans l'allowlist ; `.gitignore` durci pour bloquer les prédictions CSV et les bundles H6 de staging.

## Décisions principales ALLOW

| Fichier | Taille | SHA-256 | Utilité | Décision |
|---|---:|---|---|---|
| `.gitignore` | 3892 | `b5d1769ee5c52e4f773c0dd6e5d70d699a25efef7b44689b6c40024d025ea9c3` | Exclut prédictions finales et bundle H6 | ALLOW |
| `README.md` | 20053 | `99dd8ebb2f8f0b7f6054ff1a88317996f97163391b0651bf1e635822759af526` | Documentation scientifique et technique actualisée | ALLOW |
| `src/coenergy/evaluation/final_test_guard.py` | 29737 | `fb7717aa0a99644dececb28441fbce5ca40ad7635fd6457a72980c37e0796626` | Garde autorisation/lease/journal | ALLOW |
| `src/coenergy/evaluation/final_test_campaign.py` | 117301 | `cd6f0f6a56861ae95cf3f2862140483feb7130afb762faa41c8b4987038c243e` | Audit, inférence, métriques, figures, rapports | ALLOW |
| `src/coenergy/evaluation/release_m4.py` | 30866 | `93a062ccfdf4a5a9b418b2061617832e153301dc1f9edc95cd23fbbdc3ccf6e2` | Smoke test M4 ajusté au mécanisme | ALLOW |
| `tests/test_final_test_guard.py` | 2370 | `8b2bc3dd5492ffa7be9d3303dfa9bceb438c85640e82e87f82b3a7ce515e9ac0` | Refus par défaut et prérequis | ALLOW |
| `tests/test_final_test_access.py` | 12287 | `76096b58b3face8a2bc354a1be6fcdc3fbc80a5814dcede9634c71380a88141f` | Autorisation valide/refus/altération/lease unique | ALLOW |
| `tests/test_release_m4.py` | 18141 | `2c78c23917f21a4b11685cf18e77b4936f13274bfe379cc220b43ddff1621fd6` | Compatibilité garde P14 | ALLOW |
| `scripts/final_test_campaign_audit.py` | 8132 | `e26fbe2664ea67e1b2caab7d288e4eeb5d20807d26794096feb0b646446d68e7` | Audit préalable sans lecture .pt | ALLOW |
| `scripts/compare_local_kaggle_campaign.py` | 14947 | `cad11ea87791b80aa04dd3f9b9c8c443dbaa57644f7551f3b2e2ae336a2b61ce` | Comparaison métriques/prédictions sans forcer égalité | ALLOW |
| `configs/authorizations/final_test_campaign_m0_m5_v001.json` | 13808 | `fac99b424956831dccc04ed4e72667b8c2e9ac83838fd02d19f3bd9270c875c6` | Traçabilité locale | ALLOW |
| `configs/authorizations/final_test_campaign_m0_m5_kaggle_v001.json` | 15319 | `ca0496ba02980a73afa87eabba495534e5c06fa0d55c7eda5f665aa6acb4e2f6` | Traçabilité passe distante unique | ALLOW |
| `docs/protocols/h6_kaggle_protocol_addendum.md` | 3367 | `a4db6064040f59138ec92b16a0ac7189bca662aa8035b2e398cd31fb7dec6d92` | Règles réplication distante séparée | ALLOW |
| `docs/protocols/h6_kaggle_protocol_addendum.json` | 1722 | `1c613a59f25209ba862303cb7d0381cd105fc586c85e99c21f56654dddae69c1` | Traçabilité hashée | ALLOW |
| `docs/reports/final_test_campaign/audit_phase_i.md` | 4672 | `26b64be970d64360df340450bb5bb873f4e19dfa41e0e332fe37b43dca605cb6` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/final_campaign_summary.md` | 4106 | `881984bd8a9b06da1ce64db5849616a8a50f273ed942231852847677907a5578` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/final_campaign_summary.json` | 1044 | `565dd7a0236f8fe401f8e55a01d0d2570fa710ea6c9e89ca3ba6e65b59665e12` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/gates_campaign_assessment.json` | 2283 | `c861e90b03d27ddbf31cb19863cc48b04972ce43bf8a4af327f3f22647df5327` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/incident_report.md` | 2390 | `6d55a22f50aa5edc30c28583d5f0125d8eb8e1e620a257bef65a91e70102d3d2` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/incident_report.json` | 3080 | `354ca2c282ff75c75f08b63f2dc80dc8091c60f315fe84b0a0d28dac4e11f1e2` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/final_test_campaign/notebook_execution_report.json` | 3266 | `147bc1f9baa213e2c52749d824b4483fcd44c1083316eff2726121949c652214` | Synthèse/audit/incident/vérification | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_audit.json` | 4040 | `16fd4b0063ba991bbd176e258586a1e9f9ffe1912be27542dc7f4bb4dc7662df` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_audit.md` | 3182 | `e10640c2b6b8764ddccc6a73171ccd5d73f95a726b5ac60bdd9cdcc362d38c6d` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_human_decision.json` | 3156 | `5420ae271d67c20612516b3c9c4e97d1725335bd34eb25c81fe9d8106ddbdd65` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_human_decision.md` | 1643 | `3c4113ba5ddd4e7b677f00ca4ba69167453eabfb4e19a99c1f353bce99ae7409` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_kaggle_authorization_request.json` | 8818 | `9d66621b03eb4401c6ae449a55a3b7ba6bb06287683feb96ff5a9d5d3a9c4723` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_kaggle_authorization_request.md` | 6153 | `1d904da2f0aabc883672d4d565c1702d9333de76b4f265a65bd2415051659100` | Traçabilité autorisation/préparation | ALLOW |
| `docs/reports/h6_kaggle_execution/h6_kaggle_preparation_manifest.json` | 2133 | `477e38b8c576b1c12a43b055b779b1174b53ae7a80b34837c02d3d3fff1e6c0a` | Traçabilité autorisation/préparation | ALLOW |
| `reports/kaggle/h6_kaggle_preparation/preparation_manifest.json` | 2133 | `477e38b8c576b1c12a43b055b779b1174b53ae7a80b34837c02d3d3fff1e6c0a` | Version code/datasets privés | ALLOW |
| `reports/kaggle/h6_kaggle_preparation/bundle_manifest.json` | 46474 | `102971977c33e12947b6936cd0f371e21f1f2eadc49800e421dd0cbc49946e11` | Version code/datasets privés | ALLOW |
| `reports/kaggle/h6_kaggle_preparation/kernel-metadata.json` | 756 | `de9666ec5edd97a02e2ff4d7939afb692a37e369b7a2337214796b2e63450aba` | Version code/datasets privés | ALLOW |
| `reports/kaggle/final_test_campaign/report.md` | 21769 | `714717bb164a99c49b89cf538879f908ea390ca57a2279cd97bb8893c82d1bae` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/reproducibility_report.md` | 4839 | `df3dbd4fc07054c088c2a41a282ee7050d04c16ccf69fd333238423fadd7528a` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/independent_verification.json` | 4558 | `60d008f269e969ad44eadf95fcfe84a7cc9e363292d27b9ed56b24ab2322244d` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/incident_report.md` | 2390 | `6d55a22f50aa5edc30c28583d5f0125d8eb8e1e620a257bef65a91e70102d3d2` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/incident_report.json` | 3080 | `354ca2c282ff75c75f08b63f2dc80dc8091c60f315fe84b0a0d28dac4e11f1e2` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/artifact_manifest.json` | 15091 | `dbbb7cdbb1075aad51cb7e4e1e2ecb2adc0b834a76519d039251cbe3af9f869e` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/notebook_execution_report.json` | 3266 | `147bc1f9baa213e2c52749d824b4483fcd44c1083316eff2726121949c652214` | Rapport/reproductibilité/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/tables/batch_verification.csv` | 720 | `28b98efbe68e4fdaf8068b7ab42d70066a9bee7d3bc76af3642550f218b2ebbf` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/inference_resources.csv` | 1891 | `ee5f6b69325f010351ddff834211a478bd1ad529166f3612fb314c09c1096146` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/metrics_by_model_batch_target.csv` | 72342 | `575995d7fc218d50c77125293e03ace37525a00bd337f52d041a2fd25d7861d3` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/metrics_global_by_model_target.csv` | 12186 | `7213221765344e15b900d55462aaa4368d8cd48841e7f943807cf29ad4ff122e` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/metrics_interbatch_summary.csv` | 57688 | `33ec3599d95d07fb29e49fbdb2bd3105c278f97f9a09bfc284c52c71cd339103` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/model_registry_campaign.csv` | 4863 | `d6b2ae904c3f8996900dc0f95acee6c64703c53628e47fc83a7ce3156282cd94` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/tables/physical_checks_by_model.csv` | 2671 | `8230ee30fdaec109a7fbc07b3074bab90e3f0fee12eaa57773fe59fa1f7cf00a` | Table comparative CSV | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig01_mae_by_model_target.pdf` | 25415 | `0a630ccbdb6046d5af275046899cc2d32e74470548a3119c71062d30034854fe` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig01_mae_by_model_target.png` | 143409 | `6f5e38d7a3835618e0caecef78a6c9a50dcb21d7549fbe96c6864b4088895cca` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig02_rmse_by_model_target.pdf` | 25969 | `a3c07d85c7a600f3311c007778c08dec6e74dda9b41ec9bd596522c4de774bdd` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig02_rmse_by_model_target.png` | 147823 | `ac077da97cbd98ccecff0234d5658c06dae550c2055cc9892f29fb533aed95f0` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig03_r2_by_model_target.pdf` | 25766 | `a37db7bf892beb4a973b7a0a8a13a004a80182c1dd86cfdf7e5436e53f2d7881` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig03_r2_by_model_target.png` | 167065 | `54600c0d634d6e3b644ce07a7507d0529923c0fa79f04c8cb8940a3baf1808d9` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig04_bias_by_model_target.pdf` | 27044 | `b402bcad8e85684e04add2e89a000379e317aaee73e8c52e45da43ee2a870ef7` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig04_bias_by_model_target.png` | 218598 | `2c78a2e08a6f0cf5b1a5ce2fac2ba19dc0eef6d2348418d26fa391b9d20a6bab` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig05_mae_by_batch_target.pdf` | 46381 | `f63c3b01eafff2265a671f618172a3f46feeda6c8d85df7ab0174b9a596e07e4` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig05_mae_by_batch_target.png` | 278380 | `d87c7d2ba5ffc2d7a2adba2046233605022167140fe77bc6e2a7e8d53a9e7bb9` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig05b_r2_by_batch_target.pdf` | 46245 | `71a157fb50ca34c71a4d40c3da07dea435774611910add77406bff8bad79a101` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig05b_r2_by_batch_target.png` | 264622 | `3cade6e7eabc9489bdb9ea46b15fe976f6ed6fdc50fd33fe5669bab107d9842f` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig07_abs_error_distribution_by_target.pdf` | 27878 | `0ce32ffe318959b2836ba20108c7ce38cb46b005cc276148a12985a82e42223d` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig07_abs_error_distribution_by_target.png` | 164014 | `ae65fd28ca99ff821645f5304bbc069d6c6c968a97d0fe6329a18a4f1497dc18` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC.pdf` | 454844 | `077f7bb9b2f7242e866b9ae946de09abd5c9bfeb03529b547fd3fa9aab13a888` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC.png` | 712327 | `7640aa5502084d75a391afabae0001cf48b150f33705de9d109aecf221b23624` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC_ext.pdf` | 453793 | `b525f1796e34c5cd387f0472caba3da9e0d26d324505c9398036cce789a534b8` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC_ext.png` | 510160 | `dada4ab0449b0f48579a349ddb8027dad014df36462312f26073a6f1c39219c7` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC_mit.pdf` | 454370 | `574c013e2f62d711e0ca323d14babb9205ed8684d8da616abd37819233021e8e` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_HLC_mit.png` | 671559 | `dbb4bcc3f7f520d82a61b10de9a2d7a07ef6e8c2c61e7b53bd82b581e4d57fa8` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_b.pdf` | 449228 | `ff932d399f684b21a38b8cecd18be676367c91223cf2604be1b6148d995a0720` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_b.png` | 525796 | `db503725c9d52b959c90a8d9902106ac56051bf2c4ab26abe9f2a02c4a050236` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_inf.pdf` | 447975 | `ec91ab3781d7eb590887565799a35de7b91a31bdb39e149a2228d76430155fea` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_inf.png` | 501892 | `5bbdfb23b1df1595aaa7dafe278429d3f84d7b2e24fc779f5a6e3f1e28eda7d5` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_n.pdf` | 451512 | `4540095282b4b8ecfa8db32bb4a2a559856ce0ba8064729d4e7de3ad0b2d39b7` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig08_true_vs_pred_tau_n.png` | 531875 | `d019e80fda8c2c59d496ce13478184722e161fe38967c819a0887aacddcce489` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC.pdf` | 457552 | `40ba76928eb65b9fdd17740c5481ff7762ee4c1dcd2a9bca92b0d7b1d506f26f` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC.png` | 886467 | `77a434089324cedb7991e986ff0e17ca296658e109be2aa03e0195f7eca47d75` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC_ext.pdf` | 457738 | `bd920b02188070790839789ee3ec5425ffffa956ff1e0bb47db09a8c308eeca9` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC_ext.png` | 748242 | `9cc70ed133849ec52483c68c8c5bb387d8b94c3133740f837bfbada91ccf3351` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC_mit.pdf` | 457294 | `d1d99c6c40160c52f84e066f8df11c04e8fc9d96f3e2516f920814d7deca705e` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_HLC_mit.png` | 876657 | `be6e5c8ae369bfa4d32b4c4cf5b12450486491bf0e7ec72ebd651b99bcf333d4` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_b.pdf` | 454028 | `4a9ecd9fa0c431968b4bd09d51fda719e2f85ea753a041a1ed1c3c92990f9caf` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_b.png` | 737297 | `0a23d0dbddf1eb3dde4910192480be088cb20eb305bc0bdbecb680e5e56ea448` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_inf.pdf` | 453527 | `a1844b403313dd14ff8d838f18f8a78ae53e9528b3754dc40ac58b2098a55ae0` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_inf.png` | 714222 | `daad57c1ad94591c89a0c45f8359075c3fffb0b387cd74b350ef2d33927b4481` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_n.pdf` | 454146 | `ee908491ffb242a184718c20223be67bf8be0fffe73f81a37e4eaaf493414a9e` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig09_residuals_tau_n.png` | 761458 | `ba766545a20f0732737f707cf05f1070d016fadbe8624d9d703c5170d4f80a0a` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig10_positivity_by_model_target.pdf` | 24285 | `b10daa81580c59ef9fea1573e143716286eaf26ca67a5305982436b3fdff7d55` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig10_positivity_by_model_target.png` | 186709 | `1540b6ac4854b407cdc7993c0f19a24e371e48ef25685adb4edb842e65fdc453` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig11_hlc_identity_check.pdf` | 23671 | `4196676126121ea298693102e368da9a687b5d2910f73e8e9a4a745a06e4c262` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig11_hlc_identity_check.png` | 74395 | `6a826c530f6be77de028faa930284e8441338044e0849804b8c389edad079653` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig12_performance_vs_parameters.pdf` | 27495 | `40c36cd7ec9ec9f1554b2300d91c682ae918bb1d363ac8cd55bd57087c1a6338` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig12_performance_vs_parameters.png` | 203370 | `58ff5669b072766512f371681f15a1dcf51aca6eb57b2a9e1d5749ea48777ba9` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig13_inference_resources.pdf` | 22764 | `1b45e592c281adef8668908fa526b1fb4f77fbeba027062b1c4a9bc205af6bc1` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig13_inference_resources.png` | 75307 | `bd4c4fc64f5cdf9b8088a6fb4691a333f56852751918844b4532d559cbff1b08` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig14_interbatch_variability_mae_cv.pdf` | 27326 | `e85be7285a3018de2392efbf165afca921f33d9a6a17ff9fc7978ea934a7543e` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig14_interbatch_variability_mae_cv.png` | 221701 | `c4f984dc21b3191a6b4a09a1bea411dbeea11f7834de9a9ea7be1c879a1a0350` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig15_global_dashboard.pdf` | 40712 | `04a7caf7f96f2b8b994b0f43959890c2556f98e9b384edd5fe08412366c0939c` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/fig15_global_dashboard.png` | 256741 | `955f3c9a47679ceac175c938ba5e0e8e8d874184afad2e2dd12e0c3ca904f03d` | Figure PNG/PDF/manifeste | ALLOW |
| `reports/kaggle/final_test_campaign/figures/figure_manifest.json` | 10546 | `70455e086f0975c05de8a87ebc1705d06e43bdd4c10c7f3814c6182c0542d855` | Figure PNG/PDF/manifeste | ALLOW |
| `notebooks/release/coenergy_final_test_campaign_m0_m5_kaggle.ipynb` | 430922 | `ceadb2d452d6a1817d7ea4605a63d216728d3d29bc87c44ad4e763f7db5007a3` | Notebook exécuté local / notebook distant préparé | ALLOW |
| `notebooks/release/coenergy_h6_kaggle_final_campaign_m0_m5.ipynb` | 21968 | `3dd05c45ee0eb68f9d4bf06e1cb2027eac53b47172c6f32c9500ba9dd4dd9fce` | Notebook exécuté local / notebook distant préparé | ALLOW |
| `docs/reports/h9_reproducibility_audit.json` | 7990 | `4b0a86b3ec4233564abaa7bbfb56be1e962ad3c9e144c11525bac170f8d84382` | Audit reproductibilité / vérification README | ALLOW |
| `docs/reports/h9_reproducibility_audit.md` | 4284 | `e26f9c575c0adbebb853ccfa626fc5940af11cfdea2ff62de0920b8ae4980170` | Audit reproductibilité / vérification README | ALLOW |
| `docs/reports/h12_readme_update.json` | 1925 | `dc33a50e81de56d6ac2ef6fc9eda5c0e0bb23910201b2777d405ce5f4735274a` | Audit reproductibilité / vérification README | ALLOW |
| `docs/reports/h12_readme_update.md` | 1930 | `111a84136059c907a8784dbc21cc3f743cb299b3b37baf47262b0cad6daf39dc` | Audit reproductibilité / vérification README | ALLOW |
| `docs/reports/h11_campaign_commit_audit.json` | n/a | `self-excluded` | Audit allowlist | ALLOW |
| `docs/reports/h11_campaign_commit_audit.md` | n/a | `self-excluded` | Audit allowlist | ALLOW |

## Fichiers exclus (extrait individuel)

| Fichier | Taille | Motif | Décision |
|---|---:|---|---|
| `reports/kaggle/final_test_campaign/report.json` | 473539 | Contient chemin absolu local dataset_root; rapport Markdown publié à la place | EXCLUDE |
| `reports/kaggle/final_test_campaign/data_manifest.json` | 2117 | Contient chemin absolu local dataset_root | EXCLUDE |
| `reports/kaggle/final_test_campaign/execution_journal.json` | 2608 | Contient chemin absolu local output_dir | EXCLUDE |
| `reports/kaggle/final_test_campaign/execution_journal.md` | 1267 | Contient chemin absolu local output_dir | EXCLUDE |
| `reports/kaggle/final_test_campaign/access_lease.json` | 2045 | Preuve locale avec dataset_root absolu; exclue du dépôt | EXCLUDE |
| `reports/kaggle/final_test_campaign/access_journal.jsonl` | 3975 | Preuve locale avec dataset_root absolu; exclue du dépôt | EXCLUDE |
| `docs/reports/final_test_campaign/audit_phase_i.json` | 44124 | Contient project_root absolu local | EXCLUDE |
| `reports/kaggle/final_test_campaign/kaggle_private_notebook_metadata.json` | 1316 | Métatdonnées de hash obsolètes par rapport au notebook final; preuve historique conservée localement | EXCLUDE |
| `docs/reports/h6_kaggle_execution/h6_pre_execution_controls.json` | 6326 | Contient des littéraux de motifs de scan secrets (faux positifs) ; exclu pour éviter faux signalements | EXCLUDE |
| `docs/reports/final_test_campaign/notebook_run1_inference_complete.ipynb` | 26645 | Copie partielle run1 avec sorties/chemins locaux ; preuve locale conservée hors commit | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M0_predictions.csv` | 52533490 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M0_predictions.parquet` | 13090598 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M1_predictions.csv` | 52633122 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M1_predictions.parquet` | 25248315 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M2_predictions.csv` | 52632732 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M2_predictions.parquet` | 25271980 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M3_predictions.csv` | 52632542 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M3_predictions.parquet` | 25305965 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M4_predictions.csv` | 52632685 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M4_predictions.parquet` | 25313325 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M5_predictions.csv` | 52632002 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |
| `reports/kaggle/final_test_campaign/predictions/M5_predictions.parquet` | 25307201 | Prédictions de test volumineuses (test-dérivées, >50 Mo/fichier) et Parquet ignoré; non publiées dans Git | EXCLUDE |

## Groupes exclus

- `reports/kaggle/h6_kaggle_preparation/code_bundle/` : Bundle binaire/dupliqué de code, checkpoints et configs (6,7 Mo, .pt) déjà couverts par sources; non publié dans Git ; ignoré par .gitignore (`EXCLUDE`)
- `reports/kaggle/h6_kaggle_preparation/kernel_staging/` : Copie de staging du notebook H6 kaggle + metadata ; non nécessaire dans Git ; ignorée (`EXCLUDE`)
- `reports/kaggle/raw/` : Preuves brutes Kaggle/checkpoints volumineuses ignorées par Git (`EXCLUDE`)
- `Batchs/` : Données brutes interdites (jamais publier, ignorées) (`EXCLUDE`)
- `reports/kaggle/final_test_campaign/predictions/` : Prédictions volumineuses/sensibles de test; exclues (`EXCLUDE`)

## Politique de staging

- Utiliser exclusivement `git add <chemin individuel>` pour les entrées `ALLOW`.
- Ne jamais utiliser `git add .` ou `git add -A`.
- Ne pas inclure `JOURNAL.md` modifié préexistamment, ni les autres fichiers d'audit historiques non listés.
- Vérifier `git diff --cached --name-only` et `git diff --cached --check` avant commit.
- Ne pas publier de tokens, credentials, secrets, clés privées, données brutes 35–40, dataset final, prédictions volumineuses ou checkpoints.

## Verdict H11

**`READY`** — allowlist précise prête pour staging/commit sélectif ; sécurité des données et intégrité scientifique prioritaires.
