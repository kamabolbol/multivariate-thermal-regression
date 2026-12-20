# Intégrité du protocole et du verrou — préparation finalisation

- **Date** : 2026-12-19
- **Protocole** : `internal_v001` (`coenergy_final_v001`)
- **Verrou** : `configs/final_protocol.lock.json`
- **SHA-256 fichier verrou** : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d`
- **SHA-256 attendu** : `7c4224b6c452f14a273d7e507e2172276e88de3d4e3a2bf4b3a9b6633971b69d` → **conforme**
- **Split** : `configs/splits/internal_v001.json`
  - SHA-256 fichier : `f25df013927bc9c9c5ec0b36ffa5da87a68cef980b8a4d00ae9a2e45af7a88b6`
  - Hash canonique (manifeste) : `c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5`
  - Conforme au `split_manifest_hash` du verrou.

## État du verrou

Lecture via `scripts/check_final_protocol.py --lock configs/final_protocol.lock.json` :

```json
{
  "ok": true,
  "protocol_version": "coenergy_final_v001",
  "schema_version": "coenergy_final_protocol_lock_v1",
  "selected_candidate": null,
  "candidate_run_ids": [],
  "release_run_ids": [],
  "test_access_authorized": false,
  "historical_29_34_for_selection": false,
  "split_manifest_hash": "c3f6d56e56a6097e111efbd448ff3dbf609b809164ed37fc122db706a7d72db5",
  "normalization_hash": "db16ab5c5777e1dc02c403a8a17aa44854d0461c663f9217329c125e8306dd28",
  "checksum": "405a454c2b05e6b1dcf2d921854b09e9325eb6d3574d4c79497245d1cc3a5817",
  "mlflow_accessed": false
}
```

Autres champs de contrôle :

- `test_batch_ids` : `[35, 36, 37, 38, 39, 40]`
- `human_approval_required` : `true`
- `split_manifest.test_batches_accessed` : `false`
- `split_version` : `internal_v001`
- `source_batches` : `[1 … 28]`
- `train_batch_ids` : `[1 … 28]`
- `val_batch_ids` : `null`
- `n_train_rows` : `1 260 000`
- `n_val_rows` : `140 000`

## Fichiers vérifiés par le contrôle de protocole

```text
configs/model_registry.toml
configs/models/m2_cnn1d.yaml
configs/models/m2_cnn1d_100e.yaml
configs/models/m3_gru.yaml
configs/models/m4_cnn_gru.yaml
configs/protocols/deep_ensemble_v001.yaml
configs/protocols/hypotheses_v001.yaml
configs/protocols/multiseed_v001.yaml
configs/protocols/physics_informed_v001.yaml
configs/splits/internal_v001.json
docs/decisions/physics_informed_decision_v001.md
docs/protocols/coenergy_final_protocol.md
```

## Protection des batches scellés

- **Aucun accès** aux batches 35–40 lors de cette préparation : pas de listing, pas de `stat`, pas de hash, pas de chargement, pas de lecture de métadonnées.
- Le répertoire `Batchs/` n’a pas été inspecté.
- L’absence d’accès est attestée par `test_access_authorized=false`, `test_batch_ids=[35…40]`, et par les manifestes des runs internes (`test_used=false`, `test_batches_accessed=false`).
- Les batches 29–34 restent hors du périmètre de sélection (`historical_29_34_for_selection=false`).

## Verdict

**Protocole intact.** Le verrou n’a pas été modifié, les splits historiques ne l’ont pas été, et aucun batch scellé n’a été consulté.
