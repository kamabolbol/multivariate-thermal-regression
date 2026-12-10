"""Audit complet des 40 batchs : config, dimensions, distributions, homogénéité."""
from pathlib import Path
import torch
import numpy as np
import json

from util_assessement import load_single_batch

batch_files = sorted(Path(".").glob("batch_*.pt"),
                     key=lambda p: int(p.stem.split("_")[-1]))

print("=" * 70)
print(f"AUDIT DES {len(batch_files)} BATCHS")
print("=" * 70)

results = []

for i, f in enumerate(batch_files):
    b = load_single_batch(f)
    
    # Dimensions
    N = b.HLC.shape[0]
    T = b.indoor_temperature.shape[1]
    
    # Paramètres actifs
    active_params = []
    for j, pname in enumerate(b.solicitation_field_names):
        col = b.solicitation[:, j]
        if col.std().item() > 1e-6:
            active_params.append(pname)
    
    # Stats cibles
    ecart = (b.HLC - b.Hb.sum(dim=1)).abs().max().item()
    
    res = {
        "name": f.name,
        "N": N,
        "T": T,
        "n_active_params": len(active_params),
        "active_params": active_params,
        "HLC_mean": b.HLC.mean().item(),
        "HLC_std": b.HLC.std().item(),
        "HLC_min": b.HLC.min().item(),
        "HLC_max": b.HLC.max().item(),
        "HLC_mit_mean": b.Hb[:, 0].mean().item(),
        "HLC_ext_mean": b.Hb[:, 1].mean().item(),
        "tau_b_mean": b.CDT[:, 0].mean().item(),
        "tau_n_mean": b.CDT[:, 1].mean().item(),
        "tau_inf_mean": b.CDT[:, 2].mean().item(),
        "ecart_max": ecart,
        "Hb_min": b.Hb.min().item(),
        "CDT_min": b.CDT.min().item(),
        "nan_HLC": torch.isnan(b.HLC).sum().item(),
        "nan_Hb": torch.isnan(b.Hb).sum().item(),
        "nan_CDT": torch.isnan(b.CDT).sum().item(),
    }
    results.append(res)
    
    status = "OK" if ecart < 1e-3 else f"ÉCART={ecart:.2e}"
    print(f"[{i+1:2d}/40] {f.name:15s} N={N:6d} T={T:4d} "
          f"params={len(active_params):2d} HLC={res['HLC_mean']:6.1f} "
          f"tau_b={res['tau_b_mean']:6.1f} [{status}]")

# ============================================================
# RÉSUMÉ
# ============================================================
print("\n" + "=" * 70)
print("RÉSUMÉ")
print("=" * 70)

Ns = [r["N"] for r in results]
Ts = [r["T"] for r in results]
n_params = [r["n_active_params"] for r in results]
HLC_means = [r["HLC_mean"] for r in results]
tau_b_means = [r["tau_b_mean"] for r in results]
ecarts = [r["ecart_max"] for r in results]

print(f"\n--- DIMENSIONS ---")
print(f"N    : min={min(Ns)}, max={max(Ns)}, unique={sorted(set(Ns))}")
print(f"T    : min={min(Ts)}, max={max(Ts)}, unique={sorted(set(Ts))}")

print(f"\n--- PARAMÈTRES ACTIFS ---")
print(f"Nombre de paramètres actifs : min={min(n_params)}, max={max(n_params)}")
param_configs = {}
for r in results:
    key = tuple(sorted(r["active_params"]))
    param_configs.setdefault(key, []).append(r["name"])
print(f"Configurations distinctes : {len(param_configs)}")
for config, names in param_configs.items():
    print(f"\n  Config ({len(names)} batchs) :")
    print(f"    Paramètres : {list(config)}")
    print(f"    Batchs     : {names}")

print(f"\n--- DISTRIBUTION HLC ---")
print(f"HLC_mean : min={min(HLC_means):.2f}, max={max(HLC_means):.2f}, "
      f"écart={max(HLC_means)-min(HLC_means):.2f}")
print(f"HLC_std  : moyenne={np.mean([r['HLC_std'] for r in results]):.2f}")

print(f"\n--- DISTRIBUTION tau_b ---")
print(f"tau_b_mean : min={min(tau_b_means):.2f}, max={max(tau_b_means):.2f}, "
      f"écart={max(tau_b_means)-min(tau_b_means):.2f}")

print(f"\n--- CONTRAINTE PHYSIQUE ---")
print(f"Écart max global : {max(ecarts):.6e}")
if max(ecarts) < 1e-3:
    print("→ Contrainte EXACTE sur tous les batchs")
else:
    print("→ Contrainte APPROXIMATIVE sur certains batchs")

print(f"\n--- NaN / Inf ---")
total_nan = sum(r["nan_HLC"] + r["nan_Hb"] + r["nan_CDT"] for r in results)
print(f"Total NaN sur tous les batchs : {total_nan}")

# ============================================================
# VERDICT HOMOGÉNÉITÉ
# ============================================================
print("\n" + "=" * 70)
print("VERDICT HOMOGÉNÉITÉ")
print("=" * 70)

hlc_range = max(HLC_means) - min(HLC_means)
hlc_global = np.mean(HLC_means)
ratio = hlc_range / hlc_global * 100

print(f"\nVariation HLC entre batchs : {ratio:.1f}%")
if ratio < 5:
    print("→ Batchs HOMOGÈNES → split par batch OK")
elif ratio < 15:
    print("→ Batchs LÉGÈREMENT HÉTÉROGÈNES → split par batch acceptable")
else:
    print("→ Batchs HÉTÉROGÈNES → envisager split par groupes")

# ============================================================
# SAUVEGARDE
# ============================================================
with open("audit_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nRésultats sauvegardés dans audit_results.json")

# Classement par HLC croissant (pour visualiser l'hétérogénéité)
print("\n--- BATCHS CLASSÉS PAR HLC MOYEN ---")
sorted_r = sorted(results, key=lambda r: r["HLC_mean"])
for r in sorted_r:
    print(f"  {r['name']:15s} HLC={r['HLC_mean']:6.2f}  tau_b={r['tau_b_mean']:6.2f}")
