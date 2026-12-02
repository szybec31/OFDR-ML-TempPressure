"""
Wpływ usunięcia poziomów temperatury (klucz konfiguracji "exclude_temperatures").

Średnie z wariantu z wykluczeniem i bez wykluczenia nie są wprost porównywalne: wariant z
wykluczeniem nie ma w teście usuniętych temperatur (np. w LOTO znika najtrudniejszy fold dT = 0).
Dlatego porównanie jest parowane na TYCH SAMYCH próbkach testowych:
    - odniesienie = wariant o tym samym schemacie podziału ("split") i bez wykluczeń,
    - z predykcji odniesienia usuwane są próbki z wykluczonych temperatur,
    - predykcje obu wariantów łączone są po (grupa testowa, sample_id),
    - RMSE liczone w każdej grupie testowej i uśredniane po grupach (jak results_table),
      dodatkowo RMSE pooled i liczba grup, w których wariant z wykluczeniem jest lepszy.
Różnica wynika więc wyłącznie z innych danych treningowych (i kalibracyjnych).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import TARGET_UNITS, temperature_target


def _excluded(cfg):
    return [float(v) for v in (cfg.get("exclude_temperatures") or [])]


def _keep_mask(values, levels):
    keep = np.ones(len(values), dtype=bool)
    for v in levels:
        keep &= ~np.isclose(values, v, atol=1e-6)
    return keep


def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else np.nan


def exclusion_effect(infos, cfgs, targets):
    """infos / cfgs: nazwa wariantu -> wynik build_report (z predykcjami) / konfiguracja wariantu."""
    rows = []
    refs = {cfg["split"]: name for name, cfg in cfgs.items() if not _excluded(cfg)}
    for name, cfg in cfgs.items():
        levels = _excluded(cfg)
        ref = refs.get(cfg["split"])
        if not levels or ref is None:
            continue
        t_col = temperature_target(cfg)
        pe = infos[name]["predictions"]
        pr = infos[ref]["predictions"]
        pe = pe[pe["subset"] == "test"]
        pr = pr[pr["subset"] == "test"]
        pr = pr[_keep_mask(pr[t_col].to_numpy(dtype=float), levels)]
        for m in cfg["models"]:
            e, r = pe[pe["model"] == m], pr[pr["model"] == m]
            if e.empty or r.empty:
                continue
            keys = ["test_group", "sample_id"]
            cols = keys + targets + [f"{t}_pred" for t in targets]
            j = e[cols].merge(r[cols], on=keys, suffixes=("_excl", "_ref"))
            if j.empty:
                continue
            row = {"split": cfg["split"], "variant": name, "reference": ref,
                   f"excluded_{t_col}": ", ".join(f"{v:g}" for v in levels), "model": m,
                   "n_test_groups": j["test_group"].nunique(), "n_samples": len(j)}
            for t in targets:
                err_e = j[f"{t}_pred_excl"] - j[f"{t}_excl"]
                err_r = j[f"{t}_pred_ref"] - j[f"{t}_ref"]
                per_group = pd.DataFrame({"g": j["test_group"], "e": err_e, "r": err_r}).groupby("g").agg(
                    e=("e", _rmse), r=("r", _rmse))
                row[f"{t}_rmse_ref"] = per_group["r"].mean()
                row[f"{t}_rmse_excl"] = per_group["e"].mean()
                row[f"{t}_rmse_diff"] = row[f"{t}_rmse_excl"] - row[f"{t}_rmse_ref"]
                row[f"{t}_rmse_diff_pct"] = (row[f"{t}_rmse_diff"] / row[f"{t}_rmse_ref"] * 100
                                             if row[f"{t}_rmse_ref"] else np.nan)
                row[f"{t}_rmse_pooled_ref"] = _rmse(err_r)
                row[f"{t}_rmse_pooled_excl"] = _rmse(err_e)
                row[f"{t}_wins_excl"] = f"{int((per_group['e'] < per_group['r']).sum())}/{len(per_group)}"
            rows.append(row)
    return pd.DataFrame(rows)


def plot_exclusion_effect(effect, out_dir, targets):
    """Jeden wykres na schemat podziału: zmiana RMSE (excluded - reference) dla każdego modelu."""
    for split, g in effect.groupby("split", sort=False):
        models = list(dict.fromkeys(g["model"]))
        variants = list(dict.fromkeys(g["variant"]))
        fig, axes = plt.subplots(1, len(targets), figsize=(6.5 * len(targets), 4.8), squeeze=False)
        w = 0.8 / max(len(variants), 1)
        x = np.arange(len(models))
        excl_col = [c for c in g.columns if c.startswith("excluded_")][0]
        for ax, t in zip(axes[0], targets):
            for i, v in enumerate(variants):
                gv = g[g["variant"] == v].set_index("model").reindex(models)
                label = f"without {excl_col.replace('excluded_', '')} = {gv[excl_col].dropna().iloc[0]}"
                ax.bar(x + (i - (len(variants) - 1) / 2) * w, gv[f"{t}_rmse_diff"], w, label=label)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45, ha="right")
            ax.set_ylabel(f"RMSE {t} change [{TARGET_UNITS.get(t, '')}]")
            ax.set_title(f"{t}: excluded - reference (negative = removal helps)")
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].legend(fontsize=8)
        fig.suptitle(f"Effect of removing temperature levels, split = {split} (same test samples)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"exclusion_effect_{split}.png"), dpi=150)
        plt.close(fig)
