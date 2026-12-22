"""Extract empirical LEO encounter geometry and covariance statistics from ESA Kelvins CDM data.

Reads `data/raw/kelvins.zip` (Zenodo 4463683) grouped strictly by `event_id` (last CDM per event)
and saves compact summary quantiles to `experiments/configs/kelvins_stats.yaml` so the scenario
generator can sample Kelvins-informed miss distances, relative speeds, and RTN covariances.
"""

from __future__ import annotations

from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import yaml


def extract_kelvins_summary(
    zip_path: Path = Path("data/raw/kelvins.zip"),
    out_yaml: Path = Path("experiments/configs/kelvins_stats.yaml"),
) -> dict:
    """Parse ESA Kelvins train_data.csv (last CDM per event_id) and compute empirical quantiles."""
    import io
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith("train_data.csv")]
        zip_names = [n for n in zf.namelist() if n.endswith("train_data.zip")]
        usecols = {
            "event_id",
            "time_to_tca",
            "miss_distance",
            "relative_speed",
            "t_sigma_r",
            "t_sigma_t",
            "t_sigma_n",
            "c_sigma_r",
            "c_sigma_t",
            "c_sigma_n",
            "t_h_apo",
            "t_h_per",
            "risk",
        }
        if csv_names:
            with zf.open(csv_names[0]) as f:
                df = pd.read_csv(f, usecols=lambda c: c in usecols)
        elif zip_names:
            with zf.open(zip_names[0]) as nested_bytes:
                with zipfile.ZipFile(io.BytesIO(nested_bytes.read()), "r") as nzf:
                    inner_csv = [n for n in nzf.namelist() if n.endswith(".csv")][0]
                    with nzf.open(inner_csv) as f:
                        df = pd.read_csv(f, usecols=lambda c: c in usecols)
        else:
            raise FileNotFoundError(f"train_data.csv/zip not found inside {zip_path}: {zf.namelist()}")

    # One row per unique event_id (latest CDM = smallest time_to_tca)
    df_last = df.sort_values(["event_id", "time_to_tca"]).groupby("event_id", as_index=False).first()

    # Filter to valid LEO events (altitude 350-900 km) with finite positive sigmas
    if "t_h_apo" in df_last.columns and "t_h_per" in df_last.columns:
        alt_km = 0.5 * (df_last["t_h_apo"] + df_last["t_h_per"])
        leo_mask = (alt_km >= 350.0) & (alt_km <= 900.0)
        df_leo = df_last[leo_mask].copy()
    else:
        df_leo = df_last.copy()

    def _quantiles(series: pd.Series, lo_clip: float = 0.0, hi_clip: float = 1e9) -> dict[str, float]:
        s = series.dropna()
        s = s[(s > lo_clip) & (s < hi_clip)]
        if len(s) == 0:
            return {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
        qs = np.percentile(s.to_numpy(dtype=np.float64), [10, 25, 50, 75, 90])
        return {k: float(v) for k, v in zip(["p10", "p25", "p50", "p75", "p90"], qs)}

    summary = {
        "source": "ESA Kelvins Collision Avoidance Challenge (Zenodo 4463683)",
        "total_cdms": int(len(df)),
        "total_events": int(len(df_last)),
        "leo_events": int(len(df_leo)),
        "miss_distance_m": _quantiles(df_leo["miss_distance"], 0.0, 50000.0),
        "relative_speed_m_s": _quantiles(df_leo["relative_speed"], 100.0, 20000.0),
        "t_sigma_r_m": _quantiles(df_leo["t_sigma_r"], 0.1, 5000.0),
        "t_sigma_t_m": _quantiles(df_leo["t_sigma_t"], 0.1, 20000.0),
        "t_sigma_n_m": _quantiles(df_leo["t_sigma_n"], 0.1, 5000.0),
        "c_sigma_r_m": _quantiles(df_leo["c_sigma_r"], 0.1, 5000.0),
        "c_sigma_t_m": _quantiles(df_leo["c_sigma_t"], 0.1, 50000.0),
        "c_sigma_n_m": _quantiles(df_leo["c_sigma_n"], 0.1, 5000.0),
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(summary, f, sort_keys=False)
    return summary


if __name__ == "__main__":
    s = extract_kelvins_summary()
    print(f"Extracted Kelvins stats: {s['total_cdms']} CDMs, {s['total_events']} events ({s['leo_events']} LEO)")
    for k in ("miss_distance_m", "relative_speed_m_s", "t_sigma_r_m", "t_sigma_t_m", "c_sigma_r_m", "c_sigma_t_m"):
        print(f"  {k}: {s[k]}")
