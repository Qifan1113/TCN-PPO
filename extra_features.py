from __future__ import annotations

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


_DEFAULT_DATA_DIR = Path(os.environ.get("MISY_DATA_DIR", str(Path.home() / "Desktop" / "大学学习资料")))

# 允许用环境变量覆盖（方便把项目打包给同学/老师复现）
TERM_IV_FILE = Path(
    os.environ.get("MISY_TERM_IV_FILE", str(_DEFAULT_DATA_DIR / "510300.SH 1M-2M价值状态历史走势.xlsx"))
)
HV_CLOSE_FILE = Path(os.environ.get("MISY_HV_CLOSE_FILE", str(_DEFAULT_DATA_DIR / "沪深300ETF - 收盘价历史波动率.xlsx")))
HV_VOL_FILE = Path(os.environ.get("MISY_HV_VOL_FILE", str(_DEFAULT_DATA_DIR / "沪深300ETF - 成交量历史波动率.xlsx")))
VOL_SURFACE_FILE = Path(os.environ.get("MISY_VOL_SURFACE_FILE", str(_DEFAULT_DATA_DIR / "波动率曲面.xlsx")))
HS300_PANEL_FILE = Path(
    os.environ.get("MISY_HS300_PANEL_FILE", str(_DEFAULT_DATA_DIR / "沪深300 2020-01-01--2024-12-31.xlsx"))
)


def _guess_out_dir() -> Path:
    # Try to reuse the repo outputs folder for caching.
    # - If notebook sets MISY_OUT_DIR, follow it.
    # - Else infer from CWD: either .../misy-fin1 or .../misy-fin1/rsl.
    env = os.environ.get("MISY_OUT_DIR")
    if env:
        return Path(env)

    # Prefer the repo-local outputs folder (works even if CWD is elsewhere).
    try:
        repo_outputs = Path(__file__).resolve().parents[1] / "outputs"
        repo_outputs.mkdir(parents=True, exist_ok=True)
        return repo_outputs
    except Exception:
        pass

    cwd = Path.cwd().resolve()
    if (cwd / "outputs").exists():
        return cwd / "outputs"
    if (cwd.parent / "outputs").exists():
        return cwd.parent / "outputs"
    # fallback: keep cache under HOME
    return Path.home() / ".cache" / "misy-fin1"


OUT_DIR = _guess_out_dir()
OUT_DIR.mkdir(parents=True, exist_ok=True)
SANITIZED_DIR = OUT_DIR / "sanitized_xlsx"
SANITIZED_DIR.mkdir(parents=True, exist_ok=True)
_XL_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def sanitize_xlsx_styles_for_openpyxl(in_path: Path) -> Path:
    """Fix invalid NamedStyle definitions in some exported xlsx so openpyxl can read them."""
    out_path = SANITIZED_DIR / in_path.name
    if out_path.exists() and out_path.stat().st_mtime >= in_path.stat().st_mtime:
        return out_path

    with zipfile.ZipFile(in_path, "r") as zin, zipfile.ZipFile(out_path, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "xl/styles.xml":
                try:
                    root = ET.fromstring(data)
                    cell_styles = root.find("m:cellStyles", _XL_NS)
                    if cell_styles is not None:
                        i = 0
                        for cs in cell_styles.findall("m:cellStyle", _XL_NS):
                            name = cs.attrib.get("name")
                            if name is None or str(name).strip() == "":
                                cs.set("name", f"FixedStyle{i}")
                                i += 1
                        if "count" in cell_styles.attrib:
                            try:
                                cell_styles.set("count", str(len(cell_styles.findall("m:cellStyle", _XL_NS))))
                            except Exception:
                                pass
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                except Exception:
                    pass
            zout.writestr(info, data)

    return out_path


def read_excel_safe(path: Path, **kwargs) -> pd.DataFrame:
    """Read xlsx with pandas; if openpyxl chokes on invalid styles, read a sanitized copy."""
    try:
        return pd.read_excel(path, engine="openpyxl", **kwargs)
    except TypeError as e:
        msg = str(e)
        if "NamedCellStyle" in msg or "named_styles" in msg or "should be" in msg:
            fixed = sanitize_xlsx_styles_for_openpyxl(path)
            return pd.read_excel(fixed, engine="openpyxl", **kwargs)
        raise


def _roll_z(s: pd.Series, win: int = 20, minp: int = 10, shift: int = 1) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").astype(float)
    mu = s.rolling(win, min_periods=minp).mean().shift(shift)
    sd = s.rolling(win, min_periods=minp).std(ddof=0).shift(shift)
    return (s - mu) / (sd + 1e-8)


def _maybe_pct_to_decimal(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce").astype(float)
    med = float(x.dropna().median()) if x.notna().any() else np.nan
    if np.isfinite(med) and med > 1.5:
        return x / 100.0
    return x


def _load_term_iv(fp: Path) -> pd.DataFrame:
    if not fp.exists():
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    x = read_excel_safe(fp, sheet_name=0, header=2)
    if "日期" not in x.columns:
        raise ValueError(f"term IV file missing 日期 column: {fp}")
    x = x.rename(columns={"日期": "trade_date"})
    x["trade_date"] = pd.to_datetime(x["trade_date"].astype(str), format="%Y%m%d", errors="coerce")

    # 标准化列名：iv_{tenor}m_{mny}
    rename: dict[str, str] = {}
    for c in x.columns:
        if c == "trade_date":
            continue
        m = re.match(r"^\s*(\d+)M\s+(\d+(?:\.\d+)?)%价值状态IV\s*$", str(c))
        if not m:
            continue
        tenor_m = int(m.group(1))
        mny = m.group(2).replace(".", "p")
        rename[c] = f"iv_{tenor_m}m_{mny}"
    x = x.rename(columns=rename)

    keep = ["trade_date"] + [c for c in x.columns if c.startswith("iv_")]
    x = x[keep].copy()
    x = x.dropna(subset=["trade_date"]).sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    for c in x.columns:
        if c == "trade_date":
            continue
        x[c] = _maybe_pct_to_decimal(x[c])

    return x.reset_index(drop=True)


def _load_hv(fp: Path, prefix: str) -> pd.DataFrame:
    if not fp.exists():
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    # 这类 Wind 导出常见：第 1 行是品种名，第 2 行才是 HV5/HV10/... 表头
    x = read_excel_safe(fp, sheet_name=0, header=1)
    date_col = x.columns[0]
    x = x.rename(columns={date_col: "trade_date"}).copy()
    x["trade_date"] = pd.to_datetime(x["trade_date"], errors="coerce")
    x = x.dropna(subset=["trade_date"]).sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    rename = {}
    for c in x.columns:
        if c == "trade_date":
            continue
        m = re.match(r"^HV(\d+)\s*$", str(c), flags=re.IGNORECASE)
        if not m:
            continue
        rename[c] = f"{prefix}{m.group(1)}"
    x = x.rename(columns=rename)

    keep = ["trade_date"] + [c for c in x.columns if c.startswith(prefix)]
    x = x[keep].copy()
    for c in keep:
        if c == "trade_date":
            continue
        x[c] = pd.to_numeric(x[c], errors="coerce")
    return x.reset_index(drop=True)


def _load_vol_surface(fp: Path) -> pd.DataFrame:
    """Try to load a daily vol-surface time series and derive smile stats.

    Note: the file you currently have (波动率曲面.xlsx) is often a *snapshot surface*
    (tenor x moneyness) without a trade_date column, in which case we cannot merge it.
    """
    if not fp.exists():
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    try:
        x0 = read_excel_safe(fp, sheet_name=0, header=0)
    except Exception:
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    # Find a usable date column
    date_col = None
    for cand in ["trade_date", "日期", "交易日期", "时间", "Date"]:
        if cand in x0.columns:
            date_col = cand
            break

    if date_col is None:
        # Heuristic: first column might be dates (avoid noisy to_datetime on '1M/2M' snapshot tables)
        c0 = x0.columns[0]
        s0 = x0[c0].dropna().astype(str)
        head = s0.head(30)
        # Wind daily dates are often YYYYMMDD or ISO-like strings.
        is_yyyymmdd = head.str.match(r"^\\d{8}$").mean() > 0.6 if len(head) else False
        if is_yyyymmdd:
            dt = pd.to_datetime(head, format="%Y%m%d", errors="coerce")
            if dt.notna().mean() > 0.6:
                date_col = c0
        else:
            # If the first column contains many letters/Chinese (e.g., '1M','2M','标的到期日'), treat as snapshot.
            has_text = head.str.contains(r"[A-Za-z\\u4e00-\\u9fff]", regex=True).mean() > 0.3 if len(head) else True
            if not has_text:
                dt = pd.to_datetime(x0[c0], errors="coerce")
                if dt.notna().mean() > 0.6 and dt.nunique(dropna=True) > 50:
                    date_col = c0

    if date_col is None:
        # Likely a snapshot surface (no daily index)
        print(f"vol_surface: skip (no trade_date column, likely snapshot): {fp}")
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    x = x0.rename(columns={date_col: "trade_date"}).copy()
    x["trade_date"] = pd.to_datetime(x["trade_date"], errors="coerce")
    x = x.dropna(subset=["trade_date"]).sort_values("trade_date").drop_duplicates("trade_date", keep="last")

    # Collect moneyness columns like "70%"..."130%" (Wind style)
    mny_cols = []
    mny_vals = []
    for c in x.columns:
        if c == "trade_date":
            continue
        m = re.match(r"^\\s*(\\d+(?:\\.\\d+)?)%\\s*$", str(c))
        if m:
            mny_cols.append(c)
            mny_vals.append(float(m.group(1)) / 100.0)
    if not mny_cols:
        # Nothing we can derive robustly
        return x[["trade_date"]].reset_index(drop=True)

    # Make sure numeric
    vol = x[mny_cols].apply(pd.to_numeric, errors="coerce").astype(float) / 100.0
    vol = vol.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame({"trade_date": x["trade_date"].values})
    out["surf_mean"] = vol.mean(axis=1)
    out["surf_std"] = vol.std(axis=1, ddof=0)
    out["surf_p90_p10"] = vol.quantile(0.9, axis=1) - vol.quantile(0.1, axis=1)

    # Smile curvature proxy: use closest to 0.9/1.0/1.1 moneyness if available
    def _nearest_idx(target: float) -> int:
        return int(np.argmin([abs(v - target) for v in mny_vals]))

    i90, i100, i110 = _nearest_idx(0.9), _nearest_idx(1.0), _nearest_idx(1.1)
    c90, c100, c110 = mny_cols[i90], mny_cols[i100], mny_cols[i110]
    out["surf_curv_90_100_110"] = 0.5 * (vol[c90] + vol[c110]) - vol[c100]
    out["surf_skew_90_110"] = vol[c90] - vol[c110]

    return out.reset_index(drop=True)


def _load_hs300_panel_daily(fp: Path) -> pd.DataFrame:
    """Load HS300 constituents panel (Wind export) and aggregate into daily breadth/dispersion features."""
    if not fp.exists():
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    cache_fp = OUT_DIR / "hs300_panel_daily.csv"
    if cache_fp.exists() and cache_fp.stat().st_mtime >= fp.stat().st_mtime:
        try:
            return pd.read_csv(cache_fp, parse_dates=["trade_date"])
        except Exception:
            pass

    # This file can be large; only load required columns.
    cols = ["日期", "涨跌幅(%)", "换手率(%)"]
    x = read_excel_safe(fp, sheet_name=0, usecols=lambda c: c in cols)
    if "日期" not in x.columns:
        # Try a fallback: first column is date
        x = read_excel_safe(fp, sheet_name=0)
    if "日期" not in x.columns:
        print(f"hs300_panel: skip (missing 日期 column): {fp}")
        return pd.DataFrame({"trade_date": pd.Series([], dtype="datetime64[ns]")})

    x = x.rename(columns={"日期": "trade_date"}).copy()
    x["trade_date"] = pd.to_datetime(x["trade_date"], errors="coerce")
    x = x.dropna(subset=["trade_date"])

    # Return/turnover columns (pct -> decimal)
    if "涨跌幅(%)" in x.columns:
        ret = pd.to_numeric(x["涨跌幅(%)"], errors="coerce").astype(float) / 100.0
    else:
        ret = pd.Series(np.nan, index=x.index)

    if "换手率(%)" in x.columns:
        to = pd.to_numeric(x["换手率(%)"], errors="coerce").astype(float) / 100.0
    else:
        to = pd.Series(np.nan, index=x.index)

    tmp = pd.DataFrame({"trade_date": x["trade_date"].values, "ret": ret, "turnover": to})
    g = tmp.groupby("trade_date", sort=True)
    out = pd.DataFrame(
        {
            "trade_date": g.size().index,
            "hs300_cs_ret_mean": g["ret"].mean(),
            "hs300_cs_ret_std": g["ret"].std(ddof=0),
            "hs300_breadth_up": g["ret"].apply(lambda s: float((s > 0).mean()) if len(s) else np.nan),
            "hs300_breadth_down": g["ret"].apply(lambda s: float((s < 0).mean()) if len(s) else np.nan),
            "hs300_cs_turnover_mean": g["turnover"].mean(),
        }
    ).reset_index(drop=True)

    try:
        out.to_csv(cache_fp, index=False, encoding="utf-8-sig")
        print("hs300_panel: cached daily features:", cache_fp)
    except Exception:
        pass

    return out


def merge_extra_features(d: pd.DataFrame) -> pd.DataFrame:
    """Merge extra features into main table `d` (expects `trade_date`)."""
    if "trade_date" not in d.columns:
        raise ValueError("merge_extra_features requires d['trade_date']")

    out = d.copy()

    term = _load_term_iv(TERM_IV_FILE)
    hv_close = _load_hv(HV_CLOSE_FILE, prefix="hv_close_")
    hv_vol = _load_hv(HV_VOL_FILE, prefix="hv_vol_")
    surf = _load_vol_surface(VOL_SURFACE_FILE)
    hs300 = _load_hs300_panel_daily(HS300_PANEL_FILE)

    before = len(out)
    out = out.merge(term, on="trade_date", how="left")
    out = out.merge(hv_close, on="trade_date", how="left")
    out = out.merge(hv_vol, on="trade_date", how="left")
    out = out.merge(surf, on="trade_date", how="left")
    out = out.merge(hs300, on="trade_date", how="left")

    # Derived term-structure / skew / curvature (if available)
    if {"iv_1m_100", "iv_2m_100"}.issubset(out.columns):
        out["iv_term_2m1m"] = out["iv_2m_100"].astype(float) - out["iv_1m_100"].astype(float)

    if {"iv_1m_105", "iv_1m_95"}.issubset(out.columns):
        out["iv_skew_1m_105_95"] = out["iv_1m_105"].astype(float) - out["iv_1m_95"].astype(float)

    if {"iv_2m_105", "iv_2m_95"}.issubset(out.columns):
        out["iv_skew_2m_105_95"] = out["iv_2m_105"].astype(float) - out["iv_2m_95"].astype(float)

    if {"iv_1m_95", "iv_1m_100", "iv_1m_105"}.issubset(out.columns):
        out["iv_curv_1m"] = 0.5 * (out["iv_1m_95"].astype(float) + out["iv_1m_105"].astype(float)) - out[
            "iv_1m_100"
        ].astype(float)

    # Vol risk premium proxy (needs iv_atm1m from main table)
    if ("iv_atm1m" in out.columns) and ("hv_close_30" in out.columns):
        out["vrp_iv_hv30"] = out["iv_atm1m"].astype(float) - out["hv_close_30"].astype(float)

    # Rolling z features (all shifted by 1 day)
    z_bases: Iterable[str] = [
        "iv_term_2m1m",
        "iv_skew_1m_105_95",
        "iv_skew_2m_105_95",
        "iv_curv_1m",
        "vrp_iv_hv30",
        "hv_close_5",
        "hv_close_10",
        "hv_close_15",
        "hv_close_30",
        "hv_vol_5",
        "hv_vol_10",
        "hv_vol_15",
        "hv_vol_30",
        # vol surface (if available)
        "surf_mean",
        "surf_std",
        "surf_p90_p10",
        "surf_curv_90_100_110",
        "surf_skew_90_110",
        # hs300 breadth/dispersion (if available)
        "hs300_cs_ret_mean",
        "hs300_cs_ret_std",
        "hs300_breadth_up",
        "hs300_breadth_down",
        "hs300_cs_turnover_mean",
    ]
    for c in z_bases:
        if c in out.columns:
            out[f"{c}_z20"] = _roll_z(out[c], win=20, minp=10, shift=1)

    # A simple composite risk score (higher => more risk-off).
    # Components are already shifted by 1 day if they are *_z20.
    risk = 0.0
    if "hv_close_30_z20" in out.columns:
        risk = risk + 0.5 * out["hv_close_30_z20"].astype(float)
    if "hs300_cs_ret_std_z20" in out.columns:
        # Cross-sectional dispersion tends to spike in stress regimes.
        risk = risk + 0.3 * out["hs300_cs_ret_std_z20"].astype(float)
    if "opt_liq_z20" in out.columns:
        # Missing liquidity signal => treat as neutral (0), avoid dropping too many rows.
        risk = risk + 0.2 * (-out["opt_liq_z20"].astype(float).fillna(0.0))
    if isinstance(risk, (int, float)) or (hasattr(risk, "shape")):
        out["risk_score"] = risk

    print(
        "merged extra features:",
        before,
        "->",
        len(out),
        "| term_cov(iv_1m_100):",
        float(out["iv_1m_100"].notna().mean()) if "iv_1m_100" in out.columns else None,
        "| hv_close_cov(hv_close_30):",
        float(out["hv_close_30"].notna().mean()) if "hv_close_30" in out.columns else None,
        "| hs300_cov(cs_ret_std):",
        float(out["hs300_cs_ret_std"].notna().mean()) if "hs300_cs_ret_std" in out.columns else None,
    )

    return out
