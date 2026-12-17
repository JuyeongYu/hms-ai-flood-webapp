"""학습자료 구성: 입력자료 엑셀 구조(Target/WL/RF/RF_cum3/RF_cum6)를 그대로 따른다"""
import numpy as np, pandas as pd
from .config import STATIONS
from . import inputs as I

_H = {"df": None, "mt": None}
def hourly():
    """INPUT 폴더에서 만든 1시간 자료(수위는 기준영점으로 변환됨). INPUT이 바뀌면 자동으로 다시 만든다."""
    if _H["df"] is None or I.is_stale():
        _H["df"] = I.load_hourly()
    return _H["df"]

def reset(): _H["df"] = None

def basin_rain(code, h=None):
    h = hourly() if h is None else h
    if f"RF_basin_{code}" in h: return h[f"RF_basin_{code}"]
    rf = [f"RF_{c}" for c in STATIONS[code]["rf"] if f"RF_{c}" in h]
    return h[rf].mean(axis=1)

def build(code: str, h=None, max_gap_h=3):
    """관측 학습자료(1시간). 결측 3시간 이하는 선형보간, 초과 구간은 그대로 결측으로 남겨 학습에서 빠지게 한다."""
    h = hourly() if h is None else h; st = STATIONS[code]
    df = pd.DataFrame(index=h.index)
    df["Target"] = h[f"WL_{code}"] if f"WL_{code}" in h else np.nan
    for c in st["wl"]: df[f"WL_{c}"] = h[f"WL_{c}"] if f"WL_{c}" in h else np.nan
    for c in st["rf"]: df[f"RF_{c}"] = h[f"RF_{c}"] if f"RF_{c}" in h else np.nan
    rf_cols = [f"RF_{c}" for c in st["rf"]]
    # 유역평균강우: 티센계수 표가 있으면 티센 가중평균(HMS 입력과 같은 기준), 없으면 지점정보 강우관측소 단순평균
    df["RF_mean"] = basin_rain(code, h).reindex(df.index) if f"RF_basin_{code}" in h else df[rf_cols].mean(axis=1)
    df["RF_cum3"] = df["RF_mean"].rolling(3, min_periods=1).sum()
    df["RF_cum6"] = df["RF_mean"].rolling(6, min_periods=1).sum()
    wl_cols = ["Target"] + [f"WL_{c}" for c in st["wl"]]
    filled = df[wl_cols].isna()
    df[wl_cols] = df[wl_cols].interpolate(limit=max_gap_h, limit_area="inside")
    df["interp_flag"] = (filled & df[wl_cols].notna()).any(axis=1).astype(int)
    df["source"] = "obs"; df["scenario_id"] = ""; df["extrapolated"] = 0
    return df

def quality_report(df):
    rows = []
    for c in df.columns:
        if df[c].dtype.kind not in "fi" or c in ("interp_flag", "extrapolated"): continue
        rows.append(dict(항목=c, 자료수=int(df[c].notna().sum()), 결측률=f"{df[c].isna().mean()*100:.1f}%",
                         최소=round(df[c].min(), 2), 최대=round(df[c].max(), 2)))
    return pd.DataFrame(rows)

def scenario_rows(code, rain: pd.Series, wl: pd.Series, ext: np.ndarray, sid: str, n_gauges: int):
    """HMS 시나리오 결과를 관측 학습자료와 같은 열 구조로 변환 (강우는 유역평균을 각 관측소에 동일 배분)"""
    st = STATIONS[code]
    df = pd.DataFrame(index=wl.index)
    df["Target"] = wl.values
    r = rain.reindex(wl.index).fillna(0)
    for c in st["rf"]: df[f"RF_{c}"] = r.values
    df["RF_mean"] = r.values
    df["RF_cum3"] = df["RF_mean"].rolling(3, min_periods=1).sum()
    df["RF_cum6"] = df["RF_mean"].rolling(6, min_periods=1).sum()
    df["interp_flag"] = 0; df["source"] = "sim"; df["scenario_id"] = sid; df["extrapolated"] = ext.astype(int)
    return df
