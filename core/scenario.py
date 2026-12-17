"""강우 시나리오: S1 관측 재현, S2 관측 증폭, S3 확률강우(Huff 3분위), S4 S3×기후변화 증가율"""
import numpy as np, pandas as pd
from .config import PROB_RAIN, DURATIONS, THIESSEN_KM2, HUFF_24_Q3

def basin_weights(stations=PROB_RAIN.keys()):
    w = pd.Series({k: THIESSEN_KM2[k] for k in stations}); return w / w.sum()

def design_depth(T: int, dur_min: int) -> float:
    """유역 평균 확률강우량(mm): 관측소별 지속기간 보간 후 Thiessen 가중 (면적감소계수 미적용)"""
    w = basin_weights(); tot = 0.0
    for st, wt in w.items():
        tot += wt * np.interp(np.log(dur_min), np.log(DURATIONS), PROB_RAIN[st][T])
    return float(tot)

def huff_hyetograph(depth: float, dur_hr: int, coef=HUFF_24_Q3):
    x = np.linspace(0, 100, dur_hr + 1)
    Y = np.polyval(coef, x); Y = np.clip(Y, 0, None)
    Y = (Y - Y[0]) / (Y[-1] - Y[0]) * 100.0        # 0~100%로 정규화
    Y = np.maximum.accumulate(Y)
    return np.diff(Y) / 100.0 * depth

def make(kind, start, obs_rain: pd.Series = None, factor=1.0, T=100, dur_hr=18, cc_pct=0.0,
         pre_hr=24, post_hr=72):
    """반환: 1시간 유역평균강우 Series (index=시간끝)"""
    start = pd.Timestamp(start)
    if kind in ("S1", "S2"):
        r = obs_rain.copy() * (factor if kind == "S2" else 1.0)
        return r.rename("rain")
    depth = design_depth(T, dur_hr * 60) * (1 + cc_pct / 100.0 if kind == "S4" else 1.0)
    h = huff_hyetograph(depth, dur_hr)
    vals = np.r_[np.zeros(pre_hr), h, np.zeros(post_hr)]
    idx = pd.date_range(start + pd.Timedelta(hours=1), periods=len(vals), freq="1h")
    return pd.Series(vals, idx, name="rain")
