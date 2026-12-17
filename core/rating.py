"""수위-유량 관계곡선: input/수위유량곡선.csv (Q = a(h−b)^c, 수위는 기준영점 기준)"""
import numpy as np
from . import config as C


def _segs(segs):
    s = segs if segs is not None else C.rating()
    if not s: raise ValueError(f"{C.target()} 지점의 수위-유량 관계곡선이 input/수위유량곡선.csv에 없습니다")
    return s


def h_to_q(h, segs=None):
    segs = _segs(segs); h = np.asarray(h, float); q = np.full(h.shape, np.nan)
    for i, (lo, hi, a, b, c) in enumerate(segs):
        m = (h >= lo) & ((h < hi) | (i == len(segs) - 1))
        q[m] = a * (h[m] - b) ** c
    return q


def q_to_h(q, segs=None):
    """유량→수위. 반환: (수위, 외삽여부). 하한 미만은 하한 수위로 둔다."""
    segs = _segs(segs); q = np.asarray(q, float); h = np.full(q.shape, np.nan); ext = np.zeros(q.shape, bool)
    for lo, hi, a, b, c in segs:
        qlo, qhi = a * (lo - b) ** c, a * (hi - b) ** c
        m = (q >= qlo) & (q < qhi)
        h[m] = b + (q[m] / a) ** (1 / c)
    lo, hi, a, b, c = segs[-1]
    m = q >= a * (hi - b) ** c
    h[m] = b + (q[m] / a) ** (1 / c); ext[m] = True
    lo0, _, a0, b0, c0 = segs[0]
    m = q < (a0 * (lo0 - b0) ** c0 if lo0 > b0 else 0.0)
    h[m] = lo0
    return h, ext


def datum_offset(period=("2020", "2022"), q_min=30.0):
    """관계곡선 수위와 학습기간 관측 수위(기준영점)의 차이(m) = 하상·흐름 변화.
    학습기간 관측 (수위, 유량) 쌍에서 '곡선 수위 − 관측 수위'의 중앙값 (Q≥30 m³/s). 유량 자료가 없으면 0."""
    from .dataset import hourly
    code = C.target(); h = hourly()
    if f"Q_{code}" not in h or f"WL_{code}" not in h: return 0.0
    d = h[[f"WL_{code}", f"Q_{code}"]].dropna()
    g = d.loc[period[0]:period[1]]; g = g[g[f"Q_{code}"] >= q_min]
    if len(g) < 10: return 0.0
    return float(np.median(q_to_h(g[f"Q_{code}"].values)[0] - g[f"WL_{code}"].values))


_OFF = {}
def q_to_h_train(q):
    """학습자료용 수위(기준영점): 관계곡선으로 환산 후 학습기간 하천 상태로 보정"""
    k = C.target()
    if k not in _OFF: _OFF[k] = datum_offset()
    h, ext = q_to_h(q); return h - _OFF[k], ext


def offset_breakdown():
    off = datum_offset()
    return dict(total=round(off, 2), datum=round(C.datum_shift(C.target()), 2), channel=round(off, 2))
