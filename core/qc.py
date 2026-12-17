"""수위 이상치 자동 탐지 + 사용자 수정(제거/보간/유지) + 수정 이력"""
import numpy as np, pandas as pd

def detect(s: pd.Series, spike_m=0.3, flat_n=36, lo=None, hi=None):
    """10분 수위 시계열의 이상치 후보.
    spike: 직전 대비 spike_m 이상 급변 후 곧바로 되돌아오는 값(상승·하강 연속 확인)
    flat : 같은 값이 flat_n회(기본 6시간) 이상 반복되며 강우가 있는 경우는 별도 판단
    range: 관측 가능 범위 밖, missing: 결측"""
    f = pd.DataFrame(index=s.index)
    d1 = s.diff(); d2 = s.shift(-1) - s
    f["spike"] = (d1.abs() >= spike_m) & (d2.abs() >= spike_m) & (np.sign(d1) != np.sign(d2))
    f["jump"] = (d1.abs() >= spike_m) & ~f["spike"]          # 급변(실제 홍수 상승일 수 있음 → 검토 대상)
    run = s.groupby((s != s.shift()).cumsum()).transform("size")
    f["flat"] = (run >= flat_n) & s.notna()
    f["range"] = False
    if lo is not None: f["range"] |= s < lo
    if hi is not None: f["range"] |= s > hi
    f["missing"] = s.isna()
    f["any"] = f[["spike", "jump", "flat", "range"]].any(axis=1)
    return f

def apply_edit(s: pd.Series, t0, t1, action: str, log: list, note=""):
    s = s.copy(); m = (s.index >= t0) & (s.index <= t1); n = int(m.sum())
    before = s[m].copy()
    if action == "제거":
        s[m] = np.nan
    elif action == "보간":
        s[m] = np.nan; s = s.interpolate(method="time", limit_area="inside")
    log.append(dict(시작=str(t0), 종료=str(t1), 처리=action, 건수=n,
                    수정전_최대=float(np.nanmax(before)) if n and before.notna().any() else None,
                    수정후_최대=float(np.nanmax(s[m])) if n and s[m].notna().any() else None, 비고=note))
    return s


# ───────────────────────── 강우 이상치 후보(주변 관측소 비교) ─────────────────────────
def rain_detect(R10: pd.DataFrame, g: str, over=30.0, iso_mm=10.0, iso_others=1.0, stuck_others=5.0):
    """R10: 같은 유역 강우관측소 10분 강우(열=관측소). 반환: 후보 목록 [(시각, 유형, 내 값, 주변 값 설명)]
    과대값: 10분 강우 > over mm
    단독 큰비: 내 1시간 강우 ≥ iso_mm 인데 주변 관측소 모두 < iso_others mm
    혼자 0: 내 1시간 강우 = 0 인데 주변 관측소 모두 ≥ stuck_others mm (강우계 막힘·통신 장애 의심)"""
    out = []
    s = R10[g]
    for t, v in s[s > over].items():
        out.append((t, "과대값", float(v), f"10분 {v:.1f} mm"))
    others = [c for c in R10.columns if c != g]
    if others:
        H = R10.resample("1h", label="right", closed="right").sum(min_count=1)
        me, ot = H[g], H[others]
        iso = (me >= iso_mm) & (ot.max(axis=1) < iso_others) & ot.notna().all(axis=1)
        stuck = (me == 0) & (ot.min(axis=1) >= stuck_others)
        for t in me.index[iso]: out.append((t, "단독 큰비", float(me[t]), f"주변 최대 {ot.loc[t].max():.1f} mm/h"))
        for t in me.index[stuck]: out.append((t, "혼자 0", 0.0, f"주변 최소 {ot.loc[t].min():.1f} mm/h"))
    return sorted(out)
