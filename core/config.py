"""프로젝트 설정 — 값은 모두 input/ 폴더의 표(지점정보·티센계수·영점표고·수위유량곡선·확률강우·유역매개변수·시간분포)와
설정.json(대상 지점·HMS 연결·보정 사상 등 웹앱이 저장하는 진행 기록)에서 읽는다.
다른 유역(예: 영산강)에 쓰려면 input/ 폴더만 바꾸면 된다. 화면에서 값을 고친 뒤 reload()를 부르면 다시 읽는다.
(다른 모듈이 import한 dict·list가 그대로 갱신되도록 내용만 바꿔 넣는다)"""
from pathlib import Path
from . import inputs as I

ROOT = I.ROOT
INPUT = I.INPUT
DATA = I.CACHE
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SETTINGS, STATIONS, RAIN_NAMES, THIESSEN_ALL, THIESSEN_KM2 = {}, {}, {}, {}, {}
DATUM, RATINGS, PROB_RAIN, DURATIONS, HUFF_24_Q3 = {}, {}, {}, [], []
EVENTS, PARAMS_2025_PLAN, HMS_NAMES = {}, {}, {}
AI_TEST_PERIOD = ["2023-06-01", "2023-09-30"]


def _put(dst, src):
    if isinstance(dst, dict): dst.clear(); dst.update(src)
    else: dst[:] = src


def reload():
    s = I.settings()
    _put(SETTINGS, s)
    _put(STATIONS, I.stations())
    th, names = I.thiessen()
    _put(THIESSEN_ALL, th); _put(RAIN_NAMES, {**I.obs_names(), **names})   # 관측소 이름(수위·강우)
    _put(THIESSEN_KM2, th.get(target(), {}))
    _put(DATUM, I.datum()); _put(RATINGS, I.rating())
    pr, durs = I.prob_rain(); _put(PROB_RAIN, pr); _put(DURATIONS, durs)
    _put(HUFF_24_Q3, s.get("huff", {}).get("coef", []))
    _put(EVENTS, {k: tuple(v) for k, v in s.get("events", {}).items()})
    b = basin_of()
    _put(PARAMS_2025_PLAN, dict(CN_AMC3=b.get("CN_AMC3", 75.0), Tc_hr=b.get("Tc_hr", 3.0), R_hr=b.get("R_hr", 5.0),
                                recession=b.get("recession", 0.85), source=b.get("source", "")))
    _put(AI_TEST_PERIOD, s.get("ai_test_period", AI_TEST_PERIOD))
    h = s.get("hms", {})
    _put(HMS_NAMES, {k: h.get(k, "") for k in ("run", "subbasin", "gage", "sink")})


def target():
    """HEC-HMS와 연계하는 지점(관측소코드)"""
    return SETTINGS.get("target") or next((c for c, v in STATIONS.items() if v.get("hms")), next(iter(STATIONS), ""))


def basin_of(code=None):
    """지점별 유역·HMS 매개변수 초기값(input/유역매개변수.csv의 지점코드 줄)"""
    return SETTINGS.get("basins", {}).get(str(code or target()), {})


def area_km2(code=None):
    code = code or target()
    return float(basin_of(code).get("area_km2") or sum(THIESSEN_ALL.get(code, {}).values()) or 0)


def hms_exe():
    return SETTINGS.get("hms", {}).get("exe", r"C:\Program Files\HEC\HEC-HMS\4.14\HEC-HMS.cmd")


def hms_dir():
    return Path(SETTINGS.get("hms", {}).get("project_dir", ""))


def rating(code=None):
    return RATINGS.get(code or target(), [])


def datum_shift(code, when="2025-06-30"):
    """해당 시점 자료를 기준영점으로 바꿀 때 더하는 값(m)"""
    import pandas as pd
    for t0, t1, zd, zr in DATUM.get(code, []):
        if pd.Timestamp(t0) <= pd.Timestamp(when) <= pd.Timestamp(t1): return round(zd - zr, 3)
    return 0.0


reload()
