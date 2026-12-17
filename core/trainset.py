"""학습자료 구성 조건(학습기간·강우사상 추출·결측 제외·학습 제외 구간)을 저장하고, 조건에 맞는 학습자료를 만든다.
학습 제외 구간은 예측·평가용으로 남겨두는 기간이다. 예측 화면은 이 구간과 겹치는지 확인한다."""
import json
import numpy as np, pandas as pd
from .config import RESULTS
from . import dataset as D, runs as R

CFG_FILE = RESULTS / "train_cfg.json"
DEFAULT = dict(code="", start="2013-01-01", end="2024-12-31", event_only=False, rain_thr=3.0, pre_h=24, post_h=72,
               drop_na=True, use_sim=True, excludes=[["2023-06-01", "2023-09-30", "2023년 홍수기(최대 홍수 포함)"]],
               sim_use=None)   # 학습에 넣을 시나리오 ID 목록(None이면 저장된 시나리오 전체)


def load_cfg():
    try:
        return {**DEFAULT, **json.loads(CFG_FILE.read_text(encoding="utf-8"))}
    except Exception:
        return json.loads(json.dumps(DEFAULT))


def save_cfg(cfg):
    CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CFG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def _end(t): return pd.Timestamp(t) + pd.Timedelta("23h59min")


def excluded_mask(index, excludes):
    m = np.zeros(len(index), bool)
    for e in excludes or []:
        if e and e[0] and e[1]: m |= (index >= pd.Timestamp(e[0])) & (index <= _end(e[1]))
    return m


def event_mask(rf: pd.Series, thr, pre_h, post_h):
    """시간강우가 thr 이상인 시각을 기준으로 앞 pre_h시간 ~ 뒤 post_h시간을 True로 표시"""
    m = (rf.fillna(0) >= thr).astype(float)
    w = int(pre_h) + int(post_h) + 1
    keep = m.rolling(w, min_periods=1).max().shift(-int(pre_h))
    return keep.fillna(0) > 0


def apply(df, cfg):
    """관측 학습자료에 학습기간·강우사상·제외구간·결측 조건 적용"""
    d = df.loc[cfg["start"]:_end(cfg["end"])]
    if cfg.get("event_only"):
        d = d[event_mask(d["RF_mean"], cfg["rain_thr"], cfg["pre_h"], cfg["post_h"]).values]
    d = d[~excluded_mask(d.index, cfg.get("excludes"))]
    if cfg.get("drop_na"):
        d = d.dropna(subset=["Target", "RF_mean"])
    return d


def leaks(sc: pd.DataFrame, excludes):
    """시나리오 기간이 학습 제외 구간과 겹치면(그 구간 호우로 만든 시나리오) True"""
    return bool(excluded_mask(sc.index, excludes).any())


def selected(cfg, all_ids):
    """학습에 넣을 시나리오 ID(4번 '시나리오 비교·관리'에서 고른 것). 고른 적 없으면 전체"""
    use = cfg.get("sim_use")
    return list(all_ids) if use is None else [s for s in use if s in all_ids]


def scenarios(code, n_rf, excludes=None, use=None):
    """HMS 시나리오 행. use에 든 시나리오만 쓰고(None이면 전체), 제외 구간의 호우로 만든 시나리오는 정보 누설이 되므로 뺀다."""
    parts, skipped = [], []
    for sid in R.list_scenarios():
        if use is not None and sid not in use: continue
        sc = R.load_scenario(sid)
        rows = D.scenario_rows(code, sc.rain, sc.WL, sc.extrapolated.values, sid, n_rf)
        if excluded_mask(rows.index, excludes).any(): skipped.append(sid); continue
        parts.append(rows)
    return parts, skipped


def build(code, cfg, with_sim=None):
    """반환: (학습자료 DataFrame, 제외된 시나리오 목록)"""
    from .config import STATIONS
    obs = apply(D.build(code), cfg)
    use = cfg.get("use_sim") if with_sim is None else with_sim
    if not (use and STATIONS[code].get("hms")):
        return obs, []
    parts, skipped = scenarios(code, len(STATIONS[code]["rf"]), cfg.get("excludes"), cfg.get("sim_use"))
    return pd.concat([obs] + parts), skipped


def overlap_train(cfg, t0, t1):
    """예측 기간 중 학습에 쓰인 시각의 비율(0이면 안전)"""
    idx = pd.date_range(pd.Timestamp(t0), _end(t1), freq="1h")
    used = (idx >= pd.Timestamp(cfg["start"])) & (idx <= _end(cfg["end"])) & ~excluded_mask(idx, cfg.get("excludes"))
    return float(used.mean()) if len(idx) else 0.0
