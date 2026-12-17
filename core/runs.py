"""HMS 실행 결과 저장·불러오기, 보정, 시나리오 라이브러리 생성"""
import json, numpy as np, pandas as pd
from . import config as C
from .config import RESULTS, EVENTS, PARAMS_2025_PLAN
from .dataset import hourly, basin_rain
from .rating import q_to_h_train as q_to_h
from . import hms

SC_DIR = RESULTS / "scenarios"; SC_DIR.mkdir(parents=True, exist_ok=True)
PARAM_FILE = RESULTS / "params.json"

def cn3_to_cn2(cn3): return 10 * cn3 / (23 - 0.13 * cn3)

def current_params():
    if PARAM_FILE.exists(): return json.loads(PARAM_FILE.read_text(encoding="utf-8"))
    return dict(CN=round(cn3_to_cn2(PARAMS_2025_PLAN["CN_AMC3"]), 1), Tc=PARAMS_2025_PLAN["Tc_hr"],
                R=PARAMS_2025_PLAN["R_hr"], source=f"{PARAMS_2025_PLAN.get('source','')} 초기값(CN은 AMC-II 환산)")

def event_data(key):
    t0, t1, _ = EVENTS[key]; h = hourly(); k = C.target(); h2 = h.loc[t0:t1]
    q = h2[f"Q_{k}"] if f"Q_{k}" in h2 else pd.Series(np.nan, h2.index)
    return basin_rain(k, h).loc[t0:t1], q, h2[f"WL_{k}"]

def nse(o, s):
    o, s = np.asarray(o, float), np.asarray(s, float); m = ~np.isnan(o) & ~np.isnan(s)
    return float(1 - ((o[m] - s[m]) ** 2).sum() / ((o[m] - o[m].mean()) ** 2).sum())

# ── 선행함수조건(AMC): 직전 5일 강우로 사상마다 CN을 AMC-I/II/III로 바꿔 씀(SCS 기준, 성수기) ──
def amc_class(t0, h=None):
    h = hourly() if h is None else h; r = basin_rain(C.target(), h)
    t0 = pd.Timestamp(t0); p5 = float(r.loc[t0 - pd.Timedelta("5D"):t0 - pd.Timedelta("1h")].sum())
    return ("I" if p5 < 35.6 else "II" if p5 <= 53.3 else "III"), round(p5, 1)

def cn_amc(cn2, amc):
    if amc == "I": return round(4.2 * cn2 / (10 - 0.058 * cn2), 2)
    if amc == "III": return round(23 * cn2 / (10 + 0.13 * cn2), 2)
    return cn2

def event_cn(key, p):
    """보정 매개변수 p(CN은 AMC-II 기준)에서 사상 key에 쓸 CN과 AMC"""
    if not p.get("amc", False): return p["CN"], "-", None
    a, p5 = amc_class(EVENTS[key][0]); return cn_amc(p["CN"], a), a, p5

def run_event(key, p):
    rain, qo, _ = event_data(key)
    base = float(qo.dropna().iloc[0]) if qo.notna().any() else 3.0
    qs, log = hms.simulate(rain, event_cn(key, p)[0], p["Tc"], p["R"], base)
    qs = qs.reindex(qo.index)
    return qs, qo, rain, log

def score(keys, p, log=None, adj=False):
    """사상별 성능표. adj=True면 사상마다 강우 보정계수(첨두 맞춤 강우배율)와 보정 후 NSE도 함께 구한다."""
    out = []
    for k in keys:
        try:
            qs, qo, _, _ = run_event(k, p)
            if not qs.notna().any() or not qo.notna().any(): raise RuntimeError("관측 또는 모의 유량이 비어 있음")
            rain_k = event_data(k)[0]; a_ = C.area_km2() or 1.0; b_ = float(qo.dropna().iloc[0])
            vo = (qo - b_).clip(lower=0).sum() * 3600 / (a_ * 1e3); vs = (qs - b_).clip(lower=0).sum() * 3600 / (a_ * 1e3)
            cn_k, amc_k, p5_k = event_cn(k, p)
            out.append(dict(사상=k, 구분=EVENTS[k][2], AMC=amc_k, 선행5일강우_mm=p5_k, 적용CN=cn_k, NSE=round(nse(qo, qs), 3),
                            관측첨두=round(qo.max(), 1), 모의첨두=round(qs.max(), 1),
                            첨두오차율=f"{(qs.max()/qo.max()-1)*100:+.1f}%",
                            첨두시간차_hr=int((qs.idxmax() - qo.idxmax()) / pd.Timedelta("1h")),
                            강우_mm=round(float(rain_k.sum()), 1), 관측유출률=f"{vo / max(rain_k.sum(), 1e-9) * 100:.0f}%",
                            모의유출률=f"{vs / max(rain_k.sum(), 1e-9) * 100:.0f}%"))
            if adj:
                kf, qa = rain_factor(k, p, (p.get("rain_adj") or {}).get(k, 1.0))
                out[-1].update(강우보정계수=round(kf, 3), 보정후NSE=round(nse(qo, qa), 3),
                               보정후첨두오차율=f"{(qa.max() / qo.max() - 1) * 100:+.1f}%")
        except Exception as e:      # 한 번 실패해도 보정 전체가 멈추지 않게
            if log: log(f"  ⚠ {k} 계산 실패: {str(e)[:150]}")
            out.append(dict(사상=k, 구분=EVENTS[k][2], NSE=np.nan, 관측첨두=np.nan, 모의첨두=np.nan, 첨두오차율="-", 첨두시간차_hr=np.nan))
    return pd.DataFrame(out)

OBJ = dict(w_peak=0.5, by_size=False)

def objective(t):
    """평균 NSE − w×평균|첨두오차율| (첨두 재현을 함께 고려). by_size면 관측첨두가 큰 사상에 비례 가중.
    실패한 사상이 있으면 그 조합은 제외(-inf)"""
    if t["NSE"].isna().any(): return float("-inf")
    pe = (t["모의첨두"] / t["관측첨두"] - 1).abs()
    w = (t["관측첨두"] / t["관측첨두"].sum()) if OBJ["by_size"] else pd.Series(1 / len(t), index=t.index)
    return float((t["NSE"] * w).sum() - OBJ["w_peak"] * (pe * w).sum())

def calibrate(log=print, cn_range=(50, 90, 2.5), tc_f=(0.5, 0.75, 1.0, 1.5), r_f=(0.5, 0.75, 1.0, 1.5, 2.0), use_amc=True,
              w_peak=0.5, by_size=False):
    """2단계 격자탐색: ① CN ② Tc·R 배수. 목적함수 = 평균 NSE − 0.5×평균|첨두오차율|.
    use_amc=True면 CN은 AMC-II 기준으로 찾고, 사상마다 직전 5일 강우로 AMC-I/II/III CN을 바꿔 씀."""
    OBJ.update(w_peak=float(w_peak), by_size=bool(by_size))
    cal = [k for k, v in EVENTS.items() if v[2] == "보정"]
    p0 = dict(CN=round(cn3_to_cn2(PARAMS_2025_PLAN["CN_AMC3"]), 1), Tc=PARAMS_2025_PLAN["Tc_hr"], R=PARAMS_2025_PLAN["R_hr"], amc=bool(use_amc))
    if use_amc:
        for k in cal: log(f"  {k}: 선행5일강우 {amc_class(EVENTS[k][0])[1]} mm → AMC-{amc_class(EVENTS[k][0])[0]}")
    best = None
    for cn in np.arange(cn_range[0], cn_range[1] + 1e-9, cn_range[2]):
        p = dict(p0, CN=float(cn)); t = score(cal, p, log); s = objective(t)
        log(f"CN {cn:.1f} → 목적함수 {s:.3f} (NSE {t.NSE.mean():.3f})")
        if best is None or s > best[0]: best = (s, p)
    p1 = best[1]
    for ft in tc_f:
        for fr in r_f:
            p = dict(p1, Tc=round(p0["Tc"] * ft, 3), R=round(p0["R"] * fr, 3))
            t = score(cal, p, log); s = objective(t)
            log(f"Tc {p['Tc']} R {p['R']} → 목적함수 {s:.3f} (NSE {t.NSE.mean():.3f})")
            if s > best[0]: best = (s, p)
    if best is None or best[0] == float("-inf"): raise RuntimeError("모든 조합에서 HMS 계산이 실패했습니다. ④ 연결 테스트를 먼저 확인하세요.")
    p = dict(best[1], source="관측 호우사상 보정(격자탐색, NSE+첨두" + (", 사상별 AMC 반영)" if use_amc else ")"), score=round(best[0], 3),
             w_peak=float(w_peak), by_size=bool(by_size), time=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}")
    PARAM_FILE.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    table = score(list(EVENTS), p, log); table.to_csv(RESULTS / "calibration.csv", index=False, encoding="utf-8-sig")
    for k in EVENTS:   # 그림용 시계열 저장
        try: qs, qo, r, _ = run_event(k, p)
        except Exception as e: log(f"  ⚠ {k} 그림용 계산 실패: {str(e)[:150]}"); continue
        pd.DataFrame({"rain": r, "Q_obs": qo, "Q_sim": qs}).to_csv(RESULTS / f"event_{k}.csv", encoding="utf-8-sig")
    return p, table

# ── 사상별 강우 보정계수: 관측 강우(유역평균)는 점 관측망이라 집중호우를 덜 잡는 경우가 있어, HMS 첨두가 관측 첨두와
#    같아지는 강우배율 k를 사상마다 구한다. 보정은 "강우×k로 첨두를 맞춘 뒤 수문곡선 모양(NSE)이 가장 좋은 CN·Tc·R"을 찾는다. ──
def sim_event(key, p, k=1.0):
    rain, qo, _ = event_data(key)
    base = float(qo.dropna().iloc[0]) if qo.notna().any() else 3.0
    qs, _ = hms.simulate(rain * float(k), event_cn(key, p)[0], p["Tc"], p["R"], base)
    return qs.reindex(qo.index), qo


def rain_factor(key, p, k0=1.0, tol=0.01, max_iter=8):
    """HMS 모의 첨두가 관측 첨두와 같아지는 강우배율 k(사상별 강우 보정계수)와 그때의 모의유량.
    첨두는 k에 대해 단조 증가하므로 로그 공간 할선법으로 찾는다(보통 HMS 3~5회)."""
    _, qo, _ = event_data(key); target = float(qo.max())
    lo, hi = 0.2, 5.0; k = float(np.clip(k0, 0.3, 4.0)); pts, best = [], None
    for _ in range(max_iter):
        qs, _ = sim_event(key, p, k); pk = float(qs.max())
        if not np.isfinite(pk) or pk <= 0: raise RuntimeError(f"{key}: HMS 첨두를 계산하지 못함")
        err = np.log(pk / target); pts.append((np.log(k), err))
        if best is None or abs(err) < abs(best[1]): best = (k, err, qs)
        if abs(pk / target - 1) <= tol: break
        if err > 0: hi = min(hi, k)
        else: lo = max(lo, k)
        (x1, y1), (x2, y2) = (pts[-2], pts[-1]) if len(pts) >= 2 else ((None, None), pts[-1])
        kn = float(np.exp(x2 - y2 * (x2 - x1) / (y2 - y1))) if len(pts) >= 2 and y2 != y1 else k * (target / pk) ** (1 / 1.5)
        k = kn if lo < kn < hi else float(np.sqrt(lo * hi))
    return best[0], best[2]


def calibrate_adj(cn_list, tc_list, r_list, use_amc=False, w_k=0.2, log=print):
    """격자탐색: 후보 (CN, Tc, R)마다 보정 사상의 강우 보정계수 k(첨두 맞춤)를 구하고,
    목적함수 = 보정 후 평균 NSE − w_k×평균|ln k| (수문곡선 모양이 좋고, 강우 보정이 작을수록 좋음)."""
    cal = [k for k, v in EVENTS.items() if v[2] == "보정"]
    if not cal: raise RuntimeError("'보정' 구분의 사상이 없습니다.")
    best, kprev, grid = None, {}, []
    n, i = len(cn_list) * len(tc_list) * len(r_list), 0
    for cn in cn_list:
        for tc in tc_list:
            for r in r_list:
                i += 1; p = dict(CN=float(cn), Tc=float(tc), R=float(r), amc=bool(use_amc))
                try:
                    ks, ns = {}, []
                    for key in cal:
                        kf, qs = rain_factor(key, p, kprev.get(key, 1.0))
                        ks[key] = kf; ns.append(nse(event_data(key)[1], qs))
                except Exception as e:
                    log(f"[{i}/{n}] CN {cn} Tc {tc} R {r} → 계산 실패: {str(e)[:150]}"); continue
                kprev.update(ks)
                J = float(np.mean(ns) - w_k * np.mean(np.abs(np.log(list(ks.values())))))
                grid.append(dict(CN=cn, Tc=tc, R=r, 목적함수=round(J, 4), 보정후평균NSE=round(float(np.mean(ns)), 4),
                                 **{f"k_{key}": round(v, 3) for key, v in ks.items()}))
                log(f"[{i}/{n}] CN {cn} Tc {tc} R {r} → 목적함수 {J:.3f} (강우보정 후 평균 NSE {np.mean(ns):.3f}, "
                    f"보정계수 {', '.join(f'{key} {v:.2f}' for key, v in ks.items())})")
                if best is None or J > best[0]: best = (J, p, ks)
    if best is None: raise RuntimeError("모든 조합에서 HMS 계산이 실패했습니다. ④ 연결 테스트를 먼저 확인하세요.")
    pd.DataFrame(grid).to_csv(RESULTS / "calib_grid.csv", index=False, encoding="utf-8-sig")
    J, p, ks = best
    p = dict(p, source="관측 호우사상 보정(격자탐색, 사상별 강우 보정계수로 첨두를 맞춘 뒤 NSE" + (", AMC 반영)" if use_amc else ")"),
             score=round(J, 3), mode="rain_adj", w_k=float(w_k), rain_adj={key: round(v, 3) for key, v in ks.items()},
             time=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}")
    PARAM_FILE.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    table = score(list(EVENTS), p, log, adj=True); table.to_csv(RESULTS / "calibration.csv", index=False, encoding="utf-8-sig")
    for k in EVENTS:   # 그림용 시계열: 관측, HMS(관측 강우 그대로), HMS(강우 보정계수 적용)
        try:
            qs, qo, r, _ = run_event(k, p)
            row = table[table["사상"] == k]
            ka = float(row["강우보정계수"].iloc[0]) if "강우보정계수" in row and row["강우보정계수"].notna().any() else None
            qa = sim_event(k, p, ka)[0] if ka else None
        except Exception as e: log(f"  ⚠ {k} 그림용 계산 실패: {str(e)[:150]}"); continue
        d = pd.DataFrame({"rain": r, "Q_obs": qo, "Q_sim": qs})
        if qa is not None: d["Q_sim_adj"] = qa
        d.to_csv(RESULTS / f"event_{k}.csv", encoding="utf-8-sig")
    return p, table


def save_scenario(sid, meta, rain, q):
    wl, ext = q_to_h(q.values)
    df = pd.DataFrame({"rain": rain.reindex(q.index), "Q": q.values, "WL": wl, "extrapolated": ext.astype(int)}, index=q.index)
    df.index.name = "time"; df.to_csv(SC_DIR / f"{sid}.csv", encoding="utf-8-sig")
    (SC_DIR / f"{sid}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return df

def list_scenarios():
    out = {}
    for f in sorted(SC_DIR.glob("*.csv")):
        meta = json.loads((f.with_suffix(".json")).read_text(encoding="utf-8")) if f.with_suffix(".json").exists() else {}
        out[f.stem] = meta
    return out

def load_scenario(sid):
    return pd.read_csv(SC_DIR / f"{sid}.csv", index_col=0, parse_dates=True)


def standard_jobs(factors=(1.3, 1.6, 2.0), Ts=(50, 100, 200), durs=(12, 18, 24), bases=None, ccs=(), adj=None):
    """표준 시나리오 목록: S2 기준 호우사상 강우 × 증폭률, S3 확률강우(재현기간 × 지속기간), S4 = S3 × 기후변화 증가율.
    bases: S2에 쓸 호우사상(없으면 보정 사상 전체), ccs: S4 증가율(%) 목록(비우면 S4 없음).
    adj: {사상: 강우 보정계수}를 주면 S2A(첨두 맞춤 강우 기준 증폭)로 만든다. HMS에는 강우×보정계수×배율을 넣고,
         학습자료에는 관측소가 잰 크기(강우×배율)를 남긴다(관측 강우로 예측할 때와 같은 기준)."""
    from . import scenario as S
    jobs = []
    keys = [k for k, v in EVENTS.items() if v[2] == "보정"] if bases is None else [k for k in bases if k in EVENTS]
    if factors:
        for k in keys:
            rain, qo, _ = event_data(k); b = float(qo.dropna().iloc[0]) if qo.notna().any() else 3.0
            for f in factors:
                if adj and k in adj:
                    ka = float(adj[k])
                    jobs.append((f"S2A_{k}_x{f}", dict(kind="S2", base=k, factor=f, rain_adj=round(ka, 3)), rain * f * ka, b, rain * f))
                else:
                    jobs.append((f"S2_{k}_x{f}", dict(kind="S2", base=k, factor=f), rain * f, b))
    for T in Ts:
        for d in durs:
            jobs.append((f"S3_T{T}_D{d}", dict(kind="S3", T=T, dur_hr=d), S.make("S3", "2030-07-01", T=T, dur_hr=d), 3.0))
            for c in ccs or ():
                jobs.append((f"S4_T{T}_D{d}_cc{c}", dict(kind="S4", T=T, dur_hr=d, cc_pct=c),
                             S.make("S4", "2030-07-01", T=T, dur_hr=d, cc_pct=c), 3.0))
    return jobs


def scenario_cn(meta, p):
    """시나리오에 쓸 CN: AMC 보정을 썼으면 관측호우(S1·S2)는 그 사상의 AMC, 확률강우(S3·S4)는 AMC-III(하천기본계획 설계 관행)"""
    if not p.get("amc", False): return p["CN"]
    if meta.get("kind") in ("S1", "S2") and meta.get("base") in EVENTS: return event_cn(meta["base"], p)[0]
    return cn_amc(p["CN"], "III")


def run_jobs(jobs, log=print):
    p = current_params(); out = []
    for i, job in enumerate(jobs):
        sid, meta, rain, base = job[:4]
        rain_save = job[4] if len(job) > 4 else rain     # S2A: HMS 입력(보정 강우)과 학습자료 강우(관측 기준)가 다름
        q, _ = hms.simulate(rain, scenario_cn(meta, p), p["Tc"], p["R"], base)
        df = save_scenario(sid, dict(meta, CN=p["CN"], Tc=p["Tc"], R=p["R"]), rain_save, q)
        out.append(dict(시나리오=sid, 첨두유량=round(df.Q.max(), 1), 첨두수위=round(df.WL.max(), 2), 외삽시간=int(df.extrapolated.sum())))
        log(f"[{i+1}/{len(jobs)}] {sid}: 첨두유량 {df.Q.max():.0f} m³/s, 첨두수위 {df.WL.max():.2f} m")
    return pd.DataFrame(out)


def suggest_events(n_cal=3, min_gap_days=5, excludes=None, log=None):
    """관측 유량 첨두로 보정·검증 사상 추천.
    큰 첨두 순으로 홍수를 찾고(앞뒤 5일 안 최대), 기간은 첨두 2일 전 ~ 2.5일 후(12시간 단위로 맞춤).
    가장 큰 홍수 = 검증(최대). AI 학습 제외 구간과 겹치는 홍수는 검증으로만. 나머지 큰 홍수 중 연도가 다른 n_cal개 = 보정, 그다음 1개 = 검증."""
    h = hourly(); k = C.target()
    if f"Q_{k}" not in h: raise ValueError("대상 지점 유량 자료가 없습니다(수위 파일의 유량 열 또는 input/유량).")
    q = h[f"Q_{k}"]; r = basin_rain(k, h)
    win = int(min_gap_days * 24) * 2 + 1
    pk = q[(q == q.rolling(win, center=True, min_periods=1).max()) & q.notna()].sort_values(ascending=False)
    ex = [(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta("1D")) for a, b, *_ in (excludes or []) if a and b]
    cand = []
    area = C.area_km2() or 1.0
    for t, v in pk.items():
        if any(abs((t - c["peak"]) / pd.Timedelta("1D")) < min_gap_days for c in cand): continue
        # 시작: 첨두 전 5일 안에서, 12시간 이상 비가 없다가 비가 시작된 시각(여러 봉우리 홍수도 처음부터 포함) − 6시간
        rb = r.loc[t - pd.Timedelta("5D"):t].fillna(0)
        dry = (rb == 0).astype(int).groupby((rb > 0).cumsum()).cumsum()
        starts = rb.index[(rb > 0) & (dry.shift(1).fillna(0) >= 12)]
        t0 = ((starts[-1] if len(starts) else t - pd.Timedelta("2D")) - pd.Timedelta("6h")).floor("12h")
        t1 = (t + pd.Timedelta("60h")).ceil("12h")
        qs = q.loc[t0:t1]; rs = r.loc[t0:t1]
        if qs.notna().mean() < 0.9 or rs.notna().mean() < 0.9 or rs.sum() < 20: continue   # 자료 부족·강우 없는 첨두 제외
        base = float(qs.dropna().iloc[0])
        ratio = float(((qs - base).clip(lower=0).sum() * 3600 / (area * 1e3)) / rs.sum())   # 직접유출고 / 강우량
        cand.append(dict(peak=t, q=float(v), t0=t0, t1=t1, rain=float(rs.sum()), ratio=ratio,
                         excl=any(t0 < b and t1 > a for a, b in ex)))
        if len(cand) >= 30: break
    if not cand: raise ValueError("추천할 홍수를 찾지 못했습니다(유량·강우 자료 확인).")
    out, used_years = [], set()
    top = cand[0]; out.append(dict(top, 구분="검증(최대)"))
    for c in cand[1:]:
        n_c = sum(1 for o in out if o["구분"] == "보정")
        if n_c >= n_cal: break
        if c["excl"] or c["peak"].year in used_years or c["ratio"] > 0.95: continue   # 유출률 95% 초과 = 강우·유량 자료 불일치 의심 → 보정 제외
        out.append(dict(c, 구분="보정")); used_years.add(c["peak"].year)
    rest = [c for c in cand[1:] if all(c["peak"] != o["peak"] for o in out)]
    if rest: out.append(dict(rest[0], 구분="검증"))
    res = {}
    for o in sorted(out, key=lambda x: x["peak"]):
        nm = f"{o['peak']:%Y-%m}"
        if nm in res: nm = f"{o['peak']:%Y-%m-%d}"
        res[nm] = dict(시작=f"{o['t0']:%Y-%m-%d %H:%M}", 끝=f"{o['t1']:%Y-%m-%d %H:%M}", 구분=o["구분"],
                       첨두유량=round(o["q"]), 첨두시각=f"{o['peak']:%Y-%m-%d %H:%M}", 누적강우_mm=round(o["rain"]),
                       유출률=f"{o['ratio'] * 100:.0f}%",
                       비고="; ".join(x for x in ["AI 학습 제외 구간과 겹침(검증만)" if o["excl"] else "",
                                                  "유출률 95% 초과: 강우·유량 자료 확인 필요" if o["ratio"] > 0.95 else ""] if x))
    return res
