"""자동 최적화: 3 HMS 보정 → 4 시나리오 → 5·6 학습자료·학습(시나리오 조합 비교) → 7 예측 → 8 보고서를 한 번에 실행한다.

실행: 3_자동최적화.bat (또는 python -m core.auto [시작단계])
단계: archive → events → calib → scen → select → final → predict → report
진행 기록은 results/auto_log.txt, 단계별 결과는 results/auto_summary.json에 남는다.
중간에 멈추면 같은 단계부터 다시 시작할 수 있다(예: python -m core.auto select).

공정한 평가를 위한 규칙
- 2023년 홍수기(2023-06-01~09-30)는 AI 시험기간: 보정 사상·시나리오·학습자료 어디에도 쓰지 않는다(HMS 검증 사상으로만 비교).
- 시나리오 조합 고르기는 2018·2021년 홍수기를 하나씩 빼고 학습한 뒤 그 기간 예측 성능으로 한다(그 해 호우로 만든 시나리오도 뺌).
"""
import json, shutil, sys, time, traceback
import numpy as np, pandas as pd

from . import config as C, inputs as I, runs as R, trainset as T, dataset as D, model as M, hms

LOG = C.RESULTS / "auto_log.txt"
SUMMARY = C.RESULTS / "auto_summary.json"
MODEL_DIR = C.RESULTS / "models"
STAGES = ["archive", "events", "calib", "scen", "select", "final", "predict", "report"]

TEST = ["2023-06-01", "2023-09-30", "2023년 홍수기(최대 홍수 포함)"]
FOLDS = [("2018 홍수기", "2018-08-01", "2018-09-30"), ("2021 홍수기", "2021-08-01", "2021-09-30")]

# 3 보정: 6개 사상, AMC 미적용, 사상별 강우 보정계수 포함 격자탐색(근사 계산으로 찾은 최적 부근을 HEC-HMS로 다시 탐색)
CALIB = dict(cn=[62.5, 65.0, 67.5], tc=[4.0, 4.5, 5.0], r=[2.5, 3.0, 3.5], use_amc=False, w_k=0.2, n_cal=6)
# 4 시나리오
S2A_FACTORS = (1.2, 1.4, 1.6, 1.8, 2.0)
S2_RAW_FACTORS = (1.3, 1.6, 2.0)
S3_T, S3_D = (50, 100, 200), (12, 18, 24)
# 5 학습자료(관측): 강우사상 기준(시간강우 3 mm 이상, 앞 24시간 ~ 뒤 72시간)
TRAIN = dict(start="2013-01-01", end="2024-12-31", event_only=True, rain_thr=3.0, pre_h=24, post_h=72, drop_na=True, use_sim=True)
# 6 학습: 조합 고르기는 100 epoch, 최종은 최대 150 epoch(검증손실 100회 미개선 시 종료 → 최소 101 epoch) · 앙상블 3
HP_SELECT = dict(kind="LSTM", lookback=24, lead=3, hidden=64, layers=1, epochs=100, batch=256, lr=1e-3, val_ratio=0.2,
                 norm="표준화(z-score)", w_peak=True, patience=100, n_ens=1)
HP_FINAL = dict(HP_SELECT, epochs=150, patience=100, n_ens=3)


# ───────────────────────── 기록 ─────────────────────────
def log(msg):
    line = f"[{pd.Timestamp.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f: f.write(line + "\n")


def summary():
    try: return json.loads(SUMMARY.read_text(encoding="utf-8"))
    except Exception: return {}


def put(key, value):
    s = summary(); s[key] = value; s["updated"] = f"{pd.Timestamp.now():%Y-%m-%d %H:%M:%S}"
    SUMMARY.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def _cfg(excludes, sim_use):
    return dict(T.DEFAULT, code=C.target(), **TRAIN, excludes=[list(e) for e in excludes], sim_use=list(sim_use))


# ───────────────────────── 단계 ─────────────────────────
def _stash(src, dst):
    """src를 dst로 옮긴다. 웹앱 등이 파일을 열어 두어 옮기지 못하면 복사만 하고, 지우지 못한 파일은 그대로 둔다(뒤 단계에서 덮어씀)"""
    try:
        shutil.move(str(src), str(dst)); return ""
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            left = []
            for f in src.rglob("*"):
                if f.is_file():
                    try: f.unlink()
                    except OSError: left.append(f.name)
            return f"{src.name}: 복사함(사용 중이라 남은 파일 {', '.join(left)})" if left else ""
        shutil.copy2(src, dst)
        try: src.unlink(); return ""
        except OSError: return f"{src.name}: 복사함(사용 중이라 원본은 남음)"


def st_archive():
    """기존 결과를 results/보관_자동최적화전_시각 폴더로 옮겨 둔다(지우지 않음)"""
    dst = C.RESULTS / f"보관_자동최적화전_{pd.Timestamp.now():%Y%m%d_%H%M%S}"; dst.mkdir(exist_ok=True)
    moved, notes = [], []
    for name in ["params.json", "calibration.csv", "calib_grid.csv", "train_cfg.json", "ai_runs.csv", "pred_last.csv", "pred_last.json",
                 "report.html", "report.docx", "auto_select.csv"] + [p.name for p in C.RESULTS.glob("event_*.csv")]:
        f = C.RESULTS / name
        if f.exists():
            n = _stash(f, dst / name); moved.append(name)
            if n: notes.append(n)
    for d in ("scenarios", "models"):
        f = C.RESULTS / d
        if f.exists() and any(f.iterdir()):
            n = _stash(f, dst / d); moved.append(d + "/")
            if n: notes.append(n)
        f.mkdir(exist_ok=True)
    s = C.INPUT / "설정.json"
    if s.exists(): shutil.copy2(s, dst / "설정.json")
    log(f"기존 결과 보관: {dst.name} ({len(moved)}개)" + (" · " + " · ".join(notes) if notes else ""))
    put("archive", dict(folder=dst.name, moved=moved, notes=notes))


def st_events():
    """보정 사상 6개(2023년 제외, 연도가 다른 큰 홍수) + 검증 사상(2023년 2개)"""
    ev = R.suggest_events(n_cal=CALIB["n_cal"], excludes=[TEST])
    s = I.settings(); s["events"] = {k: [v["시작"], v["끝"], v["구분"]] for k, v in ev.items()}
    I.save_settings(s); C.reload()
    for k, v in ev.items(): log(f"사상 {k}: {v['시작']} ~ {v['끝']} {v['구분']} · 첨두 {v['첨두유량']} m³/s · 강우 {v['누적강우_mm']} mm · 유출률 {v['유출률']}")
    put("events", ev)


def st_calib():
    info = hms.inspect()
    if info.get("problems"): raise RuntimeError("HMS 연결 문제: " + "; ".join(info["problems"]))
    q, _ = hms.test_run(); log(f"HMS 연결 확인: 시험 강우 첨두 {q.max():.1f} m³/s")
    t = time.time()
    p, table = R.calibrate_adj(CALIB["cn"], CALIB["tc"], CALIB["r"], use_amc=CALIB["use_amc"], w_k=CALIB["w_k"], log=log)
    log(f"보정 완료({(time.time() - t) / 60:.0f}분): CN {p['CN']} · Tc {p['Tc']} hr · R {p['R']} hr · 목적함수 {p['score']}")
    for r_ in table.to_dict("records"):
        log(f"  {r_['사상']} {r_['구분']}: NSE {r_['NSE']} 첨두오차 {r_['첨두오차율']} | 강우보정계수 {r_.get('강우보정계수')} → NSE {r_.get('보정후NSE')}")
    put("calib", dict(params=p, table=table.to_dict("records")))


def st_scen():
    p = R.current_params(); adj = p.get("rain_adj") or {}
    cal = [k for k, v in C.EVENTS.items() if v[2] == "보정"]
    jobs = (R.standard_jobs(S2A_FACTORS, (), (), bases=cal, adj=adj) + R.standard_jobs(S2_RAW_FACTORS, (), (), bases=cal)
            + R.standard_jobs((), S3_T, S3_D))
    t = time.time(); res = R.run_jobs(jobs, log=log)
    log(f"시나리오 {len(jobs)}개 생성({(time.time() - t) / 60:.0f}분)")
    put("scen", res.to_dict("records"))


def candidates():
    """비교할 학습 시나리오 조합. '설계홍수 이하' = 첨두수위가 확률강우 시나리오(S3) 최대(200년 빈도) 이하인 S2A만"""
    sc = R.list_scenarios(); ids = list(sc)
    a = [s for s in ids if s.startswith("S2A_")]
    a16 = [s for s in a if float(s.rsplit("_x", 1)[1]) <= 1.6]
    raw = [s for s in ids if s.startswith("S2_")]
    s3 = [s for s in ids if s.startswith("S3_")]
    cap = max((float(R.load_scenario(s).WL.max()) for s in s3), default=np.inf)
    a_cap = [s for s in a if float(R.load_scenario(s).WL.max()) <= cap]
    return {"관측만": [], "S2(보정계수 없음) ×1.3~2.0": raw, "S2A ×1.2~1.6": a16,
            f"S2A 설계홍수 이하(≤{cap:.2f} m)": a_cap, f"S2A 설계홍수 이하 + S3": a_cap + s3}


def _feats(code):
    return M.FEATS + [f"WL_{w}" for w in C.STATIONS[code]["wl"]]


def _train_set(data, hp, feats, n_ens, tag):
    X, y, t = M.windows(data, hp["lookback"], hp["lead"], feats)
    if len(y) < 100: raise RuntimeError(f"{tag}: 학습 표본이 {len(y)}개뿐입니다")
    members, hist0, fit0 = [], None, None
    for seed in range(n_ens):
        t0 = time.time(); last = {}
        def lg(m):
            if m.startswith("epoch"):
                ep = int(m.split()[1].split("/")[0]); last["m"] = m
                if ep == 1 or ep % 25 == 0: log(f"    {tag} 모형 {seed + 1}/{n_ens} {m} ({(time.time() - t0) / ep:.1f}초/epoch)")
            else: log(f"    {tag}: {m}")
        mdl, hist, (tr, va) = M.train(X, y, hp, seed=seed, log=lg); members.append(mdl)
        log(f"    {tag} 모형 {seed + 1}/{n_ens} 완료: {len(hist)} epoch, {(time.time() - t0) / 60:.1f}분, 표본 {len(y):,}")
        if seed == 0: hist0, fit0 = hist, (t, y, tr, va)
    return members, hist0, fit0, (X, y, t)


def _predict(members, code, hp, feats, t0, t1):
    full = D.build(code)
    seg = full.loc[pd.Timestamp(t0) - pd.Timedelta(hours=hp["lookback"] + hp["lead"] + 1):T._end(t1)]
    X, y, t = M.windows(seg, hp["lookback"], hp["lead"], feats)
    keep = (t >= pd.Timestamp(t0)) & (t <= T._end(t1))
    X, y, t = X[keep], y[keep], t[keep]
    return pd.Series(y, t), pd.Series(np.mean([m.predict(X) for m in members], axis=0), t)


def _score(obs, pred):
    m = M.metrics(obs, pred)
    return m, float(m["NSE"] - 0.5 * abs(m["첨두오차"]) / max(m["관측첨두"], 1e-6))


def st_select():
    code = C.target(); feats = _feats(code); cands = candidates(); rows = []
    log(f"시나리오 조합 {len(cands)}개 × 검증 {len(FOLDS)}개 학습(각 {HP_SELECT['epochs']} epoch)")
    for name, use in cands.items(): log(f"  조합 '{name}': 시나리오 {len(use)}개")
    n_all, t_start = len(cands) * len(FOLDS), time.time()
    for name, use in cands.items():
        for fold, f0, f1 in FOLDS:
            cfg = _cfg([TEST, [f0, f1, f"{fold}(조합 비교 검증)"]], use)
            data, skipped = T.build(code, cfg, with_sim=bool(use))
            members, _, _, _ = _train_set(data, HP_SELECT, feats, HP_SELECT["n_ens"], f"[{name} | {fold} 제외]")
            obs, pred = _predict(members, code, HP_SELECT, feats, f0, f1)
            m, sc = _score(obs, pred)
            rows.append(dict(조합=name, 검증기간=fold, 시나리오수=len(use) - len(skipped), 점수=round(sc, 4), **m))
            log(f"  {name} · {fold}: NSE {m['NSE']} · RMSE {m['RMSE']} · 첨두 {m['예측첨두']}/{m['관측첨두']} m · 점수 {sc:.3f}")
            pd.DataFrame(rows).to_csv(C.RESULTS / "auto_select.csv", index=False, encoding="utf-8-sig")
            el = (time.time() - t_start) / 60; n_d = len(rows)
            log(f"  진행 {n_d}/{n_all} · 경과 {el:.0f}분 · 조합 비교 남은 시간 약 {el / n_d * (n_all - n_d):.0f}분 · "
                f"그 뒤 최종 학습 약 {el / n_d * 2 * HP_FINAL['n_ens'] * HP_FINAL['epochs'] / HP_SELECT['epochs']:.0f}분")
    df = pd.DataFrame(rows)
    rank = df.groupby("조합", sort=False).agg(평균점수=("점수", "mean"), 평균NSE=("NSE", "mean"),
                                             평균첨두오차=("첨두오차", lambda x: float(np.mean(np.abs(x))))).sort_values("평균점수", ascending=False)
    best = rank.index[0]
    log("조합 순위: " + " · ".join(f"{k} {v:.3f}" for k, v in rank["평균점수"].items()))
    log(f"선택: {best}")
    put("select", dict(rows=rows, rank=rank.reset_index().to_dict("records"), best=best, sim_use=cands[best]))


def st_final():
    code = C.target(); feats = _feats(code); sel = summary().get("select") or {}
    use = sel.get("sim_use")
    if use is None: raise RuntimeError("select 단계 결과가 없습니다")
    cfg = _cfg([TEST], use); T.save_cfg(cfg)
    hp = dict(HP_FINAL)
    (MODEL_DIR / "last_hp.json").write_text(json.dumps(hp, ensure_ascii=False), encoding="utf-8")
    with_sim = bool(use)
    sets = {("관측+시나리오" if with_sim else "관측"): T.build(code, cfg, with_sim=with_sim)[0]}
    if with_sim: sets["관측만"] = T.build(code, cfg, with_sim=False)[0]
    models, hists, fits, rows = {}, {}, {}, []
    for name, d_ in sets.items():
        members, hist, (t, y, tr, va), (X, _, _) = _train_set(d_, hp, feats, hp["n_ens"], f"[최종 {name}]")
        models[name] = members; hists[name] = hist
        pred = np.mean([m.predict(X) for m in members], axis=0); fits[name] = (t, y, tr, va, pred)
        for part, ix in (("학습", tr), ("검증", va)):
            rows.append(dict(학습자료=name, 구분=part, 표본=len(ix), **M.metrics(y[ix], pred[ix])))
    met = pd.DataFrame(rows)
    meta = dict(code=code, feats=feats, hp=hp, cfg=cfg, time=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", backend=M.backend(),
                metrics=met.to_dict("records"), hist={k: v.to_dict("records") for k, v in hists.items()},
                auto=dict(조합=sel.get("best"), 시나리오수=len(use)))
    MODEL_DIR.mkdir(exist_ok=True)
    M.save_models(MODEL_DIR / "latest.pkl", models, meta)
    (MODEL_DIR / "latest_meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        np.savez_compressed(MODEL_DIR / "latest_fit.npz", **{f"{k}__{j}": np.asarray(v[j].astype(str) if j == 0 else v[j])
                                                            for k, v in fits.items() for j in range(5)})
    except OSError as e:   # 웹앱이 파일을 열어 두면 못 쓸 수 있음 → 6번 화면의 산점도만 예전 것으로 보임
        log(f"  ⚠ latest_fit.npz 저장 실패(사용 중): {e}")
    run_row = dict(시각=meta["time"], 지점=code, 학습자료=",".join(sets), **{k: v for k, v in hp.items() if k != "kind"},
                   **{f"검증NSE_{r['학습자료']}": r["NSE"] for r in rows if r["구분"] == "검증"}, 비고=f"자동최적화: {sel.get('best')}")
    rf = C.RESULTS / "ai_runs.csv"
    pd.DataFrame([run_row]).to_csv(rf, mode="a", header=not rf.exists(), index=False, encoding="utf-8-sig")
    log("최종 학습 지표: " + " · ".join(f"{r['학습자료']} {r['구분']} NSE {r['NSE']}" for r in rows))
    put("final", dict(metrics=rows, hp=hp, cfg=cfg))


def st_predict():
    pf = MODEL_DIR / "latest.pkl"; bundle = M.load_models(pf); meta = bundle["meta"]; code = meta["code"]; hp = meta["hp"]
    t0, t1 = TEST[0], TEST[1]
    levels = {k: v for k, v in C.STATIONS[code]["warn"].items()}
    out = None
    for name, members in bundle["models"].items():
        obs, pred = _predict(members, code, hp, meta["feats"], t0, t1)
        if out is None: out = pd.DataFrame({"관측": obs})
        out[name] = pred
    rows = [dict(모형=n, **M.metrics(out["관측"], out[n])) for n in bundle["models"]]
    wl = [M.warn_eval(out["관측"], out[n], levels).assign(모형=n) for n in bundle["models"]]
    wl = pd.concat(wl) if wl and not all(x.empty for x in wl) else pd.DataFrame()
    ov = T.overlap_train(meta["cfg"], t0, t1)
    out.to_csv(C.RESULTS / "pred_last.csv", encoding="utf-8-sig")
    (C.RESULTS / "pred_last.json").write_text(json.dumps(dict(period=[t0, t1], levels=levels, metrics=rows,
                                                              warn=wl.to_dict("records") if not wl.empty else [], overlap=ov,
                                                              model_time=meta["time"], lead=hp["lead"]), ensure_ascii=False, default=str),
                                              encoding="utf-8")
    for r_ in rows: log(f"2023 시험: {r_['모형']} NSE {r_['NSE']} · RMSE {r_['RMSE']} · 첨두 {r_['예측첨두']}/{r_['관측첨두']} m")
    if not wl.empty:
        for r_ in wl.to_dict("records"): log(f"  {r_['모형']} {r_['단계']} {r_['기준수위(m)']} m: {r_['판정']} (오차 {r_['도달시각 오차(h)']} h)")
    put("predict", dict(metrics=rows, warn=wl.to_dict("records") if not wl.empty else [], overlap=ov))


def st_report():
    from . import report
    title = f"{C.STATIONS[C.target()].get('name', C.target())} HEC-HMS 연계 AI 수위예측 결과보고서"
    html, docx, note = report.build_all(list(report.SECTIONS), title)
    (C.RESULTS / "report.html").write_text(html, encoding="utf-8")
    if docx:
        try: (C.RESULTS / "report.docx").write_bytes(docx)
        except PermissionError: note = "report.docx가 Word에서 열려 있어 저장하지 못함"
    log("보고서 저장: results/report.html" + (", report.docx" if docx else "") + (f" ({note})" if note else ""))
    put("report", dict(note=note))


FUNCS = dict(archive=st_archive, events=st_events, calib=st_calib, scen=st_scen, select=st_select, final=st_final,
             predict=st_predict, report=st_report)


def main(start="archive", stop=None):
    i0 = STAGES.index(start); i1 = STAGES.index(stop) + 1 if stop else len(STAGES)
    log("=" * 70); log(f"자동 최적화 시작: {' → '.join(STAGES[i0:i1])}")
    t_all = time.time()
    for st_ in STAGES[i0:i1]:
        t = time.time(); log(f"▶ {st_}")
        try:
            FUNCS[st_]()
        except Exception as e:
            log(f"✖ {st_} 실패: {e}"); log(traceback.format_exc())
            log(f"고친 뒤 이 단계부터 다시: python -m core.auto {st_}")
            put("error", dict(stage=st_, message=str(e)))
            return 1
        log(f"✔ {st_} 완료 ({(time.time() - t) / 60:.1f}분)")
        s = summary(); done = s.get("done", []); done.append(st_); put("done", done)
    log(f"자동 최적화 완료: 전체 {(time.time() - t_all) / 60:.0f}분")
    put("error", None)
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(main(a[0] if a else "archive", a[1] if len(a) > 1 else None))
