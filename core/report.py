"""결과보고서 자동 작성: results/ 폴더에 저장된 결과를 모아 표와 그래프로 정리한다.
각 항목은 블록(문단·표·그래프) 목록으로 만들고, 같은 블록으로 HTML과 Word(DOCX)를 함께 만든다."""
import json, html as H
import numpy as np, pandas as pd
import plotly.graph_objects as go
from . import config as C, inputs as I, runs as R, trainset as T

SECTIONS = {"overview": "1. 분석 개요", "data": "2. 자료 구축 현황", "qc": "3. 자료검토(전처리) 내역", "hms": "4. HEC-HMS 보정·검증",
            "scen": "5. 홍수 시나리오", "train": "6. 학습자료 구성", "ai": "7. AI 모형 설정·학습결과", "pred": "8. 예측·성능평가"}
NAVY, BLUE, INK, LINE, SOFT = "#0F2A47", "#1D5FA8", "#1E293B", "#DCE3EC", "#F3F6FA"
COLORWAY = ["#1D5FA8", "#D64545", "#2E9E6A", "#E8833A", "#7A5BC2", "#2BA3B5", "#B5832B", "#64748B"]
CSS = """
*{box-sizing:border-box}
body{font-family:'Pretendard','Malgun Gothic','Apple SD Gothic Neo',sans-serif;max-width:1040px;margin:0 auto;padding:0 28px 48px;
     color:#1E293B;line-height:1.65;font-size:14.5px;background:#fff}
.cover{background:linear-gradient(120deg,#0F2A47 0%,#1D5FA8 72%,#2B7BC4 100%);color:#fff;border-radius:0 0 18px 18px;
       padding:34px 36px 28px;margin:0 -28px 26px}
.cover .k{font-size:12px;letter-spacing:.1em;color:#A9C8EA;font-weight:600}
.cover h1{font-size:28px;line-height:1.3;margin:6px 0 10px;border:0;padding:0;color:#fff;font-weight:780;letter-spacing:-.01em}
.cover .meta{font-size:13px;color:#DCE8F6}
.cover .chips{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
.cover .chip{background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);border-radius:999px;padding:3px 12px;font-size:12.5px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:0 0 22px}
.kpi{border:1px solid #DCE3EC;border-radius:14px;padding:14px 16px;background:#F3F6FA}
.kpi .l{font-size:12.5px;color:#64748B;font-weight:600}
.kpi .v{font-size:24px;font-weight:780;color:#0F2A47;line-height:1.25;margin-top:4px}
.kpi .s{font-size:12px;color:#64748B;margin-top:2px}
.toc{border:1px solid #DCE3EC;border-radius:14px;padding:14px 20px;margin:0 0 8px}
.toc .t{font-weight:700;color:#0F2A47;margin-bottom:6px}
.toc ol{margin:0;padding-left:0;list-style:none;columns:2;column-gap:28px}
.toc li{padding:3px 0;break-inside:avoid}.toc a{color:#1D5FA8;text-decoration:none}
h2{font-size:20px;color:#0F2A47;margin:40px 0 12px;padding-bottom:8px;border-bottom:2px solid #1D5FA8;display:flex;align-items:center;gap:10px}
h2 .n{background:#1D5FA8;color:#fff;border-radius:8px;font-size:14px;min-width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;padding:0 6px}
h3{font-size:15.5px;color:#1D5FA8;margin:22px 0 8px}
p{margin:8px 0}
table{border-collapse:separate;border-spacing:0;margin:10px 0 14px;font-size:13px;width:100%;border:1px solid #DCE3EC;border-radius:10px;overflow:hidden}
th,td{padding:7px 10px;text-align:center;border-bottom:1px solid #E6EBF2}
th{background:#EAF1FA;color:#0F2A47;font-weight:700}
tr:nth-child(even) td{background:#F8FAFC}tr:last-child td{border-bottom:0}
.note{color:#64748B;font-size:13px}
.tw{overflow-x:auto}table.wide th,table.wide td{font-size:11.5px;padding:5px 6px;white-space:nowrap}
.box{background:#F3F6FA;border-left:4px solid #1D5FA8;border-radius:8px;padding:10px 14px;margin:10px 0}
.fig{border:1px solid #DCE3EC;border-radius:14px;padding:8px 10px;margin:12px 0}
.foot{margin-top:44px;padding-top:12px;border-top:1px solid #DCE3EC;color:#94A3B8;font-size:12px;text-align:center}
@page{size:A4;margin:14mm 12mm}
@media print{body{padding:0;font-size:12.5px;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .cover{margin:0 0 20px;border-radius:14px}.toc{display:none}.fig,.kpi{page-break-inside:avoid;break-inside:avoid}tr{break-inside:avoid}thead{display:table-header-group}
  h2{page-break-after:avoid;break-after:avoid}
  .tw{overflow:visible}table.wide th,table.wide td{font-size:9px;padding:4px 3px;white-space:normal}}
"""


def _num(x):
    if isinstance(x, (int, np.integer)): return f"{x:,}"
    if pd.isna(x): return "-"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _t(df, n=40):
    if df is None or len(df) == 0: return "<p class='note'>자료 없음</p>"
    wide = df.shape[1] > 9   # 열이 많은 표는 글자를 줄이고 가로 스크롤
    t = df.head(n).to_html(index=False, border=0, na_rep="-", float_format=_num, classes="wide" if wide else None)
    return f"<div class='tw'>{t}</div>" if wide else t


def _f(fig, h=380):
    fig.update_layout(height=h, margin=dict(t=44, b=30, l=56, r=20), template="plotly_white", colorway=COLORWAY,
                      font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", size=12, color=INK),
                      title_font=dict(size=14.5, color=NAVY), legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"),
                      paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#EDF1F6", linecolor=LINE); fig.update_yaxes(gridcolor="#EDF1F6", linecolor=LINE)
    from .figfmt import kdate; kdate(fig)
    return "<div class='fig'>" + fig.to_html(full_html=False, include_plotlyjs=False) + "</div>"


def _read_json(p):
    try: return json.loads(p.read_text(encoding="utf-8"))
    except Exception: return None


# 블록: ("p", 글) ("note", 글) ("h3", 소제목) ("box", 글) ("table", 표, 최대행수) ("fig", 그래프, 높이)
def _P(t): return ("p", t)
def _NOTE(t): return ("note", t)
def _H3(t): return ("h3", t)
def _BOX(t): return ("box", t)
def _TBL(df, n=40): return ("table", df, n)
def _FIG(fig, h=380): return ("fig", fig, h)


def _html(blocks):
    out = []
    for b in blocks:
        k = b[0]
        if k == "p": out.append(f"<p>{b[1]}</p>")
        elif k == "note": out.append(f"<p class='note'>{b[1]}</p>")
        elif k == "h3": out.append(f"<h3>{b[1]}</h3>")
        elif k == "box": out.append(f"<div class='box'>{b[1]}</div>")
        elif k == "table": out.append(_t(b[1], b[2]))
        elif k == "fig": out.append(_f(b[1], b[2]))
    return "".join(out)


def sec_overview():
    k = C.target(); p = R.current_params(); st = C.STATIONS.get(k, {})
    rows = pd.DataFrame([["HMS 연계 지점", f"{st.get('name', k)} ({k})"], ["유역면적", f"{C.area_km2():g} km²"],
                         ["강우관측소(입력)", ", ".join(st.get("rf", []))], ["HMS 매개변수", f"CN {p['CN']}, Tc {p['Tc']} hr, R {p['R']} hr"],
                         ["매개변수 출처", p.get("source", "")], ["HMS 프로젝트", str(C.hms_dir())]], columns=["항목", "내용"])
    return [_P("HEC-HMS 강우-유출 모형으로 홍수 시나리오를 만들고, 관측자료와 함께 AI(LSTM) 수위예측 모형의 학습자료로 활용하였다. "
               "자료관리·자료검토·학습자료 구축·학습·예측·평가를 하나의 웹앱에서 수행하였다."), _TBL(rows)]


def sec_data():
    rows = []
    for kind, code, path in I.files():
        try: rows.append(I.describe(kind, code, path))
        except Exception as e: rows.append(dict(종류=kind, 관측소=code, 파일=path.name, 오류=str(e)))
    dt = pd.DataFrame(rows).drop(columns=["파일"], errors="ignore")
    z = I._csv("영점표고.csv")
    return [_P("input 폴더의 관측자료를 1시간 자료로 변환하였다(수위는 정시값, 강우는 1시간 합계). 수위는 영점표고 표에 따라 기준영점으로 변환하였다."),
            _TBL(dt, 60), _H3("영점표고 변환"), _TBL(z)]


def sec_qc():
    logs = [pd.read_csv(p) for p in sorted((C.RESULTS / "qc").glob("*_log.csv"))] if (C.RESULTS / "qc").exists() else []
    if not logs: return [_NOTE("저장된 수정 이력이 없습니다.")]
    lg = pd.concat(logs)
    summ = lg.groupby(["관측소", "처리"]).agg(구간수=("건수", "size"), 수정값=("건수", "sum")).reset_index()
    return [_P("자동 탐지(스파이크·급변·값 고정·결측)된 후보를 그래프로 확인하여 수정하였다."), _TBL(summ), _H3("수정 이력"), _TBL(lg, 60)]


def sec_hms():
    f = C.RESULTS / "calibration.csv"
    if not f.exists(): return [_NOTE("보정 결과가 없습니다.")]
    p = R.current_params()
    if p.get("mode") == "rain_adj":
        out = [_P("관측 유역평균강우는 관측소가 적어 집중호우를 덜 잡을 수 있으므로, 후보 매개변수마다 사상별로 HMS 첨두가 관측 첨두와 같아지는 "
                  f"강우배율(강우 보정계수 k)을 구하고, 목적함수(보정 후 평균 NSE − {p.get('w_k', 0.2):g}×평균|ln k|)가 가장 큰 CN, Tc, R을 "
                  "격자탐색으로 골랐다. 표의 NSE·첨두오차는 관측 강우를 그대로 넣은 결과(검증 사상은 이것으로 평가), 보정후NSE는 보정계수를 적용한 결과이다."),
               _BOX(f"보정 결과: CN(AMC-II) {p.get('CN')} · Tc {p.get('Tc')} hr · R {p.get('R')} hr"
                    + (" · 사상별 선행강우(AMC) 반영" if p.get("amc") else "") + " · 강우 보정계수 "
                    + ", ".join(f"{k} {v:.2f}" for k, v in (p.get("rain_adj") or {}).items())), _TBL(pd.read_csv(f))]
    else:
        out = [_P(f"목적함수(평균 NSE − {p.get('w_peak', 0.5):g}×평균 첨두오차율)를 최대화하도록 CN, Tc, R을 격자탐색으로 보정하였다."),
               _BOX(f"보정 결과: CN(AMC-II) {p.get('CN')} · Tc {p.get('Tc')} hr · R {p.get('R')} hr"
                    + (" · 사상별 선행강우(AMC) 반영" if p.get("amc") else "")), _TBL(pd.read_csv(f))]
    for k in C.EVENTS:
        g = C.RESULTS / f"event_{k}.csv"
        if g.exists():
            e = pd.read_csv(g, index_col=0, parse_dates=True); fig = go.Figure()
            fig.add_scatter(x=e.index, y=e.Q_obs, name="관측", line=dict(color=INK, width=1.6)); fig.add_scatter(x=e.index, y=e.Q_sim, name="HMS", line=dict(color="#D64545", dash="dash", width=1.6))
            if "Q_sim_adj" in e: fig.add_scatter(x=e.index, y=e.Q_sim_adj, name="HMS(강우 보정계수)", line=dict(color="#2E9E6A", dash="dot", width=1.6))
            fig.update_layout(title=f"{k} ({C.EVENTS[k][2]})", yaxis_title="유량 (m³/s)"); out.append(_FIG(fig, 300))
    return out


def sec_scen():
    sc = R.list_scenarios()
    if not sc: return [_NOTE("시나리오가 없습니다.")]
    rows, fig = [], go.Figure()
    for sid in sc:
        df = R.load_scenario(sid); x = (df.index - df.index[0]) / pd.Timedelta("1h")
        fig.add_scatter(x=x, y=df.WL, name=sid, line=dict(width=1))
        rows.append(dict(시나리오=sid, 총강우_mm=round(df.rain.sum(), 1), 강우보정계수=sc[sid].get("rain_adj", "-"), 첨두유량=round(df.Q.max()),
                         첨두수위=round(df.WL.max(), 2), 외삽_hr=int(df.extrapolated.sum())))
    fig.update_layout(title="시나리오별 수위", xaxis_title="경과시간 (hr)", yaxis_title="수위 (m)")
    used = T.selected(T.load_cfg(), sc)
    return [_P("HMS 유량을 수위-유량 관계곡선으로 수위로 환산하였다. S2A는 사상별 강우 보정계수로 관측 첨두를 재현한 강우를 기준으로 증폭한 시나리오이다"
               "(HMS 입력 = 관측강우×보정계수×배율, 학습자료의 강우 = 관측강우×배율)."), _TBL(pd.DataFrame(rows), 60), _FIG(fig),
            _NOTE(f"학습에 사용한 시나리오 {len(used)}개: " + ", ".join(used) if used else "학습에 사용한 시나리오 없음")]


def sec_train():
    cfg = T.load_cfg()
    rows = pd.DataFrame([["예측지점", cfg.get("code")], ["학습기간", f"{cfg['start']} ~ {cfg['end']}"],
                         ["강우사상 추출", f"{cfg['rain_thr']} mm/h 이상, 전 {cfg['pre_h']}시간·후 {cfg['post_h']}시간" if cfg["event_only"] else "사용 안 함"],
                         ["결측 제외", "예" if cfg["drop_na"] else "아니오"], ["HMS 시나리오 추가", "예" if cfg["use_sim"] else "아니오"]],
                        columns=["조건", "값"])
    ex = pd.DataFrame(cfg["excludes"], columns=["시작", "끝", "메모"])
    out = [_TBL(rows), _H3("학습 제외 구간 (예측·평가용)"), _TBL(ex)]
    sel = (_read_json(C.RESULTS / "auto_summary.json") or {}).get("select")
    if sel and sel.get("rank"):
        out += [_H3("학습 시나리오 조합 비교 (자동 최적화)"),
                _P("2018년·2021년 홍수기를 하나씩 학습에서 빼고(그 해 호우로 만든 시나리오도 제외) 조합마다 LSTM을 학습한 뒤, 뺀 기간의 예측 성능으로 "
                   f"조합을 골랐다(점수 = NSE − 0.5×|첨두오차|/관측첨두). 2023년 시험기간은 고르는 데 쓰지 않았다. 선택: {sel.get('best')}"),
                _TBL(pd.DataFrame(sel["rank"]).round(3)), _TBL(pd.DataFrame(sel["rows"])[["조합", "검증기간", "시나리오수", "NSE", "RMSE", "관측첨두", "예측첨두", "점수"]])]
    return out


def sec_ai():
    meta = _read_json(C.RESULTS / "models" / "latest_meta.json")
    if not meta: return [_NOTE("학습 결과가 없습니다.")]
    hp = pd.DataFrame([[k, v] for k, v in meta["hp"].items()], columns=["하이퍼파라미터", "값"])
    fig = go.Figure()
    for name, h in meta["hist"].items():
        h = pd.DataFrame(h); fig.add_scatter(x=h.epoch, y=h["학습손실"], name=f"{name} 학습")
        fig.add_scatter(x=h.epoch, y=h["검증손실"], name=f"{name} 검증", line=dict(dash="dash"))
    fig.update_layout(title="손실곡선", xaxis_title="epoch", yaxis_type="log")
    out = [_P(f"모형: {meta['backend']} · 학습 시각 {meta['time']} · 입력변수 {', '.join(meta['feats'])}"), _TBL(hp), _FIG(fig, 320),
           _H3("학습·검증 성능"), _TBL(pd.DataFrame(meta["metrics"]))]
    runs = C.RESULTS / "ai_runs.csv"
    if runs.exists(): out += [_H3("학습 이력(조건별 비교)"), _TBL(pd.read_csv(runs), 30)]
    return out


def sec_pred():
    pj = _read_json(C.RESULTS / "pred_last.json"); pf = C.RESULTS / "pred_last.csv"
    if not pj or not pf.exists(): return [_NOTE("예측 결과가 없습니다.")]
    out_df = pd.read_csv(pf, index_col=0, parse_dates=True); fig = go.Figure()
    pal = ["#D64545", "#2E9E6A", "#E8833A"]
    for i, c in enumerate(out_df.columns):
        fig.add_scatter(x=out_df.index, y=out_df[c], name=c, line=dict(color=INK, width=1.5) if c == "관측" else dict(color=pal[(i - 1) % 3], dash="dash", width=1.5))
    for k, v in (pj.get("levels") or {}).items():
        if v: fig.add_hline(y=v, line=dict(dash="dot", width=1, color=WARN.get(k, "#94A3B8")), annotation_text=f"{k} {v:g} m", annotation_position="top left")
    fig.update_layout(title=f"{pj['lead']}시간 선행 예측 ({pj['period'][0]} ~ {pj['period'][1]})", yaxis_title="수위 (m)")
    note = "학습에 쓰지 않은 기간" if not pj.get("overlap") else f"주의: 예측 기간의 {pj['overlap']*100:.0f}%가 학습기간과 겹침"
    out = [_P(f"예측 기간 {pj['period'][0]} ~ {pj['period'][1]} ({note})"), _FIG(fig, 420), _TBL(pd.DataFrame(pj["metrics"]))]
    if pj.get("warn"): out += [_H3("특보 기준수위 도달 평가"), _TBL(pd.DataFrame(pj["warn"]))]
    return out


WARN = {"관심": "#2E9E6A", "주의": "#D9A400", "경계": "#E8833A", "심각": "#D64545"}


def _kpi_items():
    """핵심 결과(저장된 예측 결과가 있을 때만): (안내 문구, [(제목, 값, 설명), ...])"""
    pj = _read_json(C.RESULTS / "pred_last.json")
    if not pj or not pj.get("metrics"): return None, []
    items = []
    for m in pj["metrics"]:
        items.append((f"{m.get('모형')} · NSE", f"{float(m.get('NSE')):.3f}", f"예측 첨두 {m.get('예측첨두')} m / 관측 {m.get('관측첨두')} m"))
    hit = [w for w in pj.get("warn") or [] if w.get("판정") == "적중"]
    if pj.get("warn"):
        best = max({w.get("모형") for w in pj["warn"]}, key=lambda n: sum(1 for w in hit if w.get("모형") == n))
        nh = sum(1 for w in hit if w.get("모형") == best); nl = sum(1 for w in pj["warn"] if w.get("모형") == best and w.get("판정") != "둘 다 미도달(정상)")
        items.append((f"특보 기준수위 적중 ({best})", f"{nh} / {nl}", "관측이 도달한 단계 중 예측도 도달"))
    return f"핵심 결과 · {pj['lead']}시간 선행 예측, {pj['period'][0]} ~ {pj['period'][1]}", items


def _kpis():
    """표지 아래 핵심 결과 카드(저장된 예측 결과가 있을 때만)"""
    lead, items = _kpi_items()
    if not items: return ""
    cards = [f"<div class='kpi'><div class='l'>{H.escape(l)}</div><div class='v'>{v}</div><div class='s'>{sub}</div></div>" for l, v, sub in items]
    return f"<p class='note' style='margin:0 0 8px'>{lead}</p><div class='kpis'>" + "".join(cards) + "</div>"


FUNCS = dict(overview=sec_overview, data=sec_data, qc=sec_qc, hms=sec_hms, scen=sec_scen, train=sec_train, ai=sec_ai, pred=sec_pred)


def _chips():
    k_ = C.target(); stn = C.STATIONS.get(k_, {})
    chips = [f"대상 지점 · {stn.get('name', k_)} ({k_})"]
    try: chips.append(f"유역면적 · {C.area_km2():g} km²")
    except Exception: pass
    return chips


def _blocks(sections):
    """항목별 블록 목록. 실패한 항목은 안내 문구 하나로 대신한다."""
    out = {}
    for k in sections:
        try: out[k] = FUNCS[k]()
        except Exception as e: out[k] = [_NOTE(f"작성 실패: {H.escape(str(e))}")]
    return out


def _build_html(sections, title, blocks, made):
    chips = _chips()
    body = [f"<div class='cover'><div class='k'>FLOOD FORECASTING REPORT · HEC-HMS × LSTM</div><h1>{H.escape(title)}</h1>"
            f"<div class='meta'>작성일 {made:%Y-%m-%d %H:%M} · HEC-HMS 연계 AI 홍수예측 통합 웹앱 자동 생성</div>"
            "<div class='chips'>" + "".join(f"<span class='chip'>{H.escape(c)}</span>" for c in chips) + "</div></div>"]
    try: body.append(_kpis())
    except Exception: pass
    body.append("<div class='toc'><div class='t'>목차</div><ol>" +
                "".join(f"<li><a href='#s-{k}'>{SECTIONS[k]}</a></li>" for k in sections) + "</ol></div>")
    def head(k):
        num, name = SECTIONS[k].split(". ", 1)
        return f"<h2 id='s-{k}'><span class='n'>{num}</span>{name}</h2>"
    for k in sections:
        try: body.append(head(k) + _html(blocks[k]))
        except Exception as e: body.append(head(k) + f"<p class='note'>작성 실패: {H.escape(str(e))}</p>")
    body.append("<div class='foot'>HEC-HMS 연계 AI 홍수예측 통합 웹앱 · 자동 생성 보고서</div>")
    return ("<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>" + H.escape(title) + "</title>"
            "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><style>" + CSS + "</style></head><body>"
            + "".join(body) + "</body></html>")


def build(sections, title):
    """HTML 보고서만 만든다."""
    return _build_html(sections, title, _blocks(sections), pd.Timestamp.now())


def build_all(sections, title):
    """HTML과 Word(DOCX)를 같은 내용으로 함께 만든다 → (html, docx 바이트 또는 None, 안내 문구)"""
    made = pd.Timestamp.now(); blocks = _blocks(sections)
    html = _build_html(sections, title, blocks, made)
    try:
        from . import report_docx as RD
        try: lead, items = _kpi_items()
        except Exception: lead, items = None, []
        docx, n_skip = RD.build(title, made, _chips(), lead, items, [(SECTIONS[k], blocks[k]) for k in sections])
        note = ("Word 파일에 그래프를 넣으려면 matplotlib이 필요합니다(Anaconda Prompt에서 conda activate hms → pip install matplotlib). "
                "HTML 보고서에는 그래프가 들어 있습니다.") if n_skip else ""
        return html, docx, note
    except Exception as e:
        return html, None, f"Word(DOCX) 파일을 만들지 못했습니다: {e}"
