# -*- coding: utf-8 -*-
"""HEC-HMS 연계 AI 홍수예측 통합 웹앱
기본 설정 → 자료관리 → 자료검토 → HMS 연결·보정 → 시나리오 분석 → 학습자료 구축 → AI 모형 학습 → 예측·평가 → 결과보고서"""
import json, os, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from core import workspace as W
from core.figfmt import kdate
from core import config as C, inputs as I, qc, scenario as S, dataset as D, model as M, runs as R, trainset as T

st.set_page_config(page_title="HMS·AI 홍수예측 웹앱", page_icon="🌊", layout="wide")
BLUE, RED, GRAY, ORANGE, GREEN = "#1D5FA8", "#D64545", "#64748B", "#E8833A", "#2E9E6A"
WARN_COLORS = {"관심": "#2E9E6A", "주의": "#D9A400", "경계": "#E8833A", "심각": "#D64545"}
NAVY, INK, LINE, SOFT = "#0F2A47", "#1E293B", "#DCE3EC", "#F3F6FA"

# ── 화면 디자인(글자 크기·카드·표). 계산과는 무관하며, 이 블록을 지워도 기능은 그대로입니다 ──
st.markdown(f"""<style>
.block-container {{padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px;}}
.stAppDeployButton {{display: none;}}
.stApp h1 {{font-size: 1.85rem; font-weight: 750; color: {NAVY}; letter-spacing: -0.01em;
           padding-bottom: .55rem; border-bottom: 3px solid {BLUE}; margin-bottom: .9rem;}}
.stApp h2, .stApp h3 {{color: {NAVY}; font-weight: 700;}}
.stApp h3 {{font-size: 1.2rem; margin-top: .6rem;}}
[data-testid="stCaptionContainer"] {{color: #5B6B80;}}
[data-testid="stMetric"] {{background: {SOFT}; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 16px;}}
[data-testid="stMetricValue"] {{color: {NAVY}; font-weight: 700; font-size: 1.65rem;}}
[data-testid="stMetricLabel"] p {{font-weight: 600; color: #475569;}}
[data-testid="stExpander"] details {{border-radius: 12px; border-color: {LINE};}}
[data-testid="stExpander"] summary p {{font-weight: 650;}}
.stTabs [data-baseweb="tab-list"] {{gap: 6px; border-bottom: 1px solid {LINE};}}
.stTabs [data-baseweb="tab"] {{font-weight: 600; padding: 6px 14px; border-radius: 10px 10px 0 0;}}
.stTabs [aria-selected="true"] {{background: {SOFT};}}
[data-testid="stDataFrame"], [data-testid="stTable"] {{border-radius: 10px; overflow: hidden;}}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{border-radius: 10px; font-weight: 600; padding: .45rem 1.1rem;}}
[data-testid="stAlert"] {{border-radius: 12px;}}
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [role="radiogroup"], [data-testid="stSidebar"] [role="radiogroup"] > div {{width: 100% !important; max-width: 100% !important;}}
[data-testid="stSidebar"] [role="radiogroup"] {{display: flex; flex-direction: column; align-items: stretch;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{display: flex; width: 100% !important; box-sizing: border-box; padding: 8px 12px; border-radius: 8px; margin-bottom: 2px;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{display: none;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{font-size: .98rem; color: #C9D6E5;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{background: rgba(255,255,255,.07);}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{background: rgba(255,255,255,.14); box-shadow: inset 3px 0 0 #6FB1F0;}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{font-weight: 700; color: #FFFFFF;}}
.brand {{padding: 4px 2px 16px; margin-bottom: 10px; border-bottom: 1px solid rgba(255,255,255,.15);}}
.brand .t {{font-size: 1.22rem; font-weight: 750; color: #FFFFFF; letter-spacing: -0.01em;}}
.brand .s {{font-size: .8rem; color: #A9BCD3; margin-top: 2px;}}
.sideinfo {{margin-top: 14px; padding: 12px 14px; border-radius: 12px; background: rgba(255,255,255,.06);
            border: 1px solid rgba(255,255,255,.12); font-size: .8rem; line-height: 1.55; color: #C9D6E5;}}
.sideinfo b {{color: #FFFFFF; font-weight: 650;}}
.sideinfo code {{background: rgba(255,255,255,.1); color: #E6EDF5; font-size: .76rem; padding: 1px 5px; border-radius: 4px;}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, #1D5FA8 70%, #2B7BC4 100%); color: #FFFFFF;
        border-radius: 16px; padding: 26px 30px 24px; margin: 0 0 22px;}}
.hero .k {{font-size: .82rem; letter-spacing: .08em; color: #A9C8EA; font-weight: 600;}}
.hero .t {{font-size: 1.9rem; font-weight: 780; margin: 4px 0 8px; letter-spacing: -0.015em;}}
.hero .d {{font-size: .98rem; color: #DCE8F6; line-height: 1.6;}}
.hero .chips {{margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}}
.hero .chip {{background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); border-radius: 999px;
              padding: 4px 12px; font-size: .82rem; color: #FFFFFF;}}
.steps {{display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 6px 0 18px;}}
@media (max-width: 1100px) {{ .steps {{grid-template-columns: repeat(2, minmax(0, 1fr));}} }}
.step {{border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px 15px; background: #FFFFFF; position: relative;}}
.step.ok {{border-color: #BFE3CF; background: #F4FBF7;}}
.step .h {{display: flex; align-items: center; gap: 10px; margin-bottom: 7px;}}
.step .n {{flex: 0 0 auto; width: 28px; height: 28px; border-radius: 50%; background: {SOFT}; color: {NAVY};
           font-weight: 750; font-size: .9rem; display: flex; align-items: center; justify-content: center; border: 1px solid {LINE};}}
.step.ok .n {{background: #2E9E6A; color: #FFFFFF; border-color: #2E9E6A;}}
.step .m {{font-weight: 700; color: {NAVY}; font-size: 1.02rem; white-space: nowrap;}}
.step .st {{margin-left: auto; font-size: .76rem; font-weight: 650; padding: 2px 9px; border-radius: 999px;
            background: #EEF2F7; color: #64748B; white-space: nowrap;}}
.step.ok .st {{background: #DDF3E7; color: #1F7A4F;}}
.step .d {{font-size: .86rem; color: #475569; line-height: 1.5;}}
.step .d code {{font-size: .8rem; background: {SOFT}; padding: 0 4px; border-radius: 4px; color: {NAVY};}}
</style>""", unsafe_allow_html=True)
MODEL_DIR = C.RESULTS / "models"; MODEL_DIR.mkdir(exist_ok=True)
QC_DIR = C.RESULTS / "qc"; QC_DIR.mkdir(exist_ok=True)


@st.cache_data(show_spinner=False)
def _zero_years(g, stamp):
    return ", ".join(map(str, I.rf_zero_year_list(g))) or "-"


def _rf_stamp(g): return tuple(sorted((str(p), p.stat().st_mtime) for k, c, p in I.files() if k == "RF" and c == g))


def _plot(fig, *a, **k):
    fig.update_layout(template="plotly_white", font=dict(family="Pretendard, 'Malgun Gothic', sans-serif", size=12.5, color=INK),
                      title_font=dict(size=15, color=NAVY), hoverlabel=dict(font_size=12),
                      legend=dict(bgcolor="rgba(255,255,255,0)"), paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#EDF1F6", linecolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor="#EDF1F6", linecolor=LINE, zeroline=False)
    return st.plotly_chart(kdate(fig), *a, **k)


def _sel_range(ev):
    """plotly 선택 결과 → (시작, 끝). 좌우 드래그(box)의 x 범위를 우선 쓰고, 없으면 선택된 점의 시각."""
    try:
        sel = ev.selection
        bx = sel.get("box") if isinstance(sel, dict) else getattr(sel, "box", None)
        if bx:
            xs = [pd.Timestamp(x) for b in bx for x in b.get("x", [])]
            if xs: return (min(xs).floor("10min"), max(xs).ceil("10min"))
        pts = sorted(pd.Timestamp(p_["x"]) for p_ in sel.points)
        if pts: return (pts[0], pts[-1])
    except Exception: pass
    return None


def _line(s_, title=""):
    f_ = go.Figure(go.Scatter(x=s_.index, y=s_.values, name=s_.name or "", line=dict(color=BLUE)))
    f_.update_layout(height=300, margin=dict(t=30 if title else 10, b=10), title=title, yaxis_title="유량 (m³/s)")
    return _plot(f_, width='stretch')


def stn_name(code): return f"{C.STATIONS.get(code, {}).get('name') or C.RAIN_NAMES.get(code, code)} ({code})"


def rain_fig(rain, series, title, ylab="수위 (m)", height=460, levels=None):
    f = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.28, 0.72], vertical_spacing=0.03)
    if rain is not None:
        f.add_bar(x=rain.index, y=rain.values, name="유역평균강우", marker_color="#3B7DD8", marker_line_width=0, row=1, col=1)
    for name, s, color, dash in series:
        f.add_scatter(x=s.index, y=s.values, name=name, line=dict(color=color, dash=dash, width=1.6), row=2, col=1)
    for k, v in (levels or {}).items():
        if v: f.add_hline(y=v, line=dict(color=WARN_COLORS[k], dash="dash", width=1), annotation_text=f"{k} {v:g} m",
                          annotation_position="top left", row=2, col=1)
    f.update_yaxes(title="강우 (mm/h)", autorange="reversed", row=1, col=1)
    f.update_yaxes(title=ylab, row=2, col=1)
    f.update_layout(title=title, height=height, margin=dict(t=50, b=20), legend=dict(orientation="h", y=-0.12))
    return f


def hourly(): return D.hourly()


def reload_all():
    C.reload(); D.reset(); st.cache_data.clear()


def log_box():
    box = st.empty(); lines = []
    def lg(m):
        lines.append(str(m)); box.code("\n".join(lines[-12:]))
    return lg


# ───────────────────────── 메뉴 ─────────────────────────
for _m in W.sync(): st.toast(_m)   # 대상 지점이 바뀌면 이전 결과를 results/보관_<지점>으로 옮김
PAGES = ["개요", "0 기본 설정", "1 자료관리", "2 자료검토", "3 HMS 연결·보정", "4 시나리오 분석",
         "5 학습자료 구축", "6 AI 모형 학습", "7 예측·평가", "8 결과보고서"]
st.sidebar.markdown("<div class='brand'><div class='t'>🌊 HMS·AI 홍수예측</div><div class='s'>HEC-HMS 연계 LSTM 수위예측 웹앱</div></div>",
                    unsafe_allow_html=True)
page = st.sidebar.radio("메뉴", PAGES, label_visibility="collapsed")
st.sidebar.markdown(f"<div class='sideinfo'><b>대상 지점</b><br>{stn_name(C.target())}<br><br><b>HEC-HMS 프로젝트</b><br><code>{C.SETTINGS.get('hms', {}).get('project_dir') or '미연결'}</code>"
                    f"<br><br><b>AI 모형</b><br>{M.backend()}</div>", unsafe_allow_html=True)


# ───────────────────────── 개요 ─────────────────────────
if page == "개요":
    st.markdown(f"""<div class='hero'><div class='k'>FLOOD FORECASTING · HEC-HMS × LSTM</div>
<div class='t'>HEC-HMS 연계 AI 홍수예측 통합 웹앱</div>
<div class='d'>홍수통제소 관측자료 정리부터 이상치 검토, HEC-HMS 홍수 시나리오, LSTM 학습·예측, 결과보고서까지 한 화면에서 처리합니다.</div>
<div class='chips'><span class='chip'>대상 지점 · {stn_name(C.target())}</span><span class='chip'>AI 모형 · {M.backend()}</span></div></div>""",
                unsafe_allow_html=True)
    _auto = C.RESULTS / "auto_summary.json"
    if _auto.exists():
        try:
            _as = json.loads(_auto.read_text(encoding="utf-8"))
            with st.expander(f"자동 최적화 결과 ({_as.get('updated', '')})" + (" · 진행 중 또는 중단" if _as.get("error") or "report" not in (_as.get("done") or []) else ""),
                             expanded=False):
                if _as.get("error"): st.warning(f"{_as['error'].get('stage')} 단계에서 멈춤: {_as['error'].get('message')}")
                _cp = (_as.get("calib") or {}).get("params")
                if _cp: st.markdown(f"**3 HMS 보정**: CN {_cp['CN']} · Tc {_cp['Tc']} hr · R {_cp['R']} hr · 강우 보정계수 "
                                    + ", ".join(f"{k_} {v_:.2f}" for k_, v_ in (_cp.get("rain_adj") or {}).items()))
                _sl = _as.get("select")
                if _sl:
                    st.markdown(f"**4·5 학습 시나리오 조합**: {_sl['best']} ({len(_sl['sim_use'])}개)")
                    st.dataframe(pd.DataFrame(_sl["rank"]).round(3), hide_index=True, width='stretch')
                _pr = _as.get("predict")
                if _pr: st.markdown("**7 2023년 홍수기 예측(시험)**"); st.dataframe(pd.DataFrame(_pr["metrics"]), hide_index=True, width='stretch')
                st.caption("자세한 진행 기록: results/auto_log.txt · 단계별 결과: results/auto_summary.json")
        except Exception as e_: st.caption(f"자동 최적화 결과 읽기 실패: {e_}")
    from core import hms as _h
    try: hms_ok = not _h.inspect()["problems"]
    except Exception: hms_ok = False
    done = {
        "0": (C.RESULTS / "setup_ok.json").exists(),
        "1": (C.RESULTS / "files_ok.json").exists() and bool(I.files()),
        "2": (C.RESULTS / "data_ok.json").exists() and bool(I.files()) and not I.is_stale(),
        "3": (C.RESULTS / "params.json").exists(),
        "4": bool(R.list_scenarios()),
        "5": (C.RESULTS / "train_cfg.json").exists(),
        "6": (C.RESULTS / "models" / "latest.pkl").exists(),
        "7": (C.RESULTS / "pred_last.json").exists(),
        "8": (C.RESULTS / "report.html").exists()}
    rows = [("0", "기본 설정", "예측 대상 수위관측소 선택, 지점·관측소 설정표 확인"),
            ("1", "자료관리", "`input` 폴더 수위·강우 파일 점검(홍수통제소 내려받기 양식 그대로) → 자료 확인 완료"),
            ("2", "자료검토", "수위 검토(강우사상·이상치 후보 이동, 보간·제거·값 지정), 강우 검토(주변 관측소 비교, 결측 처리) → 유역평균강우 → 검토 완료 · 1시간 학습용 자료 만들기"),
            ("3", "HMS 연결·보정", "HEC-HMS 경로 → 유역 매개변수 초기값 → 프로젝트 만들기·연결 → 연결 테스트 → 관측 호우사상 보정"),
            ("4", "시나리오 분석", "확률강우 시간분포 입력, 관측호우 배율·확률강우 시나리오를 HMS로 계산(일괄 생성 가능)"),
            ("5", "학습자료 구축", "학습기간·강우사상 추출·결측 제외·학습 제외 구간 설정"),
            ("6", "AI 모형 학습", "LSTM 하이퍼파라미터 설정 후 학습, 손실곡선·지표 확인"),
            ("7", "예측·평가", "기간을 넣어 예측, 성능지표·특보 기준수위 도달 평가"),
            ("8", "결과보고서", "선택한 항목으로 보고서 생성(HTML·Word 내려받기)")]
    n_done = sum(done.values())
    st.subheader(f"사용 순서와 진행 현황 · {n_done}/{len(rows)} 단계 완료")
    st.progress(n_done / len(rows))
    import re as _re
    _cd = lambda d: _re.sub(r"`([^`]+)`", r"<code>\1</code>", d)
    st.markdown("<div class='steps'>" + "".join(
        f"<div class='step{' ok' if done[n] else ''}'><div class='h'><span class='n'>{n}</span><span class='m'>{m}</span>"
        f"<span class='st'>{'완료' if done[n] else '대기'}</span></div><div class='d'>{_cd(d)}</div></div>" for n, m, d in rows) + "</div>",
                unsafe_allow_html=True)
    with st.popover("진행 현황 초기화"):
        st.caption("현재 지점의 결과(기본 설정·자료 확인 기록, 자료검토 수정본(수위·강우), 1시간 자료 기록, 연결 테스트, 보정, 시나리오, 학습 모델, 예측, 보고서)를 "
                   "`results/보관_초기화_<시각>` 폴더로 옮기고 처음 상태로 되돌립니다. 지우지 않으므로 필요하면 다시 꺼낼 수 있습니다. "
                   "input 폴더와 HMS 프로젝트 연결 설정은 그대로입니다.")
        if st.checkbox("초기화합니다", key="rst_ok") and st.button("초기화 실행", type="primary"):
            moved = W.reset_progress(); reload_all()
            st.success(f"results/{moved}로 옮겼습니다." if moved else "초기화할 결과가 없습니다."); st.rerun()
    arch = sorted(p.name for p in C.RESULTS.glob("보관_*"))
    if arch: st.caption("보관된 다른 지점 결과: " + ", ".join(arch) + " (0 기본 설정에서 그 지점으로 바꾸면 자동으로 다시 불러옴)")


# ───────────────────────── 0 기본 설정 ─────────────────────────
elif page == "0 기본 설정":
    st.title("0 기본 설정")
    st.caption("예측 대상 수위관측소를 정하고, 지점·관측소 설정표를 확인하는 단계입니다.")
    def confirm_setup():
        (C.RESULTS / "setup_ok.json").write_text(json.dumps(dict(target=C.target(), time=str(pd.Timestamp.now()))), encoding="utf-8")
    ok0 = (C.RESULTS / "setup_ok.json").exists()
    a0, b0_ = st.columns([3, 1])
    a0.markdown(f"**상태**: {'✅ 확인 완료' if ok0 else '⬜ 아직 확인 전 — 대상 지점과 설정표를 확인하고 저장하거나 오른쪽 버튼을 누르세요'}")
    if b0_.button("현재 설정으로 확인 완료", disabled=ok0): confirm_setup(); st.rerun()

    st.subheader("예측 대상 수위관측소")
    s_ = I.settings(); codes = list(C.STATIONS)
    with st.form("target_form"):
        tgt = st.selectbox("대상 지점", codes, index=codes.index(C.target()) if C.target() in codes else 0, format_func=stn_name)
        if st.form_submit_button("대상 지점 저장", type="primary"):
            s_["target"] = tgt; I.save_settings(s_); reload_all()
            for _m in W.sync(): st.info(_m)
            confirm_setup(); reload_all(); st.success(f"대상 지점: {stn_name(tgt)}")
    sv = C.STATIONS.get(C.target(), {})
    st.caption(f"상류 수위관측소: {', '.join(map(stn_name, sv.get('wl', []))) or '없음'} · 강우관측소: {', '.join(map(stn_name, sv.get('rf', []))) or '없음'} "
               "(아래 지점정보.csv에서 `;`로 구분해 추가)")

    st.subheader("지점·관측소 설정표")
    tables = {"지점정보.csv": "예측지점·상류수위·강우관측소·HMS연계·특보 기준수위", "티센계수.csv": "유역평균강우 계산용 지배면적",
              "영점표고.csv": "기간별 자료영점 → 기준영점 변환", "수위유량곡선.csv": "Q = a(h−b)^c, 구간별",
              "확률강우.csv": "강우관측소·재현기간별 지속기간(분) 확률강우량", "관측소명.csv": "수위·강우관측소 이름(화면 표시용)",
              "유역매개변수.csv": "지점별 HMS 유역 매개변수(면적·CN·Tc·R·감수상수)와 하천기본계획 출처 — 3번 ②와 같은 값",
              "시간분포.csv": "확률강우 시간분포(Huff 회귀상수 a~g)와 출처 — 4번 시간분포와 같은 값"}
    tb = st.selectbox("설정표", list(tables), format_func=lambda k: f"{k} — {tables[k]}")
    df = I._csv(tb)
    ed = st.data_editor(df, num_rows="dynamic", width='stretch', key=f"ed_{tb}")
    if st.button("저장", key="save_tbl"):
        ed.to_csv(I.INPUT / tb, index=False, encoding="utf-8-sig"); reload_all(); confirm_setup(); st.success(f"{tb} 저장")


# ───────────────────────── 1 자료관리 ─────────────────────────
elif page == "1 자료관리":
    st.title("1 자료관리")
    t1, t2, t3 = st.tabs(["자료 현황", "자료 올리기", "시계열 조회"])

    with t1:
        st.caption(f"`{I.INPUT}` 폴더를 읽습니다. 파일 이름의 관측소코드와 폴더(수위·강우·유량·수위_비교용)로 종류를 구분합니다. 홍수통제소 DB 내려받기(.dat)와 홈페이지 CSV를 그대로 넣으면 됩니다. 같은 관측소 파일이 여러 개면 이어 붙입니다.")

        @st.cache_data(show_spinner="파일 점검 중...")
        def scan(stamp):
            rows = []
            for kind, code, path in I.files():
                try: rows.append(I.describe(kind, code, path))
                except Exception as e: rows.append(dict(종류=kind, 관측소=code, 파일=path.name, 오류=str(e)))
            return pd.DataFrame(rows)
        stamp = tuple((str(p), p.stat().st_mtime) for _, _, p in I.files())
        st.dataframe(scan(stamp), width='stretch', height=420)
        stale = I.is_stale()
        ok1 = (C.RESULTS / "files_ok.json").exists()
        st.caption("점검표에서 기간·간격·결측률을 확인하고 **자료 확인 완료**를 누르세요. 이상치 검토, 유역평균강우 계산, 1시간 학습용 자료 만들기는 **2 자료검토**에서 합니다.")
        if st.button("자료 확인 완료", type="primary", disabled=ok1 or not I.files()):
            (C.RESULTS / "files_ok.json").write_text(json.dumps(dict(time=str(pd.Timestamp.now()))), encoding="utf-8"); st.rerun()
        if ok1: st.success("자료 확인 완료 · 다음 단계: 2 자료검토")

    with t2:
        kind = st.radio("자료 종류", list(I.KINDS), horizontal=True)
        ups = st.file_uploader("CSV·엑셀 파일 (여러 개 가능). 홍수통제소 홈페이지 내려받기 형식 그대로 올리면 됩니다.",
                               type=["csv", "txt", "dat", "xlsx", "xls"], accept_multiple_files=True)
        for u in ups or []:
            name = u.name; code = I.code_of(Path(name))
            c1, c2 = st.columns([3, 1])
            code = c1.text_input(f"{name} 관측소코드", code or "", key=f"code_{name}")
            if c2.button("저장", key=f"save_{name}"):
                if not code: st.error("관측소코드를 입력하세요"); continue
                dst = I.INPUT / kind / (f"{code}_{name}" if not name.startswith(code) else name)
                dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(u.getvalue())
                try:
                    s = I.read_series(dst, I.KINDS[kind])
                    st.success(f"저장: {dst.name} · {s.index.min():%Y-%m-%d}~{s.index.max():%Y-%m-%d}, {int(s.notna().sum()):,}개")
                except Exception as e:
                    st.warning(f"저장은 했지만 읽기 실패: {e}")
        st.caption("올린 뒤 '자료 현황' 탭에서 점검하고, 2 자료검토에서 1시간 자료를 만들면 분석에 반영됩니다.")

    with t3:
        h = hourly()
        def _nm(code): return C.STATIONS.get(code, {}).get("name") or C.RAIN_NAMES.get(code) or code
        groups = [("수위", "WL_"), ("강우(관측소별)", "RF_"), ("유역평균강우", "RF_basin_"), ("유량", "Q_")]
        tg_ = C.target(); pick, label = [], {}
        for (g, pre), col in zip(groups, st.columns(4)):
            avail = [c[len(pre):] for c in h.columns if c.startswith(pre) and not (pre == "RF_" and c.startswith("RF_basin_"))]
            dflt = [tg_] if pre in ("WL_", "RF_basin_") and tg_ in avail else []
            sel = col.multiselect(g, avail, dflt, format_func=lambda c: f"{_nm(c)} ({c})", key=f"ts_{pre}")
            for c in sel: pick.append(pre + c); label[pre + c] = f"{g.split('(')[0]} {_nm(c)}"
        a, b = st.columns(2)
        lo, hi = h.index.min().date(), h.index.max().date()
        d0 = a.date_input("시작", format="YYYY-MM-DD", value=min(max(dt.date(2023, 7, 1), lo), hi), min_value=lo, max_value=hi)
        d1 = b.date_input("끝", format="YYYY-MM-DD", value=min(max(dt.date(2023, 7, 31), lo), hi), min_value=lo, max_value=hi)
        if d1 < d0: d0, d1 = d1, d0
        v = h.loc[str(d0):str(d1), pick] if pick else h.loc[str(d0):str(d1)].iloc[:, :0]
        days = (pd.Timestamp(d1) - pd.Timestamp(d0)).days
        unit = "mm/h"
        if days > 92:   # 3개월 넘으면 일 단위로 줄여서 그림(수위·유량 일최대, 강우 일합계) — 그래프 멈춤 방지
            agg = {c_: ("sum" if c_.startswith("RF_") else "max") for c_ in v.columns}
            v = v.resample("1D").agg(agg); unit = "mm/일"
            st.caption(f"기간이 {days}일이라 일 단위(수위·유량 일최대, 강우 일합계)로 표시합니다. 시간 단위로 보려면 3개월 이내로 줄이세요.")
        f = make_subplots(specs=[[{"secondary_y": True}]])
        for c_ in v.columns:
            if c_.startswith("RF_"): f.add_bar(x=v.index, y=v[c_], name=label.get(c_, c_), opacity=0.5, secondary_y=True)
            else: f.add_trace(go.Scattergl(x=v.index, y=v[c_], name=label.get(c_, c_), mode="lines"), secondary_y=False)
        f.update_yaxes(title="수위(m)·유량", secondary_y=False); f.update_yaxes(title=f"강우({unit})", autorange="reversed", secondary_y=True)
        f.update_layout(height=450, legend=dict(orientation="h", y=-0.15)); _plot(f, width='stretch')


# ───────────────────────── 2 자료검토 ─────────────────────────
elif page == "2 자료검토":
    st.title("2 자료검토 (이상치 확인·수정)")
    tab_wl, tab_rf, tab_done = st.tabs(["① 수위 검토", "② 강우 검토", "③ 검토 완료 · 1시간 자료 만들기"])
    with tab_wl:

        @st.cache_data(show_spinner="자료 읽는 중...")
        def base_series(code, mt): return I.load_series("WL", code)

        @st.cache_data
        def orig_series(code, mt): return I.load_series("WLraw", code)

        codes = sorted({c for k, c, _ in I.files() if k == "WL"})
        a, b = st.columns([3, 1])
        code = a.selectbox("수위관측소", codes, index=codes.index(C.target()) if C.target() in codes else 0, format_func=stn_name)
        mt = max(p.stat().st_mtime for k, c_, p in I.files() if c_ == code)
        base = base_series(code, mt)
        years = sorted(base.index.year.unique())
        yr = b.selectbox("연도", years, index=len(years) - 1)
        qf = QC_DIR / f"{code}_qc.csv"
        key = f"qc_{code}_{yr}"
        yb = base.loc[str(yr)]
        if key not in st.session_state:
            cur = yb.copy()
            if qf.exists():
                q = I.read_qc(qf); ix = cur.index.intersection(q.index)
                if len(ix): cur.loc[ix] = q.reindex(ix).to_numpy(dtype=float)
            st.session_state[key] = (cur, [])
        cur, log = st.session_state[key]
        with st.expander("이상치 탐지 기준 (기본값이면 그대로 두세요)"):
            fa, fb, fc = st.columns([1.2, 1, 2])
            spike = fa.number_input("급변 기준 (m/자료간격)", 0.05, 2.0, 0.3, 0.05,
                                    help="직전 값보다 이만큼 이상 변하면 이상치 후보. 곧바로 되돌아오면 '스파이크', 아니면 '급변(검토)'. 작게 하면 후보가 많아집니다")
            use_flat = fb.checkbox("값 고정도 찾기", False, help="같은 값이 오래 반복되는 구간(센서 멈춤 의심). 갈수기에는 정상일 수 있어 기본은 끔")
            flat_h = fc.slider("값 고정 기준 (시간 이상 같은 값)", 6, 72, 24, 6, disabled=not use_flat)
        step = I.interval_min(cur) or 60
        flags = qc.detect(cur, spike_m=spike, flat_n=max(2, int(flat_h * 60 / step)))
        if not use_flat: flags["flat"] = False; flags["any"] = flags[["spike", "jump", "range"]].any(axis=1)
        orig = orig_series(code, mt)
        k = st.columns(5)
        k[0].metric("자료 간격", f"{I.interval_min(cur)}분"); k[1].metric("스파이크", int(flags.spike.sum()))
        k[2].metric("급변(검토)", int(flags.jump.sum())); k[3].metric("값 고정", int(flags.flat.sum())); k[4].metric("결측", int(flags.missing.sum()))

        # 강우(위)·수위(아래) 한 그래프. 확대·이동은 브라우저에서 바로(드래그=확대, 더블클릭=원래대로), 수정 구간은 '구간 선택' 도구로.
        @st.cache_data(show_spinner="유역평균강우(10분) 계산 중...")
        def rain10(code_, stamp_): return I.basin_rain_10min(code_)
        vkey, skey, lkey, ckey = f"view_{key}", f"sel_{key}", f"last_{key}", f"cand_{key}"
        flagged = cur.index[flags["any"]]
        cands = []                                   # 이상치 후보를 1시간 이내끼리 묶음
        for t in flagged:
            if cands and t - cands[-1][1] <= pd.Timedelta("1h"): cands[-1][1] = t
            else: cands.append([t, t])
        rr = rain10(code, tuple((str(p_), p_.stat().st_mtime) for k_, c_, p_ in I.files() if k_ == "RF"))
        ry = rr.loc[str(yr)] if rr is not None else None
        # 홍수 구간(이동용 목록): 1시간 최고수위가 직전 48시간 최저보다 0.5 m 이상 오른 첨두(앞뒤 2일 안에서 최고점)
        hw = cur.resample("1h").max()
        rise = hw - hw.rolling(48, min_periods=1).min()
        n1, n2, n3 = st.columns([3, 2, 1]); rise_m = 0.5
        pk = hw[(rise >= rise_m) & (hw == hw.rolling(97, center=True, min_periods=1).max())]
        evs = []
        for t_, v_ in pk.items():
            if evs and t_ - evs[-1][0] < pd.Timedelta("2D"): continue
            evs.append((t_, float(v_), float(rise[t_])))
        opts = ["연도 전체"] + [f"{t_:%m-%d %H:%M} 첨두 {v_:.2f} m (+{r_:.2f} m 상승)" for t_, v_, r_ in evs]
        pick = n1.selectbox(f"홍수 구간으로 이동 ({len(evs)}건)", range(len(opts)), format_func=lambda i: opts[i], key=f"ev_{key}", help="직전 48시간 최저수위보다 0.5 m 이상 오른 첨두 목록입니다(이상치 탐지와는 별개, 이동용)")
        cname = ["이동 안 함"] + [f"{a_:%m-%d %H:%M}" + ("" if a_ == b_ else f" ~ {b_:%H:%M}") for a_, b_ in cands]
        cpick = n2.selectbox(f"이상치 후보 이동 ({len(cands)}건)", range(len(cname)), format_func=lambda i: cname[i], key=f"cd_{key}")
        if cpick:
            t0_, t1_ = cands[cpick - 1]; v0, v1 = t0_ - pd.Timedelta("1D"), t1_ + pd.Timedelta("1D")
            if st.session_state.get(ckey) != cpick: st.session_state[ckey] = cpick; st.session_state[skey] = (t0_, t1_)
        elif pick:
            t_ = evs[pick - 1][0]; v0, v1 = t_ - pd.Timedelta("2D"), t_ + pd.Timedelta("3D")
        else:
            v0, v1 = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31 23:59")
        selr = st.session_state.get(skey)
        if n3.button("선택 해제", disabled=not selr): st.session_state[skey] = None; st.rerun()
        up = [w_ for w_ in C.STATIONS.get(code, {}).get("wl", []) if any(k_ == "WL" and c_ == w_ for k_, c_, _ in I.files())]
        UPC = ["#d9822b", "#2a9d5c", "#8e44ad", "#c0392b"]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.2, 0.8], vertical_spacing=0.03)
        if ry is not None:
            r_ = ry.loc[v0:v1]
            fig.add_scattergl(x=r_.index, y=r_.values, name="유역평균강우(참고, mm/10분)", mode="lines", fill="tozeroy",
                              line=dict(color="#3b7dd8", width=1, shape="hv"), row=1, col=1)
        for i_, w_ in enumerate(up):
            u_ = base_series(w_, max(p_.stat().st_mtime for k_, c_, p_ in I.files() if c_ == w_)).loc[v0:v1]
            fig.add_scattergl(x=u_.index, y=u_.values, name=f"상류 {stn_name(w_)}", line=dict(color=UPC[i_ % 4], width=1), row=2, col=1)
        if orig is not None:
            o = orig.loc[v0:v1]; fig.add_scattergl(x=o.index, y=o.values, name="비교용(수위_비교용)", line=dict(color=ORANGE, width=1, dash="dot"), row=2, col=1)
        y_ = yb.loc[v0:v1]; c_ = cur.loc[v0:v1]; f_ = flags.loc[v0:v1]
        fig.add_scattergl(x=y_.index, y=y_.values, name="원자료(수정 전)", line=dict(color=GRAY, width=3), row=2, col=1)
        fig.add_scattergl(x=c_.index, y=c_.values, name=f"검토 결과(수정 반영) {stn_name(code)}", line=dict(color=BLUE, width=1.4), row=2, col=1)
        for col, color, nm in [("spike", RED, "스파이크"), ("jump", "purple", "급변(검토)"), ("flat", "brown", "값 고정")]:
            m = f_[col]
            if m.any(): fig.add_scattergl(x=c_.index[m], y=c_[m], mode="markers", name=nm, marker=dict(color=color, size=7), row=2, col=1)
        if selr: fig.add_vrect(x0=selr[0], x1=max(selr[1], selr[0] + pd.Timedelta("10min")), fillcolor="orange", opacity=0.25, line_width=0, row=2, col=1)
        _ch = ((c_ != y_) & ~(c_.isna() & y_.isna()))          # 수정된 시각 → 붉은 바탕
        if _ch.any():
            _g = (_ch != _ch.shift()).cumsum()[_ch]
            for _, _seg in list(_ch[_ch].groupby(_g))[:60]:
                fig.add_vrect(x0=_seg.index[0], x1=_seg.index[-1] + pd.Timedelta("10min"), fillcolor="red", opacity=0.12, line_width=0, row=2, col=1)
        fig.update_yaxes(title="강우(mm/10분)", autorange="reversed", row=1, col=1); fig.update_yaxes(title="수위 (m, 기준영점)", row=2, col=1)
        fig.update_xaxes(range=[v0, v1], row=2, col=1)
        fig.update_yaxes(fixedrange=True)
        fig.update_layout(height=560, dragmode="zoom", selectdirection="h", hovermode="x unified", legend=dict(orientation="h", y=1.06), margin=dict(t=60, b=10),
                          uirevision=f"{key}_{v0}_{v1}", title=f"{stn_name(code)} {yr}년")
        st.caption("**좌우로 드래그 = 그 구간 확대**(가로만), **더블클릭 = 원래대로**. 수정할 구간은 그래프 오른쪽 위 도구에서 **Box Select(네모 점선)** 를 누른 뒤 좌우로 드래그하세요. "
                   "회색 굵은 선은 원자료(수정 전), 파란 선은 검토 결과, **붉은 바탕은 수정된 구간**입니다(수정 안 한 구간은 두 선이 겹침).")
        ev = _plot(fig, width='stretch', on_select="rerun", selection_mode=("box",), key=f"fig_{key}_{v0}_{v1}")
        rr2 = _sel_range(ev)
        if rr2 and rr2 != st.session_state.get(lkey):
            st.session_state[lkey] = rr2; st.session_state[skey] = rr2; st.rerun()
        s0, s1 = (selr if selr else ("", ""))
        st.markdown("**선택 구간 수정**" + (f" — 주황색 구간 {s0:%Y-%m-%d %H:%M} ~ {s1:%Y-%m-%d %H:%M}" if selr else
                                           " — Box Select로 좌우 드래그하거나, 이상치 후보를 고르거나, 시작·끝 시각을 직접 입력하세요(Enter)"))
        a, b, c, d, e = st.columns([2, 2, 1.3, 1, 2])
        e0_t = a.text_input("시작", str(s0), key=f"e0_{key}_{s0}", placeholder="예: 2012-07-06 10:10")
        e1_t = b.text_input("끝", str(s1), key=f"e1_{key}_{s1}", placeholder="예: 2012-08-18 23:50")
        try: e0, e1 = pd.Timestamp(e0_t), pd.Timestamp(e1_t); ok_rng = e0 <= e1
        except Exception: e0 = e1 = None; ok_rng = False
        act = c.selectbox("처리", ["보간", "제거", "값 지정", "원자료로 복원"])
        val = d.number_input("값(m)", value=float(np.nanmedian(cur.loc[e0:e1])) if ok_rng and cur.loc[e0:e1].notna().any() else 0.0, disabled=act != "값 지정")
        note = e.text_input("판단 근거", "")
        x1, x2, x3 = st.columns(3)
        if x1.button("적용", type="primary", disabled=not ok_rng, help="시작·끝 시각이 정해지면 켜집니다"):
            if act == "원자료로 복원":
                s2 = cur.copy(); m = (s2.index >= e0) & (s2.index <= e1); s2[m] = yb[m]
                log.append(dict(시작=str(e0), 종료=str(e1), 처리=act, 건수=int(m.sum()), 비고=note))
            elif act == "값 지정":
                s2 = cur.copy(); m = (s2.index >= e0) & (s2.index <= e1); s2[m] = val
                log.append(dict(시작=str(e0), 종료=str(e1), 처리=f"값 지정({val:g})", 건수=int(m.sum()), 비고=note))
            else:
                s2 = qc.apply_edit(cur, e0, e1, act, log, note)
            st.session_state[key] = (s2, log); st.session_state[skey] = (e0, e1)
            st.session_state[f"msg_{key}"] = f"{act} 적용: {log[-1]['건수']:,}개 시각 ({e0:%Y-%m-%d %H:%M} ~ {e1:%Y-%m-%d %H:%M}). 붉은 바탕이 수정된 구간이고, 회색 선이 원래 값입니다. 아직 저장 전입니다."
            st.rerun()
        if st.session_state.get(f"msg_{key}"): st.success(st.session_state.pop(f"msg_{key}"))
        if x2.button("이 연도 수정 취소"):
            del st.session_state[key]; st.rerun()
        if x3.button("수정본 저장"):
            diff = cur[(cur != yb) & ~(cur.isna() & yb.isna())]
            old = I.read_qc(qf) if qf.exists() else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            old = old[pd.DatetimeIndex(old.index).year != yr]
            pd.concat([old, diff]).sort_index().rename("WL").to_frame().to_csv(qf)
            if log:
                lf = QC_DIR / f"{code}_log.csv"; lg = pd.DataFrame(log).assign(관측소=code, 저장시각=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}")
                lg.to_csv(lf, mode="a", header=not lf.exists(), index=False, encoding="utf-8-sig")
            st.session_state[key] = (cur, []); D.reset()
            st.success(f"저장: 수정값 {len(diff):,}개 → `{qf.name}`. ③ 탭에서 '검토 완료 · 1시간 자료 만들기'를 누르면 학습자료에 반영됩니다.")
        if log:
            st.subheader("이번 수정 이력(저장 전)"); st.dataframe(pd.DataFrame(log), width='stretch')

        lf = QC_DIR / f"{code}_log.csv"
        if lf.exists():
            with st.expander("저장된 수정 이력 전체"):
                st.dataframe(pd.read_csv(lf), width='stretch')
                st.download_button("수정 이력 CSV", lf.read_bytes(), lf.name)

    with tab_rf:
        st.caption("강우관측소를 하나씩 골라 **강수량(10분)** 을 검토·수정합니다. 수정한 강수량으로 아래에서 유역평균강우를 계산합니다.")
        have_rf = sorted({c_ for k_, c_, _ in I.files() if k_ == "RF"})
        r2, r3 = st.columns([3, 1])
        if not have_rf:
            st.warning("input/강우 폴더에 강우 파일이 없습니다.")
        else:
            _tg_rf = list(C.THIESSEN_ALL.get(C.target(), {})) or C.STATIONS.get(C.target(), {}).get("rf", [])
            g = r2.selectbox("강우관측소", have_rf, index=have_rf.index(_tg_rf[0]) if _tg_rf and _tg_rf[0] in have_rf else 0,
                             format_func=stn_name, key="rf_g")
            # 이상치 판단용 주변 관측소(그래프에는 표시하지 않음): 같은 티센 묶음 → 없으면 같은 지점정보 강우관측소 묶음
            nb = next((list(w) for w in C.THIESSEN_ALL.values() if g in w), None) or \
                next((v["rf"] for v in C.STATIONS.values() if g in v["rf"]), [g])
            grp = [g] + [x for x in nb if x != g and x in have_rf]
            gst = C.target()

            @st.cache_data(show_spinner="강수량 자료 읽는 중...")
            def rf_group(codes_, stamp_, qc_):
                return pd.DataFrame({c_: I.load_series("RF", c_, qc=qc_) for c_ in codes_}).sort_index()
            rfs = tuple((str(p_), p_.stat().st_mtime) for k_, c_, p_ in I.files() if k_ == "RF" and c_ in grp)
            rstamp = rfs + tuple((c_, I.rf_qc_file(c_).stat().st_mtime) for c_ in grp if I.rf_qc_file(c_).exists())
            R10 = rf_group(tuple(grp), rstamp, True)          # 수정 반영
            R0 = rf_group(tuple(grp), rfs, False)[g]          # 원자료(이 관측소)
            ryears = sorted(R10[g].dropna().index.year.unique()) or sorted(R0.dropna().index.year.unique())
            ryr = r3.selectbox("연도", ryears, index=len(ryears) - 1, key="rf_yr")
            with st.expander("이상치 탐지 기준 (기본값이면 그대로 두세요)"):
                q1, q2, q3, q4 = st.columns(4)
                over = q1.number_input("과대값 기준 (mm/10분)", 5.0, 100.0, 30.0, 1.0, key="rf_over")
                iso_mm = q2.number_input("단독 큰비: 내 강우 ≥ (mm/h)", 1.0, 100.0, 10.0, 1.0, key="rf_iso")
                iso_o = q3.number_input("…주변 모두 < (mm/h)", 0.0, 20.0, 1.0, 0.5, key="rf_isoo")
                stuck_o = q4.number_input("혼자 0: 주변 모두 ≥ (mm/h)", 1.0, 100.0, 5.0, 1.0, key="rf_stuck")
            Ry = R10.loc[str(ryr)]
            rc = qc.rain_detect(Ry, g, over, iso_mm, iso_o, stuck_o)
            ch_all = (R10[g] != R0) & ~(R10[g].isna() & R0.isna())
            kk = st.columns(4)
            kk[0].metric("과대값", sum(1 for x in rc if x[1] == "과대값")); kk[1].metric("단독 큰비", sum(1 for x in rc if x[1] == "단독 큰비"))
            kk[2].metric("혼자 0", sum(1 for x in rc if x[1] == "혼자 0")); kk[3].metric("수정된 시각(이 관측소)", f"{int(ch_all.sum()):,}")
            rlab = ["이동 안 함"] + [f"{t_:%m-%d %H:%M} · {ty} · 내 값 {v_:.1f} · {d_}" for t_, ty, v_, d_ in rc]
            rp = st.selectbox(f"강우 이상치 후보 이동 ({len(rc)}건)", range(len(rlab)), format_func=lambda i: rlab[i] if i < len(rlab) else "", key=f"rfc_{g}_{ryr}")
            rsk = f"rfsel_{g}_{ryr}"; rlk = f"rflast_{g}_{ryr}"
            if rp and rp <= len(rc):
                tc_ = rc[rp - 1][0]; w0, w1 = tc_ - pd.Timedelta("1D"), tc_ + pd.Timedelta("1D")
                if st.session_state.get(f"rfcp_{g}_{ryr}") != rp:
                    st.session_state[f"rfcp_{g}_{ryr}"] = rp; st.session_state[rsk] = (tc_ - pd.Timedelta("50min"), tc_)
            else:
                w0, w1 = pd.Timestamp(f"{ryr}-01-01"), pd.Timestamp(f"{ryr}-12-31 23:59")
            rsel = st.session_state.get(rsk)
            rf_fig = go.Figure()
            o_ = R0.loc[w0:w1]; e_ = R10[g].loc[w0:w1]
            rf_fig.add_scattergl(x=o_.index, y=o_.values, name="원자료(수정 전)", mode="lines", line=dict(color=GRAY, width=3, shape="hv"))
            rf_fig.add_scattergl(x=e_.index, y=e_.values, name=f"검토 결과 {stn_name(g)}", mode="lines", line=dict(color=BLUE, width=1.6, shape="hv"))
            if rsel: rf_fig.add_vrect(x0=rsel[0], x1=max(rsel[1], rsel[0] + pd.Timedelta("10min")), fillcolor="orange", opacity=0.25, line_width=0)
            chv = ch_all.loc[w0:w1]
            if chv.any():
                _g2 = (chv != chv.shift()).cumsum()[chv]
                for _, _seg in list(chv[chv].groupby(_g2))[:60]:
                    rf_fig.add_vrect(x0=_seg.index[0], x1=_seg.index[-1] + pd.Timedelta("10min"), fillcolor="red", opacity=0.12, line_width=0)
            rf_fig.update_yaxes(title="강수량 (mm/10분)", fixedrange=True)
            rf_fig.update_xaxes(range=[w0, w1])
            rf_fig.update_layout(height=420, dragmode="zoom", selectdirection="h", hovermode="x unified", legend=dict(orientation="h", y=1.1),
                                 margin=dict(t=70, b=10), uirevision=f"rf_{g}_{ryr}_{w0}", title=f"{stn_name(g)} {ryr}년 강수량")
            st.caption("**좌우로 드래그 = 그 구간 확대**(가로만), **더블클릭 = 원래대로**. 수정할 구간은 그래프 오른쪽 위 도구에서 **Box Select(네모 점선)** 를 누른 뒤 좌우로 드래그하세요. "
                       "회색 굵은 선은 원자료, 파란 선은 검토 결과, 붉은 바탕은 수정된 구간입니다.")
            rev = _plot(rf_fig, width='stretch', on_select="rerun", selection_mode=("box",), key=f"rffig_{g}_{ryr}_{w0}")
            rr_ = _sel_range(rev)
            if rr_ and rr_ != st.session_state.get(rlk):
                st.session_state[rlk] = rr_; st.session_state[rsk] = rr_; st.rerun()
            d0_, d1_ = rsel if rsel else ("", "")
            st.markdown("**선택 구간 수정**" + (f" — 주황색 구간 {d0_:%Y-%m-%d %H:%M} ~ {d1_:%Y-%m-%d %H:%M}" if rsel else " — Box Select로 좌우 드래그하거나, 후보를 고르거나, 시각을 직접 입력하세요(Enter)"))
            a_, b_, c_, v_c, d_ = st.columns([2, 2, 1.6, 1, 2.4])
            ra_t = a_.text_input("시작", str(d0_), key=f"rfa_{g}_{d0_}", placeholder="예: 2023-07-26 17:00")
            rb_t = b_.text_input("끝", str(d1_), key=f"rfb_{g}_{d1_}", placeholder="예: 2023-07-27 00:00")
            try: ra, rb = pd.Timestamp(ra_t), pd.Timestamp(rb_t); rok = ra <= rb
            except Exception: ra = rb = None; rok = False
            ract = c_.selectbox("처리", ["결측 처리", "0으로", "주변 관측소 평균으로", "값 지정", "원자료로 복원"], key="rf_act",
                                help="결측 처리: 유역평균에서 빼고 남은 관측소 면적으로 다시 평균 / 주변 관측소 평균: 같은 티센 묶음 다른 관측소의 같은 시각 평균값으로 대체")
            rval = v_c.number_input("값(mm/10분)", 0.0, 100.0, 0.0, 0.1, key="rf_val", disabled=ract != "값 지정")
            rnote = d_.text_input("판단 근거", "", key="rf_note", placeholder="예: 주변 관측소 모두 무강우, 수위 반응 없음")
            if st.button("적용·저장", type="primary", key="rf_apply", disabled=not rok, help="시작·끝 시각이 정해지면 켜집니다"):
                ix = R0.loc[ra:rb].index
                if ract == "원자료로 복원":
                    I.rf_qc_save(g, None, drop_index=ix)
                else:
                    if ract == "결측 처리": ed = pd.Series(np.nan, index=ix)
                    elif ract == "0으로": ed = pd.Series(0.0, index=ix)
                    elif ract == "값 지정": ed = pd.Series(float(rval), index=ix)
                    else:
                        if len(grp) < 2: st.error("주변 강우관측소가 없어 평균으로 바꿀 수 없습니다."); st.stop()
                        ed = R10[[c_ for c_ in grp if c_ != g]].loc[ra:rb].mean(axis=1).round(2)
                    I.rf_qc_save(g, ed)
                lf_ = I.rf_log_file(g)
                pd.DataFrame([dict(관측소=g, 시작=str(ra), 끝=str(rb), 처리=ract, 건수=len(ix), 수정전_합계=round(float(R0.loc[ra:rb].sum()), 1),
                                   비고=rnote, 저장시각=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}")]).to_csv(
                    lf_, mode="a", header=not lf_.exists(), index=False, encoding="utf-8-sig")
                st.session_state[rsk] = (ra, rb); D.reset(); st.cache_data.clear()
                st.session_state["rf_msg"] = f"{ract} 저장: {len(ix):,}개 시각 ({ra:%Y-%m-%d %H:%M} ~ {rb:%Y-%m-%d %H:%M}) → `results/qc/{g}_rfqc.csv`"
                st.rerun()
            if st.session_state.get("rf_msg"): st.success(st.session_state.pop("rf_msg"))
            lf_ = I.rf_log_file(g)
            if lf_.exists():
                with st.expander(f"{stn_name(g)} 강수량 수정 이력"): st.dataframe(pd.read_csv(lf_, encoding="utf-8-sig"), hide_index=True, width='stretch')

        st.divider()
        st.subheader("유역평균강우 (수정된 강수량으로 티센 가중평균)")
        bk = C.target()
        ok_b, need_b, w_b = I.basin_rain_check(bk)
        st.caption(f"대상 지점 {stn_name(bk)} 유역 · 위에서 수정한 강수량으로 계산합니다. 관측소가 결측인 시각은 남은 관측소 면적으로 다시 나눕니다. "
                   "③ 탭의 1시간 자료 만들기 때도 같은 방법으로 계산되어 HMS·AI 입력에 쓰입니다.")
        if w_b:
            tot = sum(w_b.values()); have_b = {c for k, c, _ in I.files() if k == "RF"}
            with st.expander(f"티센 가중치 (지배면적 합계 {tot:.2f} km²)"):
                st.dataframe(pd.DataFrame([dict(강우관측소=stn_name(g_), 지배면적_km2=a_, 가중치=f"{a_ / tot * 100:.1f}%",
                                                강우파일=("있음" if g_ in have_b else "없음"),
                                                결측처리연도=(_zero_years(g_, _rf_stamp(g_)) if g_ in have_b else "-"))
                                           for g_, a_ in w_b.items()]), hide_index=True, width='stretch')
                st.caption("결측처리연도: 연 강우 합계가 0인 해는 관측소 미운영으로 보고 결측 처리")
        if need_b:
            st.warning("**필요한 자료**\n\n" + "\n".join(f"- {m}" for m in need_b))
        brf = C.RESULTS / f"유역평균강우_{bk}.csv"
        if st.button("유역평균강우 계산·저장", disabled=not ok_b, key="br_btn2"):
            try:
                out = I.basin_rain_calc(bk, log=log_box())
                out.to_csv(brf, encoding="utf-8-sig")
                st.success(f"저장: results/{brf.name} · {out.index.min():%Y-%m-%d} ~ {out.index.max():%Y-%m-%d}")
            except Exception as e:
                st.error(f"실패: {e}")
        if brf.exists():
            bdf = pd.read_csv(brf, index_col=0, parse_dates=True)
            byrs = sorted(bdf.index.year.unique())
            bc1, bc2 = st.columns([1, 4])
            byr = bc1.selectbox("연도", byrs, index=byrs.index(ryr) if have_rf and ryr in byrs else len(byrs) - 1, key="br_yr")
            bv = bdf.loc[str(byr), "유역평균강우_mm"]
            bc2.caption(f"{byr}년 합계 {bv.sum():,.0f} mm · 최대 {bv.max():.1f} mm/h ({bv.idxmax():%m-%d %H:%M}) · 저장 파일 {brf.name}")
            bfig = go.Figure(go.Bar(x=bv.index, y=bv.values, marker_color="#3b7dd8", name="유역평균강우"))
            bfig.update_yaxes(title="유역평균강우 (mm/h)", fixedrange=True)
            bfig.update_layout(height=300, margin=dict(t=10, b=10), dragmode="zoom", bargap=0)  # 위아래 고정, 좌우 드래그 확대
            _plot(bfig, width='stretch')
            st.download_button(f"{brf.name} 내려받기", brf.read_bytes(), brf.name, mime="text/csv")


    with tab_done:
        st.caption("수위 검토·강우 검토에서 저장한 수정 내역입니다.")
        _rows = []
        for f_ in sorted(QC_DIR.glob("*_qc.csv")):
            _q = I.read_qc(f_)
            if len(_q): _rows.append(dict(구분="수위", 관측소=stn_name(f_.stem[:-3]), 내용=f"수정값 {len(_q):,}개"))
        for f_ in sorted(QC_DIR.glob("*_rfqc.csv")):
            _q = I.read_qc(f_)
            if len(_q): _rows.append(dict(구분="강우", 관측소=stn_name(f_.stem[:-5]), 내용=f"수정 {len(_q):,}개 시각(결측 {int(_q.isna().sum()):,})"))
        st.dataframe(pd.DataFrame(_rows) if _rows else pd.DataFrame([dict(구분="-", 관측소="-", 내용="저장된 수정 없음(원자료 그대로 사용)")]),
                     hide_index=True, width='stretch')
        st.caption("수위·강우 검토를 마쳤으면 누르세요. input 원자료에 저장한 수정본을 덮어쓴 뒤 기준영점 변환, 1시간 자료(수위·유량 정시값, 강우 1시간 합), "
                   "유역평균강우를 만들어 3번 이후 단계에서 씁니다(약 40초). 나중에 수정을 더 저장하면 다시 눌러야 합니다.")
        stale2 = I.is_stale()
        st.info("수정본이나 입력자료가 바뀌어 1시간 자료를 다시 만들어야 합니다." if stale2 else "1시간 자료가 최신입니다(현재 수정본 반영됨).")
        if st.button("검토 완료 · 1시간 자료 만들기", type="primary"):
            I.build_hourly(log=log_box()); reload_all()
            (C.RESULTS / "data_ok.json").write_text(json.dumps(dict(time=str(pd.Timestamp.now()))), encoding="utf-8"); st.success("완료 · 다음 단계: 3 HMS 연결·보정")


# ───────────────────────── 3 HMS 연결·보정 ─────────────────────────
elif page == "3 HMS 연결·보정":
    from core import hms
    st.title("3 HEC-HMS 연결·보정")
    st.caption(f"HMS 연계 지점: **{stn_name(C.target())}** — 아래 ② 유역·HMS 매개변수에서 지점을 바꿀 수 있습니다.")
    p_ = R.current_params(); cc = st.columns(4)
    _has_par = bool(C.basin_of().get("CN_AMC3")) or (C.RESULTS / "params.json").exists()
    cc[0].metric("유역면적", f"{C.area_km2():g} km²" if C.area_km2() else "미입력"); cc[1].metric("CN (AMC-II)", p_["CN"] if _has_par else "미입력")
    cc[2].metric("도달시간 Tc", f"{p_['Tc']} hr" if _has_par else "미입력"); cc[3].metric("저류상수 R", f"{p_['R']} hr" if _has_par else "미입력")
    st.caption(f"현재 적용 매개변수: {p_.get('source', '') if _has_par else '없음 — ②에서 이 지점의 하천기본계획 값을 입력하세요'} "
               "(초기값은 ②에서 입력, ⑤ 보정을 하면 보정값이 우선 적용)")
    s = I.settings(); hs = s.setdefault("hms", {})
    info = hms.inspect()
    ok_exe = hms.exe_path() is not None; ok_prj = not info["problems"]
    tested = (C.RESULTS / "hms_test.json").exists(); calibrated = (C.RESULTS / "params.json").exists()
    bs = s.setdefault("basins", {}).setdefault(str(C.target()), {}); ok_par = bool(bs.get("CN_AMC3") and bs.get("Tc_hr") and bs.get("R_hr"))
    st.markdown(" → ".join(f"{'✅' if ok else '⬜'} {n}" for n, ok in
                            [("① HMS 설치 경로", ok_exe), ("② 유역·매개변수", ok_par), ("③ 프로젝트", ok_prj), ("④ 연결 테스트", tested), ("⑤ 보정", calibrated)]))

    with st.expander("① HEC-HMS 설치 경로", expanded=not ok_exe):
        found = hms.find_installed()
        if found: st.caption("이 PC에서 찾은 HEC-HMS: " + ", ".join(found))
        exe = st.text_input("HEC-HMS.cmd 경로", hs.get("exe", C.hms_exe()))
        st.caption("HEC-HMS 4.x를 설치하면 보통 `C:\\Program Files\\HEC\\HEC-HMS\\<버전>\\HEC-HMS.cmd`에 있습니다.")

    with st.expander("② 유역·HMS 매개변수 (초기값)", expanded=True):
        st.caption("HMS 모형의 유역 매개변수 초기값입니다. 값은 `input\\유역매개변수.csv`에서 읽고, 여기서 저장하면 그 파일에 기록됩니다"
                   "(0 기본 설정 → 설정표에서도 편집 가능). 다른 유역에 쓸 때는 그 유역 하천기본계획 홍수량 산정 장의 값을 넣으세요. "
                   "③에서 새 프로젝트를 만들 때 이 값이 들어가고, ⑤ 보정을 하면 보정값이 우선 적용됩니다.")
        _codes3 = list(C.STATIONS)
        sel3 = st.selectbox("지점 (이 매개변수가 적용되는 수위관측소·유역)", _codes3,
                            index=_codes3.index(C.target()) if C.target() in _codes3 else 0, format_func=stn_name, key="hms_tg")
        if sel3 != C.target():
            st.info(f"{stn_name(sel3)}로 바꾸면 0 기본 설정의 대상 지점도 함께 바뀝니다. 지금 지점({stn_name(C.target())})의 보정·시나리오·모델 결과는 "
                    "`results/보관_<지점코드>`로 옮겨지고, 다시 돌아오면 불러옵니다. 유역 매개변수와 HMS 프로젝트 연결은 지점별로 따로 저장됩니다.")
            if st.button(f"{stn_name(sel3)}로 전환", type="primary", key="hms_switch"):
                s3 = I.settings(); s3["target"] = sel3; I.save_settings(s3); reload_all()
                for _m in W.sync(): st.toast(_m)
                reload_all(); st.rerun()
        else:
            th_sum = sum(C.THIESSEN_ALL.get(C.target(), {}).values())
            with st.form("basin_form"):
                a, b_, c, d, e = st.columns(5)
                area = a.number_input("유역면적 (km²)", 0.0, 100000.0, float(bs.get("area_km2") or th_sum or 0.0), 0.01,
                                      help=f"티센계수 표 지배면적 합계: {th_sum:.2f} km²")
                cn3 = b_.number_input("CN (AMC-III)", 30.0, 100.0, float(bs.get("CN_AMC3", 75.0)), 0.1, help="하천기본계획 값(AMC-III). 웹앱에서 AMC-II로 환산하여 사용합니다")
                tc = c.number_input("도달시간 Tc (hr)", 0.1, 100.0, float(bs.get("Tc_hr", 3.0)), 0.01)
                rr = d.number_input("저류상수 R (hr)", 0.1, 200.0, float(bs.get("R_hr", 5.0)), 0.01)
                rec = e.number_input("감수상수", 0.1, 1.0, float(bs.get("recession", 0.85)), 0.01, help="HEC-HMS 기저유출(Recession) 값. 하천기본계획 값이 아닌 일반 초기값")
                src = st.text_input("매개변수 출처", bs.get("source", ""), placeholder="예: 2025 ○○천 하천기본계획(변경) ○○ 지점")
                st.caption(f"CN(AMC-II) 환산값: {R.cn3_to_cn2(cn3):.1f}")
                if st.form_submit_button("매개변수 저장", type="primary"):
                    bs.update(area_km2=area, CN_AMC3=cn3, Tc_hr=tc, R_hr=rr, recession=rec, source=src)
                    try: I.save_settings(s)
                    except Exception as e_: st.error(f"저장 실패: {e_}"); st.stop()
                    reload_all(); st.success("저장했습니다(input\\유역매개변수.csv).")
                    try:
                        if hs.get("auto") and ok_prj:
                            hms.set_area(area); st.caption("연결된 HMS 프로젝트의 유역면적도 바꿨습니다(CN·Tc·R은 계산할 때마다 자동 반영).")
                    except Exception: pass
                    st.rerun()

    with st.expander("③ HMS 프로젝트 만들기·연결", expanded=not ok_prj):
        mode = st.radio("방법", ["새로 만들기 (단일 유역)", "기존 프로젝트 연결"], horizontal=True,
                        index=1 if hs.get("project_dir") and not hs.get("auto") else 0)
        if mode.startswith("새로"):
            b0 = bs; tg = C.target()
            st.caption("②의 유역면적·CN·Tc·R로 HEC-HMS 프로젝트(소유역 1개 + 출구 1개, SCS CN · Clark · Recession, "
                       "강우 게이지 1개)를 만들고 바로 연결합니다. 소유역이 여러 개이거나 하도·댐이 있는 유역은 GUI로 만든 뒤 '기존 프로젝트 연결'을 쓰세요.")
            a, b = st.columns([3, 1])
            _def_dir = f"D:\\HMS_{tg}" if os.name == "nt" else f"/tmp/HMS_{tg}"
            _prev = hs.get("new_dir") or ""
            new_dir = a.text_input("저장할 폴더 (영문 경로, 예: D:\\HMS_지점코드)", _prev if _prev and not hms.path_problem(_prev) else _def_dir)
            _pp = hms.path_problem(new_dir)
            if _pp: st.error(_pp)
            new_name = b.text_input("프로젝트 이름(영문)", f"HMS_{tg}")
            cn2 = R.cn3_to_cn2(float(b0.get("CN_AMC3", 75)))
            st.dataframe(pd.DataFrame([{"지점": stn_name(tg), "유역면적(km²)": C.area_km2(), "CN(AMC-II)": round(cn2, 1),
                                        "Tc(hr)": b0.get("Tc_hr"), "R(hr)": b0.get("R_hr"), "감수상수": b0.get("recession", 0.85)}]),
                         hide_index=True, width='stretch')
            ow = st.checkbox("같은 폴더에 프로젝트가 있으면 덮어쓰기")
            if st.button("HMS 프로젝트 만들기", type="primary", disabled=bool(_pp)):
                try:
                    r_ = hms.create_project(new_dir, new_name, C.area_km2(), cn2, b0.get("Tc_hr", 3.0), b0.get("R_hr", 5.0),
                                            b0.get("recession", 0.85), overwrite=ow)
                    hs.update(exe=exe, project_dir=r_["dir"], new_dir=new_dir, auto=True,
                              run=r_["run"], subbasin=r_["subbasin"], sink=r_["sink"], gage=r_["gage"])
                    hs.setdefault("by_target", {})[tg] = dict(project_dir=r_["dir"], run=r_["run"], subbasin=r_["subbasin"],
                                                               sink=r_["sink"], gage=r_["gage"], auto=True)
                    I.save_settings(s); reload_all()
                    (C.RESULTS / "hms_test.json").unlink(missing_ok=True)
                    st.success(f"만들었습니다: {r_['dir']} — " + ", ".join(r_["files"]))
                    st.info("다음: 아래 ④ 연결 테스트를 실행하세요. HEC-HMS GUI에서 이 폴더의 .hms 파일을 열어 만들어진 모형을 확인할 수도 있습니다.")
                except Exception as e:
                    st.error(f"실패: {e}")
        prj = st.text_input("프로젝트 폴더 (*.hms 파일이 있는 폴더)", hs.get("project_dir", ""), disabled=mode.startswith("새로"))
        info2 = hms.inspect(prj) if prj else info
        if info2["problems"]:
            for pb in info2["problems"]: st.error(pb)
        else:
            a, b, c, d = st.columns(4)
            run = a.selectbox("Simulation Run", info2["runs"], index=max(0, info2["runs"].index(info2["run"])) if info2["run"] in info2["runs"] else 0)
            sb = b.selectbox("소유역(Subbasin)", info2.get("subbasins", []))
            sk = c.selectbox("출구(Sink)", info2.get("sinks", []))
            gg = d.selectbox("강우 게이지", info2["gages"])
            st.caption(f"프로젝트 `{info2['project']}` · Basin `{info2.get('basin')}` · Met `{info2.get('met')}` · Control `{info2.get('control')}` · 결과 DSS `{info2.get('dss_out')}`")
            if len(info2.get("subbasins", [])) > 1:
                st.warning("소유역이 여러 개입니다. 현재 웹앱은 선택한 소유역 1개의 매개변수만 바꿉니다(다유역 보정은 추후 보완).")
        with st.popover("HMS 프로젝트를 GUI로 만드는 방법"):
            st.markdown("""
1. HEC-HMS에서 **File → New**로 프로젝트 생성(단위 Metric)
2. **Components → Basin Model Manager**로 Basin 생성 → Subbasin 1개 + Sink 1개, Subbasin의 Downstream을 Sink로
3. Subbasin 방법: Loss **SCS Curve Number**, Transform **Clark Unit Hydrograph**, Baseflow **Recession**, 면적 입력
4. **Time-Series Data → Precipitation Gages**에서 게이지 생성(**Manual Entry**, 1시간)
5. **Meteorologic Model**: Precipitation **Specified Average**, Subbasin에 위 게이지 지정
6. **Control Specifications** 1개, **Simulation Run** 1개 생성 후 저장
7. 이 화면에서 프로젝트 폴더만 지정하면 나머지는 웹앱이 처리합니다(강우 입력·매개변수·기간·실행·결과 읽기)
""")
        if st.button("설정 저장", type="primary"):
            hs.update(exe=exe, project_dir=prj)
            if prj and not info2["problems"]: hs.update(run=run, subbasin=sb, sink=sk, gage=gg)
            hs["auto"] = False
            if prj and not info2["problems"]:
                hs.setdefault("by_target", {})[C.target()] = dict(project_dir=prj, run=run, subbasin=sb, sink=sk, gage=gg, auto=False)
            I.save_settings(s); reload_all(); st.rerun()
        if ok_prj:
            try:
                _kr = {"Area": "유역면적(km²)", "LossRate": "손실 방법", "Curve Number": "CN(AMC-II)", "Transform": "변환 방법",
                       "Time of Concentration": "도달시간 Tc(hr)", "Storage Coefficient": "저류상수 R(hr)",
                       "Baseflow": "기저유출 방법", "Recession Factor": "감수상수"}
                st.markdown("**연결된 HMS 프로젝트 파일에 지금 들어 있는 값**")
                st.dataframe(pd.DataFrame([hms.get_params()]).rename(columns=_kr), hide_index=True, width='stretch')
                st.caption("HEC-HMS Basin 파일에서 읽은 값입니다(SCS=SCS 유출곡선지수, Clark=Clark 단위도, Recession=감수 기저유출). "
                           "확인용이며, 계산할 때마다 웹앱이 현재 적용 매개변수(보정 전 ②의 초기값, 보정 후 보정값)로 덮어씁니다.")
            except Exception as e: st.caption(f"매개변수 읽기 실패: {e}")

    with st.expander("④ 연결 테스트", expanded=ok_prj and not tested):
        st.caption("10시간 동안 시간당 10 mm 강우를 넣어 HMS를 한 번 계산합니다(수십 초).")
        if st.button("연결 테스트 실행", disabled=not (ok_exe and ok_prj)):
            try:
                with st.spinner("HEC-HMS 계산 중..."): q, lg = hms.test_run()
                (C.RESULTS / "hms_test.json").write_text(json.dumps(dict(peak=float(q.max()), time=str(pd.Timestamp.now()))), encoding="utf-8")
                st.success(f"성공: 첨두유량 {q.max():.1f} m³/s")
                _line(q)
                with st.expander("실행 로그"): st.code(lg[-3000:])
            except Exception as e:
                st.error(f"실패: {e}")

    with st.expander("⑤ 보정 (관측 호우사상)", expanded=tested):
        sg1, sg2 = st.columns([1, 4])
        if sg1.button("사상 자동 추천", help="대상 지점 관측 유량에서 큰 홍수를 찾아 보정·검증 사상을 제안합니다"):
            try: st.session_state["ev_suggest"] = R.suggest_events(excludes=T.load_cfg().get("excludes"))
            except Exception as e: st.error(f"추천 실패: {e}")
        sg2.caption("관측 유량 첨두가 큰 홍수 순으로 찾습니다. 가장 큰 홍수는 검증(최대), AI 학습 제외 구간과 겹치는 홍수는 검증, "
                    "나머지 큰 홍수 중 연도가 다른 3개는 보정으로 제안합니다(기간: 첨두 2일 전 ~ 2.5일 후).")
        if st.session_state.get("ev_suggest"):
            _sg = st.session_state["ev_suggest"]
            st.dataframe(pd.DataFrame(_sg).T.rename_axis("사상").reset_index(), hide_index=True, width='stretch')
            b1_, b2_, _ = st.columns([1.3, 1, 4])
            if b1_.button("이 추천으로 바꾸기", type="primary"):
                s["events"] = {k_: [v_["시작"], v_["끝"], v_["구분"]] for k_, v_ in _sg.items()}; I.save_settings(s); reload_all()
                st.session_state.pop("ev_suggest", None); st.session_state["ev_reset"] = True; st.rerun()
            if b2_.button("추천 닫기"):
                st.session_state.pop("ev_suggest", None); st.rerun()
        st.caption("칸을 고치면 바로 저장됩니다. 🗑을 누르면 그 사상이 지워지고, 맨 아래 줄에 입력하고 ➕를 누르면 추가됩니다. 시각은 2018-08-26 00:00 형식.")
        _opts = ["보정", "검증", "검증(최대)"]; _w = [2, 3, 3, 2, 0.6]
        if st.session_state.pop("ev_reset", False):     # 저장 직후: 입력칸 초기화(추가 줄은 빈칸으로)
            for k_ in [x for x in list(st.session_state) if str(x).startswith(("evn_", "ev0_", "ev1_", "evg_"))]: del st.session_state[k_]
            for k_ in ("evn_new", "ev0_new", "ev1_new"): st.session_state[k_] = ""
            st.session_state["evg_new"] = "보정"
        _cur_ev = {k: [str(v[0]), str(v[1]), v[2]] for k, v in C.EVENTS.items()}
        hh = st.columns(_w)
        for col_, t_ in zip(hh, ["**사상**", "**시작**", "**끝**", "**구분**", ""]): col_.markdown(t_)
        _rows, _del_k = [], None
        for k_, v_ in _cur_ev.items():
            c_ = st.columns(_w, vertical_alignment="center")
            nm_ = c_[0].text_input("사상", k_, key=f"evn_{k_}", label_visibility="collapsed")
            t0_ = c_[1].text_input("시작", v_[0], key=f"ev0_{k_}", label_visibility="collapsed")
            t1_ = c_[2].text_input("끝", v_[1], key=f"ev1_{k_}", label_visibility="collapsed")
            g_ = c_[3].selectbox("구분", _opts, index=_opts.index(v_[2]) if v_[2] in _opts else 0, key=f"evg_{k_}", label_visibility="collapsed")
            if c_[4].button("🗑", key=f"evx_{k_}", help=f"{k_} 삭제"): _del_k = k_
            _rows.append((k_, nm_.strip(), t0_.strip(), t1_.strip(), g_))
        c_ = st.columns(_w, vertical_alignment="center")
        an = c_[0].text_input("새 사상", "", key="evn_new", placeholder="새 사상 이름", label_visibility="collapsed")
        a0 = c_[1].text_input("새 시작", "", key="ev0_new", placeholder="시작", label_visibility="collapsed")
        a1 = c_[2].text_input("새 끝", "", key="ev1_new", placeholder="끝", label_visibility="collapsed")
        ag = c_[3].selectbox("새 구분", _opts, key="evg_new", label_visibility="collapsed")
        _add = c_[4].button("➕", key="evx_new", help="사상 추가", disabled=not (an.strip() and a0.strip() and a1.strip()))
        _new_ev = {nm: [t0, t1, g] for ok, nm, t0, t1, g in _rows if ok != _del_k and nm and t0 and t1}
        if _del_k is not None or _add or _new_ev != _cur_ev:      # 삭제·추가·수정 바로 저장
            if _add:
                if an.strip() in _new_ev: st.error(f"'{an.strip()}' 이름의 사상이 이미 있습니다. 다른 이름을 쓰세요."); st.stop()
                try: pd.Timestamp(a0); pd.Timestamp(a1); _new_ev[an.strip()] = [a0.strip(), a1.strip(), ag]
                except Exception: st.error("시작·끝 시각 형식을 확인하세요(예: 2018-09-03 00:00)."); st.stop()
            s["events"] = _new_ev; I.save_settings(s); reload_all()
            st.session_state["ev_reset"] = True
            st.rerun()
        a, b, c = st.columns(3)
        cn_lo, cn_hi = a.slider("CN 탐색 범위", 30, 98, (50, 90)); cn_st = a.number_input("CN 간격", 0.5, 10.0, 2.5, 0.5)
        tcf = b.multiselect("Tc 배수", [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0], [0.5, 0.75, 1.0])
        rf = c.multiselect("R 배수", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], [0.25, 0.5, 0.75, 1.0, 1.5])
        adj_mode = st.checkbox("사상별 강우 보정계수 함께 추정 (첨두 맞춤 후 수문곡선 모양으로 보정)", value=bool(R.current_params().get("mode") == "rain_adj"),
                               help="관측 유역평균강우는 관측소가 적어 집중호우를 덜 잡을 수 있습니다. 후보 매개변수마다 사상별로 HMS 첨두가 관측 첨두와 "
                                    "같아지는 강우배율(보정계수 k)을 구하고, 목적함수 = 보정 후 평균 NSE − w×평균|ln k| 가 가장 큰 CN·Tc·R을 고릅니다. "
                                    "구한 보정계수는 4번 S2A 시나리오(보정 강우 기준 증폭)에 쓰입니다.")
        use_amc = st.checkbox("사상별 선행강우(AMC) 반영", value=not adj_mode,
                              help="직전 5일 강우가 35.6 mm 미만이면 AMC-I(건조), 53.3 mm 초과면 AMC-III(습윤)으로 사상마다 CN을 바꿔 씁니다. "
                                   "탐색하는 CN은 AMC-II 기준입니다. 확률강우 시나리오는 하천기본계획처럼 AMC-III를 씁니다.")
        o1, o2 = st.columns(2)
        w_peak = o1.slider("첨두오차 가중치", 0.0, 2.0, 1.0, 0.25,
                           help="목적함수 = 평균 NSE − (이 값)×평균|첨두오차율|. 크게 할수록 수문곡선 전체보다 첨두유량을 맞추는 쪽을 고릅니다")
        by_size = o2.checkbox("큰 홍수일수록 가중", value=True, help="사상별 점수를 관측 첨두유량에 비례해 가중 평균합니다(큰 홍수 재현 우선)")
        n_ev = sum(1 for v_ in _cur_ev.values() if v_[2] == "보정")
        if adj_mode:
            st.markdown("**강우 보정계수 보정의 후보값** (후보 조합마다 사상별 보정계수를 HMS로 찾으므로 조합 수를 적게 두세요)")
            j1, j2, j3, j4 = st.columns(4)
            def _nums(t_):
                try: return [float(x) for x in str(t_).replace(" ", "").split(",") if x]
                except ValueError: return []
            cn_l = _nums(j1.text_input("CN 후보 (AMC-II)", "62.5, 65, 67.5"))
            tc_l = _nums(j2.text_input("Tc 후보 (hr)", "4.0, 4.5, 5.0"))
            r_l = _nums(j3.text_input("R 후보 (hr)", "2.5, 3.0, 3.5"))
            w_k = j4.number_input("보정계수 벌점 w", 0.0, 1.0, 0.2, 0.05, help="클수록 강우 보정이 작은(관측 강우에 가까운) 조합을 고릅니다")
            n_c = len(cn_l) * len(tc_l) * len(r_l)
            st.caption(f"목적함수 = 보정 후 평균 NSE − {w_k:g}×평균|ln k| · 후보 {n_c}개 × 보정 사상 {n_ev}개 × HMS 3~5회 ≈ {n_c * n_ev * 4}회 "
                       f"(약 {n_c * n_ev * 4 * 2.5 / 60:.0f}분)")
        else:
            n = len(np.arange(cn_lo, cn_hi + 1e-9, cn_st)) + len(tcf) * len(rf)
            st.caption(f"목적함수 = 평균 NSE − {w_peak:g}×평균|첨두오차율|{' (관측첨두 비례 가중)' if by_size else ''} · HMS 실행 약 {n * n_ev}회(1회 2~3초)")
        if n_ev == 0: st.warning("'보정' 구분의 사상이 없습니다. 위 '사상 자동 추천'을 누르거나 표에 사상을 추가하세요.")
        if st.button("보정 실행", disabled=not (ok_exe and ok_prj) or n_ev == 0 or (adj_mode and not (cn_l and tc_l and r_l))):
            try:
                if adj_mode:
                    R.calibrate_adj(cn_l, tc_l, r_l, use_amc=use_amc, w_k=w_k, log=log_box()); st.rerun()
                else:
                    R.calibrate(log=log_box(), cn_range=(cn_lo, cn_hi, cn_st), tc_f=tcf, r_f=rf, use_amc=use_amc, w_peak=w_peak, by_size=by_size); st.rerun()
            except Exception as e:
                st.error(f"보정 실패: {e}")
        p = R.current_params()
        st.markdown(f"**현재 적용 매개변수**: CN(AMC-II) {p.get('CN')} · Tc {p.get('Tc')} hr · R {p.get('R')} hr — {p.get('source', '')}")
        if p.get("mode") == "rain_adj":
            st.caption(f"보정 조건: 사상별 강우 보정계수(첨두 맞춤) 포함 · 보정계수 벌점 {p.get('w_k', 0.2):g} · AMC 반영 {'예' if p.get('amc') else '아니오'} · "
                       f"목적함수 {p.get('score')} · 보정 시각 {p.get('time', '')}")
            st.caption("사상별 강우 보정계수 k (HMS 첨두 = 관측 첨두가 되는 강우배율, 4번 S2A 시나리오에 사용): "
                       + " · ".join(f"{k_} {v_:.2f}" for k_, v_ in (p.get("rain_adj") or {}).items()))
        elif "w_peak" in p:
            st.caption(f"보정 조건: 첨두오차 가중치 {p['w_peak']:g} · 큰 홍수 가중 {'예' if p.get('by_size') else '아니오'} · "
                       f"AMC 반영 {'예' if p.get('amc') else '아니오'} · 목적함수 {p.get('score')} · 보정 시각 {p.get('time', '')}")
        f = C.RESULTS / "calibration.csv"
        if f.exists():
            st.dataframe(pd.read_csv(f), width='stretch')
            for k_ in C.EVENTS:
                g = C.RESULTS / f"event_{k_}.csv"
                if g.exists():
                    e_ = pd.read_csv(g, index_col=0, parse_dates=True)
                    ser_ = [("관측", e_.Q_obs, BLUE, "solid"), ("HMS", e_.Q_sim, RED, "dash")]
                    if "Q_sim_adj" in e_: ser_.append(("HMS(강우 보정계수 적용)", e_.Q_sim_adj, GREEN, "dot"))
                    _plot(rain_fig(e_.rain, ser_, f"{k_} ({C.EVENTS[k_][2]})", "유량 (m³/s)", 380), width='stretch')


# ───────────────────────── 4 시나리오 ─────────────────────────
elif page == "4 시나리오 분석":
    from core import hms
    st.title("4 HEC-HMS 시나리오 분석")
    p = R.current_params()
    s4 = I.settings(); hf = s4.setdefault("huff", {})
    with st.expander(f"확률강우 시간분포 (S3·S4에서 사용) — {hf.get('name', '미입력')}", expanded=not hf.get("coef")):
        st.caption("확률강우량(총량)을 시간별로 나누는 누가곡선 회귀식입니다. HMS 모형 매개변수가 아니라 강우 입력자료를 만드는 값이며, "
                   "관측호우 시나리오(S1·S2)에는 쓰이지 않습니다. 값은 `input\\시간분포.csv`에서 읽고, 여기서 저장하면 그 파일에 기록됩니다.")
        if hf.get("source"): st.caption(f"출처: {hf['source']}")
        with st.form("huff_form"):
            huff_name = st.text_input("시간분포 이름(메모)", hf.get("name", ""), placeholder="예: Huff 3분위(24구역), ○○ 하천기본계획 표 ○")
            huff_coef = st.text_input("다항식 계수 (6차→상수, 쉼표 구분)", ", ".join(f"{x:.15g}" for x in hf.get("coef", [])),
                                      help="Y(누가강우 %) = a·x⁶ + b·x⁵ + … + g, x는 누가시간(%)")
            if st.form_submit_button("시간분포 저장"):
                try: coef = [float(x) for x in huff_coef.replace("\n", ",").split(",") if x.strip()]
                except ValueError: st.error("계수는 숫자만 쉼표로 구분해 넣어 주세요."); st.stop()
                if len(coef) != 7: st.error(f"계수는 6차→상수 순서로 7개(a~g)를 넣어야 합니다(지금 {len(coef)}개)."); st.stop()
                hf.update(name=huff_name, coef=coef)
                try: I.save_settings(s4)
                except Exception as e_: st.error(f"저장 실패: {e_}"); st.stop()
                reload_all(); st.rerun()
    t1, t2, t3 = st.tabs(["시나리오 1개 실행", "표준 시나리오 일괄 생성", "시나리오 비교·학습 선택"])
    with t1:
        st.caption("가상 홍수 1개를 만들어 보는 화면입니다(시연·확인용). CN·Tc·R은 3번 보정값이 기본으로 들어 있습니다. "
                   "학습자료용 시나리오를 여러 개 한꺼번에 만들 때는 옆 탭 '표준 시나리오 일괄 생성'을 쓰세요.")
        c = st.columns(3)
        CN = c[0].number_input("CN (AMC-II)", 30.0, 98.0, float(p["CN"]), 0.5)
        Tc = c[1].number_input("도달시간 Tc (hr)", 0.5, 30.0, float(p["Tc"]), 0.1)
        Rr = c[2].number_input("저류상수 R (hr)", 0.5, 40.0, float(p["R"]), 0.1)
        kind = st.radio("시나리오", ["S1 관측 호우 재현", "S2 관측 호우 증폭", "S3 확률강우", "S4 확률강우 + 기후변화 증가율"], horizontal=True)
        k2 = kind[:2]; base_q = 3.0
        if k2 in ("S1", "S2") and not C.EVENTS:
            st.info("관측 호우사상이 아직 없습니다. 3 HMS 연결·보정 ⑤에서 '사상 자동 추천'으로 사상을 먼저 정하세요. 지금은 S3·S4만 만들 수 있습니다.")
            rain = None
        elif k2 in ("S1", "S2"):
            ev = st.selectbox("호우사상", list(C.EVENTS), format_func=lambda k: f"{k} ({C.EVENTS[k][2]})")
            rain, qo, _ = R.event_data(ev); base_q = float(qo.dropna().iloc[0]) if qo.notna().any() else 3.0
            fac = st.slider("강우량 배율", 1.0, 3.0, 1.5, 0.1) if k2 == "S2" else 1.0
            _ka = (p.get("rain_adj") or {}).get(ev)
            use_ka = bool(_ka) and st.checkbox(f"강우 보정계수 적용 (k = {_ka:.2f}, 3번 보정에서 이 사상의 HMS 첨두를 관측 첨두에 맞춘 강우배율)", True) if _ka else False
            rain = S.make(k2, None, obs_rain=rain, factor=fac); sid = f"{k2}{'A' if use_ka else ''}_{ev}" + (f"_x{fac}" if k2 == "S2" else "")
            meta = dict(kind=k2, base=ev, factor=fac, **({"rain_adj": round(float(_ka), 3)} if use_ka else {}))
        else:
            a, b, cc = st.columns(3)
            Tn = a.selectbox("재현기간(년)", sorted({t for v in C.PROB_RAIN.values() for t in v}), index=2)
            dur = b.selectbox("지속기간(시간)", [3, 6, 12, 18, 24, 48], index=3)
            cc_pct = cc.slider("기후변화 증가율(%)", 0, 50, 0, 5) if k2 == "S4" else 0
            rain = S.make(k2, "2030-07-01", T=Tn, dur_hr=dur, cc_pct=cc_pct)
            st.caption(f"유역평균 {Tn}년 {dur}시간 확률강우량 {S.design_depth(Tn, dur*60):.1f} mm (확률강우.csv, Thiessen 가중, {C.SETTINGS.get('huff', {}).get('name', 'Huff')})")
            sid = f"{k2}_T{Tn}_D{dur}" + (f"_cc{cc_pct}" if k2 == "S4" else ""); meta = dict(kind=k2, T=Tn, dur_hr=dur, cc_pct=cc_pct)
        _cn_use = R.scenario_cn(meta, dict(p, CN=CN)) if rain is not None else None
        _amc_txt = ("" if rain is None or not p.get("amc") else
                    f" (AMC 반영: {'이 호우사상의 선행강우 기준' if k2 in ('S1', 'S2') else '확률강우는 AMC-III'} → 실제 적용 CN {_cn_use})")
        if rain is not None: st.caption(f"총강우 {rain.sum():.1f} mm · 최대 {rain.max():.1f} mm/h · 시나리오 ID `{sid}`{_amc_txt}")
        if st.button("HEC-HMS 실행", type="primary", disabled=rain is None):
            try:
                cn_use = R.scenario_cn(meta, dict(p, CN=CN))
                _k_in = float(meta.get("rain_adj", 1.0))     # 보정계수: HMS에는 강우×k, 학습자료에는 관측 기준 강우를 남김
                with st.spinner("HEC-HMS 계산 중..."): q, lg = hms.simulate(rain * _k_in, cn_use, Tc, Rr, base_q)
                R.save_scenario(sid, dict(meta, CN=CN, Tc=Tc, R=Rr), rain, q); st.session_state["last"] = sid; st.success("계산 완료. 학습자료에 넣을지는 '시나리오 비교·학습 선택' 탭에서 정합니다.")
            except Exception as e:
                st.error(f"HMS 실행 실패: {e} (3 HMS 연결·보정에서 연결 상태 확인)")
        sid_show = st.session_state.get("last"); allsc = R.list_scenarios()
        if sid_show in allsc:
            df = R.load_scenario(sid_show); k = st.columns(4)
            k[0].metric("첨두유량", f"{df.Q.max():,.0f} m³/s"); k[1].metric("첨두수위", f"{df.WL.max():.2f} m")
            k[2].metric("첨두시각", f"{df.Q.idxmax():%m-%d %H시}"); k[3].metric("외삽 시간", f"{int(df.extrapolated.sum())} 시간")
            ser = [("모의유량(HMS)", df.Q, RED, "solid")]
            if "base" in allsc[sid_show]:
                _, qo, _ = R.event_data(allsc[sid_show]["base"]); ser.append(("관측유량", qo, BLUE, "dot"))
            _plot(rain_fig(df.rain, ser, f"{sid_show} 수문곡선", "유량 (m³/s)"), width='stretch')
    with t2:
        st.caption("만들 시나리오를 고릅니다. 비워 둔 종류는 만들지 않습니다.")
        _ev = list(C.EVENTS)
        a, b = st.columns(2)
        bases = a.multiselect("S2 기준 호우사상", _ev, [k for k in _ev if C.EVENTS[k][2] == "보정"],
                              format_func=lambda k: f"{k} ({C.EVENTS[k][2]})")
        _adj = p.get("rain_adj") or {}
        fac = b.multiselect("S2 강우량 배율", [1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5], [1.2, 1.4, 1.6, 1.8, 2.0] if _adj else [1.3, 1.6, 2.0])
        use_adj = bool(_adj) and st.checkbox(
            "S2에 사상별 강우 보정계수 적용 → S2A (3번에서 첨두를 맞춘 강우를 기준으로 증폭)", True,
            help="HMS에는 관측강우×보정계수×배율을 넣어 관측 첨두를 재현한 상태에서 키우고, 학습자료의 강우는 관측소가 잰 크기(관측강우×배율)로 남깁니다. "
                 "보정계수: " + ", ".join(f"{k_} {v_:.2f}" for k_, v_ in _adj.items()))
        a, b, c = st.columns(3)
        Ts = a.multiselect("S3 재현기간(년)", sorted({t for v in C.PROB_RAIN.values() for t in v}), [50, 100, 200])
        ds = b.multiselect("S3 지속기간(시간)", [3, 6, 12, 18, 24, 48], [12, 18, 24])
        ccs = c.multiselect("S4 기후변화 증가율(%)", [10, 20, 30, 50], [],
                            help="고르면 위 재현기간·지속기간마다 확률강우량에 이 증가율을 더한 S4도 만듭니다")
        jobs = R.standard_jobs(fac, Ts, ds, bases=bases, ccs=ccs, adj=_adj if use_adj else None)
        _n = {k: sum(j[1]["kind"] == k for j in jobs) for k in ("S2", "S3", "S4")}
        _ex = T.load_cfg().get("excludes")
        _leak = [k for k in bases if fac and T.excluded_mask(pd.DatetimeIndex([pd.Timestamp(C.EVENTS[k][0])]), _ex).any()]
        st.caption(f"{len(jobs)}개 시나리오 (S2 {_n['S2']} · S3 {_n['S3']} · S4 {_n['S4']}) · 약 {len(jobs) * 3}초~{len(jobs) * 6}초"
                   + (f" · {', '.join(_leak)} 사상은 학습 제외 구간이라 이걸로 만든 S2는 학습자료에 들어가지 않습니다" if _leak else ""))
        if st.button("일괄 생성", type="primary", disabled=not jobs):
            try:
                st.dataframe(R.run_jobs(jobs, log=log_box()), width='stretch')
                _tc = T.load_cfg()
                if _tc.get("sim_use") is not None:   # 학습 사용 목록을 정해 둔 경우, 새로 만든 것을 목록에 더함
                    _tc["sim_use"] = list(dict.fromkeys(_tc["sim_use"] + [j[0] for j in jobs])); T.save_cfg(_tc)
                st.success("생성 완료. 새로 만든 시나리오는 학습자료 사용으로 표시됩니다(옆 탭에서 바꿀 수 있음).")
            except Exception as e: st.error(f"실패: {e}")
    with t3:
        allsc = R.list_scenarios()
        if not allsc:
            st.info("저장된 시나리오가 없습니다. 앞의 두 탭에서 먼저 만드세요.")
        else:
            _tc = T.load_cfg(); _use = set(T.selected(_tc, allsc)); _ex = _tc.get("excludes")
            st.caption("'학습 사용'을 체크한 시나리오만 5 학습자료 구축에 들어갑니다. '그래프'를 체크하면 아래에서 수위를 비교합니다. "
                       "시나리오 1개 실행 탭의 시험 결과처럼 학습에 넣고 싶지 않은 것은 체크를 빼세요.")
            rows, scs = [], {}
            for sid, meta in allsc.items():
                df = R.load_scenario(sid); scs[sid] = df
                rows.append({"학습 사용": sid in _use, "그래프": len(rows) < 5, "시나리오": sid, "종류": meta.get("kind", "") + ("A" if meta.get("rain_adj") else ""),
                             "강우보정계수": meta.get("rain_adj"),
                             "총강우(mm)": round(float(df.rain.sum()), 1), "첨두유량(m³/s)": round(float(df.Q.max())),
                             "첨두수위(m)": round(float(df.WL.max()), 2), "외삽(hr)": int(df.extrapolated.sum()),
                             "비고": "학습 제외 구간 호우 → 체크해도 학습에서 빠짐" if T.leaks(df, _ex) else ""})
            tbl = st.data_editor(pd.DataFrame(rows), hide_index=True, width='stretch', key=f"sc_table_{len(allsc)}_{abs(hash(tuple(allsc))) % 10**8}",
                                 disabled=["시나리오", "종류", "강우보정계수", "총강우(mm)", "첨두유량(m³/s)", "첨두수위(m)", "외삽(hr)", "비고"],
                                 column_config={"학습 사용": st.column_config.CheckboxColumn(width="small"),
                                                "그래프": st.column_config.CheckboxColumn(width="small")})
            _sel = tbl.loc[tbl["학습 사용"], "시나리오"].tolist()
            c1, c2 = st.columns([1, 3])
            if c1.button("학습 사용 선택 저장", type="primary"):
                _tc["sim_use"] = _sel; T.save_cfg(_tc); st.success(f"학습자료에 쓸 시나리오 {len(_sel)}개를 저장했습니다.")
            _saved = set(T.selected(T.load_cfg(), allsc))
            c2.caption(f"저장된 학습 사용 시나리오 {len(_saved)}개" + (" · 체크를 바꾼 뒤 아직 저장하지 않았습니다" if set(_sel) != _saved else ""))
            pick = tbl.loc[tbl["그래프"], "시나리오"].tolist()
            if pick:
                fig = go.Figure()
                for sid in pick:
                    df = scs[sid]; fig.add_scatter(x=(df.index - df.index[0]) / pd.Timedelta("1h"), y=df.WL, name=sid)
                fig.update_layout(height=380, xaxis_title="경과시간 (hr)", yaxis_title=f"{stn_name(C.target())} 수위 (m)")
                _plot(fig, width='stretch')
            dl = st.multiselect("삭제할 시나리오", list(allsc))
            if dl and st.button("선택 삭제"):
                for sid in dl:
                    for ext in (".csv", ".json"): (R.SC_DIR / f"{sid}{ext}").unlink(missing_ok=True)
                if _tc.get("sim_use") is not None:
                    _tc["sim_use"] = [s for s in _tc["sim_use"] if s not in dl]; T.save_cfg(_tc)
                st.rerun()


# ───────────────────────── 5 학습자료 구축 ─────────────────────────
elif page == "5 학습자료 구축":
    st.title("5 학습자료 구축")
    cfg = T.load_cfg()
    codes = list(C.STATIONS)
    code = st.selectbox("예측지점", codes, index=codes.index(cfg["code"]) if cfg.get("code") in codes else
                        (codes.index(C.target()) if C.target() in codes else 0), format_func=stn_name)
    stn = C.STATIONS[code]
    _rf_desc = (f"유역평균강우(티센 {len(C.THIESSEN_ALL.get(code, {}))}개 관측소 가중평균, HMS 입력과 동일)" if code in C.THIESSEN_ALL
                else f"강우 {', '.join(map(stn_name, stn['rf']))} 단순평균(티센계수 표 없음)")
    st.caption(f"입력변수: 수위(Target) · 상류수위 {', '.join(map(stn_name, stn['wl'])) or '-'} · {_rf_desc}(RF_mean) · 3·6시간 누적강우")
    with st.form("cfg"):
        a, b = st.columns(2)
        per = a.date_input("학습기간", format="YYYY-MM-DD", value=(pd.Timestamp(cfg["start"]).date(), pd.Timestamp(cfg["end"]).date()),
                           min_value=dt.date(2000, 1, 1), max_value=dt.date(2030, 12, 31))
        drop_na = b.checkbox("결측 시각 제외 (수위·강우 결측 행 삭제, 3시간 이하 결측은 보간)", cfg["drop_na"])
        use_sim = b.checkbox("HMS 시나리오 자료 추가", cfg["use_sim"], disabled=not stn["hms"])
        if stn["hms"]:
            _all = R.list_scenarios()
            b.caption(f"넣을 시나리오 {len(T.selected(cfg, _all))}/{len(_all)}개 — 4 시나리오 분석 '시나리오 비교·학습 선택' 탭에서 고릅니다")
        st.markdown("**강우사상 추출 조건**")
        a, b, c, d = st.columns(4)
        ev_only = a.checkbox("강우사상 전후만 사용", cfg["event_only"])
        thr = b.number_input("강우 기준 (mm/h 이상)", 0.5, 50.0, float(cfg["rain_thr"]), 0.5)
        pre = c.number_input("강우 전 (시간)", 0, 240, int(cfg["pre_h"]), 6)
        post = d.number_input("강우 후 (시간)", 0, 480, int(cfg["post_h"]), 6)
        st.markdown("**학습 제외 구간** — 예측·평가에 쓸 기간은 반드시 여기 넣어 학습에서 빼 주세요.")
        ex = pd.DataFrame(cfg["excludes"] or [], columns=["시작", "끝", "메모"])
        ex2 = st.data_editor(ex, num_rows="dynamic", width='stretch')
        if st.form_submit_button("조건 저장 및 학습자료 만들기", type="primary"):
            p0, p1 = (per if isinstance(per, (list, tuple)) and len(per) == 2 else (per, per))
            cfg.update(code=code, start=str(p0), end=str(p1), drop_na=drop_na, use_sim=use_sim and stn["hms"], event_only=ev_only,
                       rain_thr=thr, pre_h=int(pre), post_h=int(post),
                       excludes=[[str(r.시작)[:10], str(r.끝)[:10], str(r.메모 or "")] for r in ex2.itertuples() if str(r.시작) not in ("", "None", "nan")])
            T.save_cfg(cfg); st.success("저장했습니다. AI 모형 학습은 이 조건으로 진행됩니다.")
    if cfg.get("code") != code:
        st.info("이 지점의 조건은 아직 저장되지 않았습니다. 위에서 저장하세요."); st.stop()
    df, skipped = T.build(code, cfg)
    full = D.build(code)
    k = st.columns(5)
    k[0].metric("관측 행", f"{(df.source == 'obs').sum():,}"); k[1].metric("시나리오 행", f"{(df.source == 'sim').sum():,}")
    k[2].metric("학습 제외 행", f"{int(T.excluded_mask(full.index, cfg['excludes']).sum()):,}")
    k[3].metric("보간 행", f"{int(df.interp_flag.sum()):,}"); k[4].metric("제외된 시나리오", len(skipped))
    if skipped: st.caption("학습 제외 구간의 호우로 만든 시나리오는 정보 누설을 막기 위해 뺐습니다: " + ", ".join(skipped))
    st.subheader("자료 점검"); st.dataframe(D.quality_report(df), width='stretch')
    yrs = sorted(full.index.year.unique())
    yr = st.select_slider("미리보기 연도", yrs, value=2023 if 2023 in yrs else yrs[-1])
    v = full.loc[str(yr)]; used = df[df.source == "obs"]; used = used[used.index.year == yr]
    f = rain_fig(v.RF_mean, [("수위(전체)", v.Target, GRAY, "solid")], f"{stn_name(code)} {yr}년 — 파란 점: 학습에 쓰는 시각, 붉은 영역: 학습 제외 구간")
    f.add_scatter(x=used.index, y=used.Target, mode="markers", marker=dict(size=3, color=BLUE), name="학습 사용", row=2, col=1)
    for e in cfg["excludes"]:
        if e[0][:4] <= str(yr) <= e[1][:4]: f.add_vrect(x0=e[0], x1=e[1], fillcolor="red", opacity=0.08, line_width=0, row=2, col=1)
    _plot(f, width='stretch')
    st.download_button("학습자료 CSV 내려받기", df.to_csv().encode("utf-8-sig"), f"train_{code}.csv")


# ───────────────────────── 6 AI 모형 학습 ─────────────────────────
elif page == "6 AI 모형 학습":
    st.title("6 AI 모형 학습 (LSTM)")
    cfg = T.load_cfg(); code = cfg.get("code")
    if not code or code not in C.STATIONS:
        st.warning("먼저 '5 학습자료 구축'에서 조건을 저장하세요."); st.stop()
    stn = C.STATIONS[code]
    if not M.has_torch():
        st.warning("PyTorch가 설치되어 있지 않아 LSTM 대신 MLP로 학습됩니다. `1_설치.bat`을 다시 실행하면 설치됩니다.")
    st.caption(f"예측지점 {stn_name(code)} · 학습기간 {cfg['start']}~{cfg['end']} · 강우사상만 {'예' if cfg['event_only'] else '아니오'} · "
               f"제외 구간 {len(cfg['excludes'])}개 · 시나리오 추가 {'예' if cfg['use_sim'] and stn['hms'] else '아니오'}")
    hp0 = {**M.DEFAULT, **(json.loads((MODEL_DIR / "last_hp.json").read_text(encoding="utf-8")) if (MODEL_DIR / "last_hp.json").exists() else {})}
    st.subheader("하이퍼파라미터")
    a, b, c, d = st.columns(4)
    lookback = a.number_input("입력 시퀀스 길이 (시간)", 6, 168, int(hp0["lookback"]), 6)
    lead = b.selectbox("예측 선행시간 (시간)", [1, 2, 3, 4, 5, 6], index=[1, 2, 3, 4, 5, 6].index(int(hp0["lead"])))
    hidden = c.selectbox("은닉 노드 수", [16, 32, 64, 128], index=[16, 32, 64, 128].index(int(hp0["hidden"])))
    layers = d.selectbox("LSTM 층 수", [1, 2, 3], index=int(hp0["layers"]) - 1)
    a, b, c, d = st.columns(4)
    epochs = a.number_input("Epoch", 1, 500, int(hp0["epochs"]), 1)
    batch = b.selectbox("배치 크기", [64, 128, 256, 512, 1024], index=[64, 128, 256, 512, 1024].index(int(hp0["batch"])))
    lr = c.selectbox("학습률", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], index=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2].index(float(hp0["lr"])), format_func=lambda x: f"{x:g}")
    patience = d.number_input("조기종료 (검증손실 개선 없을 때 epoch)", 1, 100, int(hp0["patience"]))
    a, b, c, d = st.columns(4)
    val_ratio = a.slider("검증 비율", 0.05, 0.4, float(hp0["val_ratio"]), 0.05)
    norm = b.selectbox("정규화", ["표준화(z-score)", "최소-최대(0~1)"], index=0 if str(hp0["norm"]).startswith("표준") else 1)
    w_peak = c.checkbox("첨두 가중 (상위 1% 수위 5배 가중)", bool(hp0["w_peak"]))
    n_ens = d.number_input("앙상블 수 (초기값 다르게 반복)", 1, 5, int(hp0.get("n_ens", 1)))
    compare = st.checkbox("비교용으로 '관측만' 모형도 함께 학습 (시나리오 추가 효과 확인)", value=bool(cfg["use_sim"] and stn["hms"]),
                          disabled=not (cfg["use_sim"] and stn["hms"]))
    feats = M.FEATS + [f"WL_{w}" for w in stn["wl"]]
    hp = dict(kind="LSTM", lookback=int(lookback), lead=int(lead), hidden=int(hidden), layers=int(layers), epochs=int(epochs),
              batch=int(batch), lr=float(lr), val_ratio=float(val_ratio), norm=norm, w_peak=bool(w_peak), patience=int(patience), n_ens=int(n_ens))
    if st.button("학습 실행", type="primary"):
        (MODEL_DIR / "last_hp.json").write_text(json.dumps(hp, ensure_ascii=False), encoding="utf-8")
        sets = {"관측+시나리오" if cfg["use_sim"] and stn["hms"] else "관측": T.build(code, cfg)[0]}
        if compare: sets["관측만"] = T.build(code, cfg, with_sim=False)[0]
        prog = st.progress(0.0); status = st.empty(); chart = st.empty()
        models, hists, fits = {}, {}, {}
        total = len(sets) * hp["n_ens"]; done = 0
        for name, d_ in sets.items():
            X, y, t = M.windows(d_, hp["lookback"], hp["lead"], feats)
            if len(y) < 100: st.error(f"{name}: 학습 표본이 {len(y)}개뿐입니다. 학습자료 조건을 확인하세요."); st.stop()
            members = []
            for seed in range(hp["n_ens"]):
                cur = []
                def lg(m, name=name, seed=seed):
                    status.info(f"{name} · 모형 {seed+1}/{hp['n_ens']} · 표본 {len(y):,}개 · {m}")
                    if m.startswith("epoch"):
                        parts = m.split(); cur.append(dict(epoch=len(cur) + 1, 학습손실=float(parts[3]), 검증손실=float(parts[5])))
                        chart.line_chart(pd.DataFrame(cur).set_index("epoch"), height=220)
                mdl, hist, (tr, va) = M.train(X, y, hp, seed=seed, log=lg); members.append(mdl)
                if seed == 0: hists[name] = hist; fits[name] = (t, y, tr, va)
                done += 1; prog.progress(done / total)
            models[name] = members
            pred = np.mean([m_.predict(X) for m_ in members], axis=0)
            t_, y_, tr, va = fits[name]; fits[name] = (t_, y_, tr, va, pred)
        status.success("학습 완료")
        rows = []
        for name, (t_, y_, tr, va, pred) in fits.items():
            for part, ix in (("학습", tr), ("검증", va)):
                rows.append(dict(학습자료=name, 구분=part, 표본=len(ix), **M.metrics(y_[ix], pred[ix])))
        met = pd.DataFrame(rows)
        meta = dict(code=code, feats=feats, hp=hp, cfg=cfg, time=f"{pd.Timestamp.now():%Y-%m-%d %H:%M}", backend=M.backend(),
                    metrics=met.to_dict("records"), hist={k_: v.to_dict("records") for k_, v in hists.items()})
        M.save_models(MODEL_DIR / "latest.pkl", models, meta)
        (MODEL_DIR / "latest_meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=str), encoding="utf-8")
        np.savez_compressed(MODEL_DIR / "latest_fit.npz", **{f"{k_}__{j}": np.asarray(v[j].astype(str) if j == 0 else v[j])
                                                            for k_, v in fits.items() for j in range(5)})
        run_row = dict(시각=meta["time"], 지점=code, 학습자료=",".join(sets), **{k_: v for k_, v in hp.items() if k_ != "kind"},
                       **{f"검증NSE_{r['학습자료']}": r["NSE"] for r in met.to_dict("records") if r["구분"] == "검증"})
        rf_ = C.RESULTS / "ai_runs.csv"
        pd.DataFrame([run_row]).to_csv(rf_, mode="a", header=not rf_.exists(), index=False, encoding="utf-8-sig")
        st.rerun()

    mf = MODEL_DIR / "latest_meta.json"
    if mf.exists():
        meta = json.loads(mf.read_text(encoding="utf-8"))
        st.subheader(f"학습 결과 ({meta['time']}, {meta['backend']})")
        f = go.Figure()
        for name, h_ in meta["hist"].items():
            h_ = pd.DataFrame(h_)
            f.add_scatter(x=h_.epoch, y=h_["학습손실"], name=f"{name} 학습"); f.add_scatter(x=h_.epoch, y=h_["검증손실"], name=f"{name} 검증", line=dict(dash="dash"))
        f.update_layout(height=320, title="손실곡선 (정규화 MSE)", xaxis_title="epoch", yaxis_type="log"); _plot(f, width='stretch')
        st.dataframe(pd.DataFrame(meta["metrics"]), width='stretch')
        with np.load(MODEL_DIR / "latest_fit.npz") as _zf:   # 파일을 열어 두지 않게 필요한 배열만 바로 읽고 닫음(__0 시각 배열은 안 씀)
            z = {k_: _zf[k_] for k_ in _zf.files if not k_.endswith("__0")}
        names = sorted({k_.split("__")[0] for k_ in z})
        cols = st.columns(len(names))
        for col, name in zip(cols, names):
            y_, va, pred = z[f"{name}__1"], z[f"{name}__3"], z[f"{name}__4"]
            ff = go.Figure(); ff.add_scattergl(x=y_[va], y=pred[va], mode="markers", marker=dict(size=3, opacity=0.4), name="검증")
            lo, hi = float(np.nanmin(y_)), float(np.nanmax(y_)); ff.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="black", dash="dot"), name="1:1")
            ff.update_layout(height=340, title=f"{name}: 검증자료 관측 vs 예측", xaxis_title="관측 (m)", yaxis_title="예측 (m)", showlegend=False)
            col.plotly_chart(ff, width='stretch')
        rf_ = C.RESULTS / "ai_runs.csv"
        if rf_.exists():
            with st.expander("학습 이력 (조건별 비교)"): st.dataframe(pd.read_csv(rf_), width='stretch')


# ───────────────────────── 7 예측·평가 ─────────────────────────
elif page == "7 예측·평가":
    st.title("7 기간별 수위예측·성능평가")
    pf = MODEL_DIR / "latest.pkl"
    if not pf.exists(): st.warning("먼저 '6 AI 모형 학습'에서 모형을 학습하세요."); st.stop()
    bundle = M.load_models(pf); meta = bundle["meta"]; code = meta["code"]; hp = meta["hp"]; cfg = meta["cfg"]
    st.caption(f"모형: {meta['time']} 학습 · {stn_name(code)} · 선행 {hp['lead']}시간 · 입력 {hp['lookback']}시간 · {', '.join(bundle['models'])}")
    ex = cfg.get("excludes") or []
    d_def = (pd.Timestamp(ex[0][0]).date(), pd.Timestamp(ex[0][1]).date()) if ex else (dt.date(2023, 7, 1), dt.date(2023, 7, 31))
    a, b = st.columns([2, 3])
    per = a.date_input("예측 기간", format="YYYY-MM-DD", value=d_def)
    if ex: b.caption("학습 제외 구간: " + " · ".join(f"{e[0]}~{e[1]} {e[2]}" for e in ex))
    t0, t1 = (per if isinstance(per, (list, tuple)) and len(per) == 2 else (per, per))
    ov = T.overlap_train(cfg, t0, t1)
    if ov > 0: st.warning(f"예측 기간의 {ov*100:.0f}%가 학습에 쓰인 기간입니다. 공정한 평가가 아닙니다(5 학습자료 구축에서 제외 구간으로 지정).")
    else: st.success("예측 기간은 학습에 쓰이지 않은 기간입니다.")
    lv0 = C.STATIONS[code]["warn"]
    st.markdown("**홍수특보 기준수위 (m)** — 비워두면(0) 표시하지 않습니다. 저장하면 지점정보.csv에 기록됩니다.")
    w = st.columns(5)
    levels = {k_: (w[i].number_input(k_, 0.0, 50.0, float(lv0.get(k_) or 0.0), 0.1) or None) for i, k_ in enumerate(["관심", "주의", "경계", "심각"])}
    if w[4].button("기준수위 저장"): I.save_warn(code, levels); reload_all(); st.success("저장")
    if st.button("예측 실행", type="primary") or st.session_state.get("pred_key") == (str(t0), str(t1), meta["time"]):
        try:
            with st.spinner("예측 중… (기간이 길면 수십 초 걸릴 수 있습니다)"):
                full = D.build(code); h = hourly()
                seg = full.loc[pd.Timestamp(t0) - pd.Timedelta(hours=hp["lookback"] + hp["lead"] + 1):T._end(t1)]
                X, y, t = M.windows(seg, hp["lookback"], hp["lead"], meta["feats"])
                keep = (t >= pd.Timestamp(t0)) & (t <= T._end(t1)); X, y, t = X[keep], y[keep], t[keep]
                if len(y) == 0: raise ValueError("이 기간에는 예측에 필요한 자료(입력 결측 없는 구간)가 없습니다.")
                out = pd.DataFrame({"관측": y}, index=t)
                for name, members in bundle["models"].items(): out[name] = np.mean([m_.predict(X) for m_ in members], axis=0)
                st.session_state["pred_key"] = (str(t0), str(t1), meta["time"])
                rain = seg["RF_mean"].loc[str(t0):str(t1)]
                palette = [RED, GREEN, ORANGE]
                ser = [("관측", out["관측"], INK, "solid")] + [(f"예측({n})", out[n], palette[i % 3], "dash") for i, n in enumerate(bundle["models"])]
                _plot(rain_fig(rain, ser, f"{stn_name(code)} {hp['lead']}시간 선행 예측 ({t0}~{t1})", levels=levels, height=520), width='stretch')
                rows = [dict(모형=n, **M.metrics(out["관측"], out[n])) for n in bundle["models"]]
                st.subheader("성능지표")
                for c_, r_ in zip(st.columns(len(rows)), rows):
                    with c_.container(border=True):
                        st.markdown(f"**{r_['모형']}** &nbsp;·&nbsp; 관측 첨두 {r_['관측첨두']:.2f} m")
                        k1, k2, k3 = st.columns(3)
                        k1.metric("NSE", f"{r_['NSE']:.3f}")
                        k2.metric("RMSE (m)", f"{r_['RMSE']:.3f}")
                        k3.metric("예측 첨두", f"{r_['예측첨두']:.2f} m", f"{r_['첨두오차']:+.2f} m", delta_color="off")
                met = pd.DataFrame(rows); st.dataframe(met, width='stretch', hide_index=True)
                wl = [M.warn_eval(out["관측"], out[n], levels).assign(모형=n) for n in bundle["models"]]
                wl = pd.concat(wl) if wl and not all(x.empty for x in wl) else pd.DataFrame()
                if not wl.empty:
                    st.subheader("특보 기준수위 도달 평가"); st.dataframe(wl, width='stretch', hide_index=True)
                    st.caption("도달시각 오차 = 예측 최초 도달 − 관측 최초 도달(시간). 음수면 예측이 먼저 도달(조기 경보).")
                out.to_csv(C.RESULTS / "pred_last.csv", encoding="utf-8-sig")
                (C.RESULTS / "pred_last.json").write_text(json.dumps(dict(period=[str(t0), str(t1)], levels=levels, metrics=rows,
                                                                          warn=wl.to_dict("records") if not wl.empty else [], overlap=ov,
                                                                          model_time=meta["time"], lead=hp["lead"]), ensure_ascii=False, default=str), encoding="utf-8")
                st.download_button("예측 결과 CSV", out.to_csv().encode("utf-8-sig"), f"pred_{code}_{t0}_{t1}.csv")
        except Exception as e:
            st.session_state.pop("pred_key", None)
            st.error(f"예측 실패: {e}"); st.exception(e)


# ───────────────────────── 8 결과보고서 ─────────────────────────
elif page == "8 결과보고서":
    from core import report
    st.title("8 결과보고서")
    st.caption("체크한 항목으로 보고서를 만듭니다. HTML(브라우저에서 인쇄 → PDF 저장)과 Word(DOCX)로 내려받을 수 있습니다.")
    opts = report.SECTIONS
    pick = [k_ for k_ in opts if st.checkbox(opts[k_], True, key=f"rp_{k_}")]
    title = st.text_input("보고서 제목", f"{stn_name(C.target())} HEC-HMS 연계 AI 수위예측 결과보고서")
    if st.button("보고서 만들기", type="primary"):
        with st.spinner("작성 중... (Word 그래프 포함 30초~1분)"): html, docx, note = report.build_all(pick, title)
        (C.RESULTS / "report.html").write_text(html, encoding="utf-8")
        if docx:
            try: (C.RESULTS / "report.docx").write_bytes(docx)
            except PermissionError: note = (note + " " if note else "") + "results/report.docx가 Word에서 열려 있어 폴더에는 저장하지 못했습니다(아래 버튼으로 내려받기는 됩니다)."
        st.session_state["rp_out"] = dict(html=html, docx=docx, note=note, title=title)
    out = st.session_state.get("rp_out")
    if out:
        fn = "".join(ch for ch in out["title"] if ch not in '\\/:*?"<>|').strip() or "결과보고서"
        c1, c2 = st.columns(2)
        c1.download_button("HTML 내려받기", out["html"].encode("utf-8"), f"{fn}.html", "text/html", on_click="ignore")
        if out["docx"]:
            c2.download_button("Word(DOCX) 내려받기", out["docx"], f"{fn}.docx",
                               "application/vnd.openxmlformats-officedocument.wordprocessingml.document", on_click="ignore", type="primary")
        if out["note"]: st.info(out["note"])
        st.caption("만든 파일은 results 폴더에도 report.html, report.docx로 저장됩니다.")
        st.iframe(out["html"], height=900)
