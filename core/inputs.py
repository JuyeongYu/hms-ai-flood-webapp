"""INPUT 폴더 읽기: 관측자료(수위·강우·유량)와 설정표(지점정보·티센계수·영점표고·수위유량곡선·확률강우·설정.json).

폴더 구조
input/
  수위/        관측소코드_wlList.csv   (홍수통제소 홈페이지 내려받기 형식, 10분·1시간 모두 가능)
  수위_비교용/ (선택) 자료검토 화면에서 겹쳐 볼 다른 출처 수위, 같은 형식
  강우/        관측소코드_rfList.csv
  유량/        (선택) 관측소코드_flList.csv
  지점정보.csv, 티센계수.csv, 영점표고.csv, 수위유량곡선.csv, 확률강우.csv, 관측소명.csv(선택), 설정.json
파일 이름의 관측소코드(7~8자리 숫자)를 쓰고(홍수통제소 DB .dat 파일도 그대로 가능), 시간 열과 값 열은 자동으로 찾는다.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "input"
CACHE = ROOT / "data"           # INPUT에서 자동으로 만드는 중간자료(지워도 다시 만들어짐)
KINDS = {"수위": "WL", "강우": "RF", "유량": "Q", "수위_비교용": "WLraw"}
KEYS = {"WL": ["수위", "wl", "height", "stage", "level"], "WLraw": ["수위", "wl", "height", "stage", "level"],
        "RF": ["강수", "강우", "우량", "rf", "rain", "precip"], "Q": ["유량", "fw", "fl", "flow", "discharge", "q"]}
DATA_EXT = (".csv", ".txt", ".dat", ".xlsx", ".xls")


# ───────────────────────── 설정표 ─────────────────────────
def _csv(name):
    p = INPUT / name
    if not p.exists(): return pd.DataFrame()
    for enc in ("utf-8-sig", "cp949"):
        try: return pd.read_csv(p, dtype=str, encoding=enc).fillna("")
        except UnicodeDecodeError: continue
    return pd.DataFrame()


def _codes(s): return [c.strip() for c in re.split(r"[;,/ ]+", str(s)) if c.strip()]


def _num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def settings():
    """설정.json(웹앱 진행 기록: 대상 지점·HMS 연결·보정 사상 등)에 input 표 두 개를 덮어 읽는다.
    유역 매개변수 = 유역매개변수.csv, 확률강우 시간분포 = 시간분포.csv (표가 있으면 표 값이 우선)"""
    p = INPUT / "설정.json"
    s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if "basin" in s and "basins" not in s:          # 예전 형식(지점 하나) → 지점별 형식으로
        s["basins"] = {str(s.get("target", "")): s.pop("basin")}
    bt = basin_table()
    if bt:
        bs = s.setdefault("basins", {})
        for code, d in bt.items(): bs[code] = {**bs.get(code, {}), **d}
    hf = huff_table()
    if hf: s["huff"] = {**s.get("huff", {}), **hf}
    return s


def save_settings(s):
    """유역 매개변수·시간분포는 input 표(csv)에, 나머지는 설정.json에 저장"""
    INPUT.mkdir(exist_ok=True)
    s = json.loads(json.dumps(s, ensure_ascii=False))
    basins, huff = s.pop("basins", None), s.pop("huff", None)
    if basins: save_basins(basins)
    if huff and huff.get("coef"): save_huff(huff)
    (INPUT / "설정.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


# ── 유역매개변수.csv · 시간분포.csv (하천기본계획에서 옮긴 값 + 출처) ──
BASIN_CSV, HUFF_CSV = "유역매개변수.csv", "시간분포.csv"
_BCOL = [("area_km2", "유역면적_km2"), ("CN_AMC3", "CN_AMC3"), ("Tc_hr", "Tc_hr"), ("R_hr", "R_hr"),
         ("recession", "감수상수"), ("crit_hr", "임계지속기간_hr")]
BASIN_COLS = ["지점코드", "지점명", "유역면적_km2", "CN_AMC3", "Tc_hr", "R_hr", "감수상수", "임계지속기간_hr",
              "하천기본계획", "산정지점", "산정지점_소유역면적_km2", "출처", "비고"]
HUFF_COLS = ["이름", "분위", "구역", "a", "b", "c", "d", "e", "f", "g", "회귀식", "출처"]
HUFF_FORMULA = "Y = a·x^6 + b·x^5 + c·x^4 + d·x^3 + e·x^2 + f·x + g (Y: 무차원누가강우량 %, x: 무차원누가지속기간 %)"


def _src_of(r):
    return " ".join(x for x in (str(r.get("하천기본계획", "")).strip(), str(r.get("산정지점", "")).strip()) if x)


def basin_table():
    """유역매개변수.csv → {지점코드: {area_km2, CN_AMC3, Tc_hr, R_hr, recession, crit_hr, source}}"""
    out = {}
    for _, r in _csv(BASIN_CSV).iterrows():
        code = str(r.get("지점코드", "")).strip()
        if not code: continue
        d = {k: _num(r.get(c, "")) for k, c in _BCOL}
        d = {k: v for k, v in d.items() if v is not None}
        if _src_of(r): d["source"] = _src_of(r)
        out[code] = d
    return out


def huff_table():
    """시간분포.csv 첫 줄 → {name, coef[a..g], source}. 계수 7개가 다 있어야 씀"""
    df = _csv(HUFF_CSV)
    if df.empty: return {}
    r = df.iloc[0]; coef = [_num(r.get(c, "")) for c in "abcdefg"]
    if any(v is None for v in coef): return {}
    return dict(name=str(r.get("이름", "")).strip(), coef=coef, source=str(r.get("출처", "")).strip())


def _same(cell, v):
    x = _num(cell)
    return x is not None and v is not None and abs(x - float(v)) <= 1e-12 * max(1.0, abs(float(v)))


def _write_table(df, name):
    try: df.to_csv(INPUT / name, index=False, encoding="utf-8-sig")
    except PermissionError: raise RuntimeError(f"input\\{name} 파일이 다른 프로그램(엑셀 등)에서 열려 있어 저장하지 못했습니다. 파일을 닫고 다시 저장하세요.")


def save_basins(basins):
    """화면에서 고친 유역 매개변수를 유역매개변수.csv에 반영(값이 바뀐 칸만 고치고 출처·비고 칸은 그대로 둠)"""
    df = _csv(BASIN_CSV)
    if df.empty: df = pd.DataFrame(columns=BASIN_COLS)
    for c in BASIN_COLS:
        if c not in df.columns: df[c] = ""
    names, changed = obs_names(), False
    for code, d in (basins or {}).items():
        code = str(code).strip()
        if not code or not d: continue
        m = df["지점코드"].astype(str).str.strip() == code
        if not m.any():
            row = {c: "" for c in df.columns}; row.update(지점코드=code, 지점명=names.get(code, ""))
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True); changed = True
            m = df["지점코드"].astype(str).str.strip() == code
        i = df.index[m][0]
        for k, col in _BCOL:
            v = d.get(k)
            if v in (None, ""): continue
            if not _same(df.at[i, col], v): df.at[i, col] = f"{float(v):.15g}"; changed = True
        src = str(d.get("source", "") or "").strip()
        if src and src != _src_of(df.loc[i]):
            df.at[i, "하천기본계획"] = src; df.at[i, "산정지점"] = ""; changed = True
    if changed: _write_table(df, BASIN_CSV)


def save_huff(h):
    """화면에서 고친 시간분포(이름·계수 7개)를 시간분포.csv 첫 줄에 반영"""
    coef = list(h.get("coef") or [])
    if len(coef) != 7: raise ValueError(f"시간분포 계수는 7개(a~g)여야 합니다(지금 {len(coef)}개).")
    df = _csv(HUFF_CSV)
    if df.empty: df = pd.DataFrame([{c: "" for c in HUFF_COLS}])
    for c in HUFF_COLS:
        if c not in df.columns: df[c] = ""
    changed = False
    if str(h.get("name", "")) != df.at[0, "이름"]: df.at[0, "이름"] = str(h.get("name", "")); changed = True
    for c, v in zip("abcdefg", coef):
        if not _same(df.at[0, c], v): df.at[0, c] = f"{float(v):.15g}"; changed = True
    if h.get("source") is not None and str(h["source"]) != df.at[0, "출처"]: df.at[0, "출처"] = str(h["source"]); changed = True
    if not df.at[0, "회귀식"]: df.at[0, "회귀식"] = HUFF_FORMULA; changed = True
    if changed: _write_table(df, HUFF_CSV)


def stations():
    out = {}
    for _, r in _csv("지점정보.csv").iterrows():
        code = r.get("지점코드", "").strip()
        if not code: continue
        out[code] = dict(name=r.get("지점명", code), wl=_codes(r.get("상류수위관측소", "")), rf=_codes(r.get("강우관측소", "")),
                         hms=r.get("HMS연계", "").strip().upper() in ("Y", "YES", "O", "1", "TRUE"),
                         warn={k: _num(r.get(f"{k}수위", "")) for k in ("관심", "주의", "경계", "심각")})
    return out


def save_warn(code, levels):
    p = INPUT / "지점정보.csv"; df = _csv("지점정보.csv")
    for k, v in levels.items():
        if f"{k}수위" not in df.columns: df[f"{k}수위"] = ""
        df.loc[df["지점코드"] == code, f"{k}수위"] = "" if v is None else f"{v:g}"
    df.to_csv(p, index=False, encoding="utf-8-sig")


def thiessen():
    """{지점코드: {강우관측소: 지배면적 km²}}, 관측소명"""
    out, names = {}, {}
    for _, r in _csv("티센계수.csv").iterrows():
        out.setdefault(r["지점코드"], {})[r["강우관측소"]] = float(r["지배면적_km2"])
        if r.get("강우관측소명"): names[r["강우관측소"]] = r["강우관측소명"]
    return out, names


def obs_names():
    """관측소명.csv → {관측소코드: 이름} (수위·강우 공통, 화면 표시용)"""
    return {r["관측소코드"].strip(): r["관측소명"].strip() for _, r in _csv("관측소명.csv").iterrows() if r.get("관측소코드", "").strip()}


def datum():
    """{관측소코드: [(시작, 끝, 자료영점, 기준영점), ...]} — 자료영점→기준영점으로 바꾸려면 (자료−기준)을 더한다"""
    out = {}
    for _, r in _csv("영점표고.csv").iterrows():
        out.setdefault(r["관측소코드"], []).append(
            (r.get("적용시작") or "1900-01-01", r.get("적용종료") or "2100-12-31", float(r["자료영점표고"]), float(r["기준영점표고"])))
    return out


def rating():
    """{관측소코드: [(h_lo, h_hi, a, b, c)]}  Q = a(h−b)^c, 수위는 기준영점 기준"""
    out = {}
    for _, r in _csv("수위유량곡선.csv").iterrows():
        out.setdefault(r["관측소코드"], []).append(tuple(float(r[k]) for k in ("수위하한", "수위상한", "a", "b", "c")))
    return {k: sorted(v) for k, v in out.items()}


def prob_rain():
    """{강우관측소: {재현기간: [지속기간별 mm]}}, 지속기간(분) 목록"""
    df = _csv("확률강우.csv")
    if df.empty: return {}, []
    durs = [c for c in df.columns if c.strip().isdigit()]
    out = {}
    for _, r in df.iterrows():
        out.setdefault(r["강우관측소"], {})[int(r["재현기간"])] = [float(r[d]) for d in durs]
    return out, [int(d) for d in durs]


# ───────────────────────── 관측자료 파일 ─────────────────────────
def code_of(path: Path):
    """파일 이름에서 관측소코드(7~8자리 숫자)를 찾는다: 2004635_wlList.csv, 영주시(월호교)(2004635)_2011….dat 모두 가능"""
    m = re.match(r"^(\d{7,8})(?!\d)", path.stem) or re.search(r"\((\d{7,8})\)", path.stem) or re.search(r"(?<!\d)(\d{7,8})(?!\d)", path.stem)
    return m.group(1) if m else None


def read_table(path: Path):
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    with open(path, "rb") as f: head = f.readline()
    sep = "#" if b"#" in head else ("\t" if b"\t" in head else ",")   # 홍수통제소 DB 내려받기(.dat)는 # 구분
    for enc in ("utf-8-sig", "cp949", "utf-8"):
        try: return pd.read_csv(path, encoding=enc, sep=sep, low_memory=False)
        except UnicodeDecodeError: continue
    raise ValueError(f"인코딩을 알 수 없습니다: {path.name}")


def _time_col(df):
    for c in df.columns:
        if any(k in str(c).lower() for k in ("시간", "일시", "time", "date", "ymdhm", "yyyymmdd")):
            return c
    for c in df.columns:      # 이름으로 못 찾으면 날짜로 읽히는 첫 열
        t = pd.to_datetime(df[c].astype(str).head(50), errors="coerce")
        if t.notna().mean() > 0.8: return c
    raise ValueError("시간 열을 찾지 못했습니다")


def _parse_time(s):
    s = s.astype(str).str.strip()
    if s.str.fullmatch(r"\d{12}").all():          # 202501010000 형식
        return pd.to_datetime(s, format="%Y%m%d%H%M", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def read_series(path: Path, kind: str) -> pd.Series:
    """관측 파일 1개 → 시계열(Series). kind: WL·WLraw·RF·Q"""
    df = read_table(path); tc = _time_col(df)
    cands = [c for c in df.columns if c != tc and not any(x in str(c).lower() for x in ("code", "코드", "unnamed", "관측소"))]
    pick = next((c for k in KEYS[kind] for c in cands if k in str(c).lower()), None)
    if pick is None:
        num = [c for c in cands if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.5]
        if not num: raise ValueError("값 열을 찾지 못했습니다")
        pick = num[0]
    s = pd.Series(pd.to_numeric(df[pick], errors="coerce").values, index=_parse_time(df[tc]))
    s = s[s.index.notna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def files():
    """INPUT 폴더의 관측자료 파일 목록 [(kind, code, path)]"""
    out = []
    for folder, kind in KINDS.items():
        d = INPUT / folder
        if not d.exists(): continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in DATA_EXT and code_of(p):
                out.append((kind, code_of(p), p))
    return out


def load_series(kind, code, shift=True, qc=True):
    """같은 관측소·종류의 파일이 여러 개면(월별 내려받기 등) 이어 붙인다. 겹치는 시각은 나중에 수정한 파일 값을 쓴다.
    강우(RF)는 연 합계 0인 해를 결측 처리하고, qc=True면 자료검토(강우)에서 수정한 값을 덮어쓴다."""
    ps = sorted([p for k, c, p in files() if k == kind and c == code], key=lambda p: p.stat().st_mtime)
    if not ps and kind == "Q":   # 유량 파일이 따로 없으면 수위 파일(홈페이지 양식)의 유량 열을 쓴다
        ps = sorted([p for k, c, p in files() if k == "WL" and c == code], key=lambda p: p.stat().st_mtime)
    if not ps: return None
    parts = []
    for p in ps:
        try: parts.append(read_series(p, kind))
        except ValueError: continue
    if not parts: return None
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if shift and kind in ("WL", "WLraw"): s = shift_series(code, s)
    if kind == "RF":
        s = rf_zero_years(s)
        if qc: s = rf_qc_apply(code, s)
    return s


def rf_qc_file(code): return ROOT / "results" / "qc" / f"{code}_rfqc.csv"
def rf_log_file(code): return ROOT / "results" / "qc" / f"{code}_rflog.csv"


def rf_qc_read(code):
    """자료검토(강우)에서 수정한 강수량(시각, mm/10분). 빈 값은 결측 처리"""
    p = rf_qc_file(code)
    return read_qc(p) if p.exists() else pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def rf_qc_apply(code, s: pd.Series):
    q = rf_qc_read(code)
    if len(q):
        s = s.copy(); ix = s.index.intersection(q.index)
        if len(ix): s.loc[ix] = q.reindex(ix).to_numpy(dtype=float)
    return s


def rf_qc_save(code, edits: pd.Series, drop_index=None):
    """edits(시각→수정값)를 기존 수정본에 합쳐 저장. drop_index의 시각은 수정본에서 빼서 원자료로 되돌림"""
    q = rf_qc_read(code)
    if drop_index is not None and len(q): q = q[~q.index.isin(drop_index)]
    if edits is not None and len(edits): q = pd.concat([q[~q.index.isin(edits.index)], edits.astype(float)])
    rf_qc_file(code).parent.mkdir(parents=True, exist_ok=True)
    q.sort_index().rename("강수량").to_frame().to_csv(rf_qc_file(code))


def rf_zero_years(s: pd.Series):
    """한 해 강우 합계가 0인 연도는 관측소 미운영(0으로 채워진 자료)으로 보고 결측 처리"""
    yr = s.groupby(s.index.year).agg(["sum", "count"])
    bad = yr[(yr["sum"] == 0) & (yr["count"] > 1000)].index
    if len(bad): s = s.where(~s.index.year.isin(bad))
    return s


def rf_zero_year_list(code):
    s = load_series("RF", code)
    if s is None: return []
    yr = s.groupby(s.index.year).count()
    return [int(y) for y, n in yr.items() if n == 0]


def interval_min(s: pd.Series):
    d = s.index.to_series().diff().dropna()
    return int(d.median() / pd.Timedelta("1min")) if len(d) else None


def describe(kind, code, path):
    """파일 점검 결과 1행: 기간, 간격, 자료수, 결측률, 중복시각, 음수·이상값"""
    raw = read_table(path); tc = _time_col(raw); t = _parse_time(raw[tc])
    s = read_series(path, kind); step = interval_min(s)
    full = pd.date_range(s.index.min(), s.index.max(), freq=f"{step}min") if step else s.index
    miss = 1 - s.notna().sum() / max(len(full), 1)
    bad = int((s < 0).sum()) if kind in ("RF", "Q") else int(((s < -5) | (s > 50)).sum())
    return dict(종류={"WL": "수위", "WLraw": "수위(비교용)", "RF": "강우", "Q": "유량"}[kind], 관측소=code, 파일=path.name,
                시작=f"{s.index.min():%Y-%m-%d}", 끝=f"{s.index.max():%Y-%m-%d}", 간격=f"{step}분" if step else "-",
                자료수=int(s.notna().sum()), 결측률=f"{miss*100:.1f}%", 중복시각=int(t.duplicated().sum()), 범위밖값=bad)


# ───────────────────────── 1시간 자료 만들기 ─────────────────────────
def shift_series(code, s: pd.Series, table=None):
    """수위를 기준영점(예: 2026)으로 변환"""
    table = datum() if table is None else table
    s = s.copy()
    for t0, t1, z_data, z_ref in table.get(code, []):
        end = pd.Timestamp(t1) + (pd.Timedelta("1D") if len(str(t1).strip()) <= 10 else pd.Timedelta("1min"))   # 날짜만 쓰면 그날 끝까지
        m = (s.index >= pd.Timestamp(t0)) & (s.index < end)
        s[m] = s[m] + (z_data - z_ref)
    return s


def to_hourly(s: pd.Series, kind):
    step = interval_min(s) or 60
    if step >= 60:
        return s.resample("1h").first() if kind != "RF" else s.resample("1h").sum(min_count=1)
    if kind == "RF":     # 10분 강우 → 해당 시각까지 1시간 합(구간 끝 시각 표기)
        return s.resample("1h", label="right", closed="right").sum(min_count=1)
    return s[s.index.minute == 0].resample("1h").first()   # 수위·유량: 정시값


def qc_override(code, s: pd.Series):
    """① 자료검토에서 저장한 수정자료(results/qc/관측소코드_qc.csv)가 있으면 그 시각의 값을 덮어쓴다"""
    p = ROOT / "results" / "qc" / f"{code}_qc.csv"
    if not p.exists(): return s
    q = read_qc(p); ix = s.index.intersection(q.index)
    s = s.copy()
    if len(ix): s.loc[ix] = q.reindex(ix).to_numpy(dtype=float)
    return s


def read_qc(p):
    """수위 수정본 파일(시각, 값) → float Series. 비어 있거나 형식이 달라도 안전하게 읽음(값이 비어 있으면 '제거'된 시각)"""
    try: d = pd.read_csv(p, index_col=0)
    except Exception: return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if d.shape[1] == 0 or len(d) == 0: return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    idx = pd.to_datetime(d.index, errors="coerce")
    v = pd.Series(pd.to_numeric(d.iloc[:, 0], errors="coerce").to_numpy(dtype=float), index=idx)
    return v[v.index.notna()]


def build_hourly(log=print):
    """INPUT 관측자료 → data/hourly.csv.gz (수위는 기준영점, 유역평균강우 포함) + 수위 10분 자료"""
    CACHE.mkdir(exist_ok=True); cols = {}
    pairs = {(k, c) for k, c, _ in files()} | {("Q", c) for k, c, _ in files() if k == "WL"}
    for kind, code in sorted(pairs):
        s = load_series(kind, code)
        if s is None or s.notna().sum() == 0: continue
        if kind in ("WL", "WLraw"):
            if kind == "WL": s = qc_override(code, s)
            if (interval_min(s) or 60) < 60:
                s.rename("WL").to_frame().to_csv(CACHE / f"wl10_{code}{'_raw' if kind == 'WLraw' else ''}.csv.gz")
        cols[f"{kind}_{code}"] = to_hourly(s, kind)
        log(f"{kind} {code}: {len(s):,}개")
    h = pd.DataFrame(cols).sort_index()
    h = h.reindex(pd.date_range(h.index.min().floor("h"), h.index.max().ceil("h"), freq="1h"))
    th, _ = thiessen()
    for target, w in th.items():           # 유역평균강우 (Thiessen)
        avail = [g for g in w if f"RF_{g}" in h]
        if avail:   # 결측 관측소는 나머지 관측소 가중치로 다시 나눔
            ww = pd.Series({g: w[g] for g in avail}); R = h[[f"RF_{g}" for g in avail]]
            num = (R.fillna(0) * ww.values).sum(axis=1); den = (R.notna() * ww.values).sum(axis=1)
            h[f"RF_basin_{target}"] = num / den.replace(0, np.nan)
    h.index.name = "time"; h.to_csv(CACHE / "hourly.csv.gz")
    stamp = {str(p): p.stat().st_mtime for _, _, p in files()}
    for n in ("영점표고.csv", "티센계수.csv", "지점정보.csv"):
        if (INPUT / n).exists(): stamp[n] = (INPUT / n).stat().st_mtime
    stamp["_target"] = str(settings().get("target", ""))
    (CACHE / "hourly_stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    log(f"완료: {h.index.min():%Y-%m-%d} ~ {h.index.max():%Y-%m-%d}, {len(h):,}시간, {h.shape[1]}개 열")
    return h


def is_stale():
    f = CACHE / "hourly_stamp.json"
    if not (CACHE / "hourly.csv.gz").exists() or not f.exists(): return True
    old = json.loads(f.read_text(encoding="utf-8"))
    now = {str(p): p.stat().st_mtime for _, _, p in files()}
    for n in ("영점표고.csv", "티센계수.csv", "지점정보.csv"):
        if (INPUT / n).exists(): now[n] = (INPUT / n).stat().st_mtime
    now["_target"] = str(settings().get("target", ""))
    qc = ROOT / "results" / "qc"
    if qc.exists():
        for p in list(qc.glob("*_qc.csv")) + list(qc.glob("*_rfqc.csv")):
            if p.stat().st_mtime > (CACHE / "hourly.csv.gz").stat().st_mtime: return True
    # 폴더를 복사·이동하면 수정시각이 1/1000초 단위로 달라질 수 있어 0.01초 이내 차이는 같은 것으로 본다
    if now.keys() != old.keys(): return True
    return any(abs(now[k] - old[k]) > 0.01 if isinstance(now[k], (int, float)) and isinstance(old[k], (int, float))
               else now[k] != old[k] for k in now)


def load_hourly():
    if is_stale(): build_hourly(log=lambda m: None)
    return pd.read_csv(CACHE / "hourly.csv.gz", index_col=0, parse_dates=True)


def load_wl10(code, raw=False):
    f = CACHE / f"wl10_{code}{'_raw' if raw else ''}.csv.gz"
    if is_stale(): build_hourly(log=lambda m: None)
    return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0] if f.exists() else None


# ───────────────────────── 유역평균강우(티센) 따로 계산 ─────────────────────────
def basin_rain_check(code):
    """유역평균강우 계산에 필요한 자료 점검. 반환: (계산 가능 여부, 부족한 자료 안내 목록, {관측소: 지배면적})"""
    th, names = thiessen(); w = th.get(str(code), {}); need = []
    if not w:
        need.append(f"티센계수.csv에 지점코드 {code} 행이 없습니다. 열 구성: 지점코드, 강우관측소, 강우관측소명, 지배면적_km2 "
                    "(하천기본계획 티센망 표나 GIS로 구한 관측소별 지배면적)")
        return False, need, w
    have = {c for k, c, _ in files() if k == "RF"}
    miss = [g for g in w if g not in have]
    for g in miss:
        need.append(f"강우 파일 없음: {names.get(g, g)} ({g}) → `input/강우/{g}_rfList.csv` "
                    "(홍수통제소 홈페이지 강우자료 내려받기 파일을 그대로 넣기)")
    return len(miss) < len(w), need, w


def basin_rain_calc(code, log=print):
    """티센 가중평균 유역평균강우(1시간, mm)를 관측소 강우 파일에서 바로 계산. 결측 관측소는 남은 면적으로 다시 나눔."""
    ok, need, w = basin_rain_check(code)
    if not ok: raise ValueError(" / ".join(need))
    cols = {}
    for g in w:
        s = load_series("RF", g)
        if s is None: log(f"{g}: 파일 없음(제외)"); continue
        cols[g] = to_hourly(s, "RF"); log(f"{g}: {s.index.min():%Y-%m-%d} ~ {s.index.max():%Y-%m-%d}")
    R = pd.DataFrame(cols).sort_index()
    ww = pd.Series({g: w[g] for g in R.columns})
    num = (R.fillna(0) * ww.values).sum(axis=1); den = (R.notna() * ww.values).sum(axis=1)
    out = pd.DataFrame({"유역평균강우_mm": (num / den.replace(0, np.nan)).round(3),
                        "자료있는_관측소수": R.notna().sum(axis=1), "자료있는_면적비율": (den / sum(w.values())).round(3)})
    out.index.name = "시간"
    return out


def basin_rain_10min(code):
    """10분 유역평균강우(티센, 결측 관측소는 남은 면적으로 다시 나눔). 티센 표가 없으면 지점정보 강우관측소 단순평균."""
    th, _ = thiessen(); w = th.get(str(code))
    if not w:
        w = {g: 1.0 for g in stations().get(str(code), {}).get("rf", [])}
    cols = {}
    for g in w:
        s = load_series("RF", g)
        if s is not None: cols[g] = s
    if not cols: return None
    R = pd.DataFrame(cols).sort_index(); ww = pd.Series({g: w[g] for g in R.columns})
    num = (R.fillna(0) * ww.values).sum(axis=1); den = (R.notna() * ww.values).sum(axis=1)
    return (num / den.replace(0, np.nan)).rename("rain")


def rain_events(r: pd.Series, dry_h=6, min_sum=10.0):
    """강우사상 목록: 무강우 dry_h시간 이상으로 나눔, 누적 min_sum mm 이상만. [(시작, 끝, 최대, 누적)]"""
    r = r.dropna(); wet = r[r > 0]
    if wet.empty: return []
    gap = wet.index.to_series().diff() > pd.Timedelta(hours=dry_h)
    out = []
    for _, g in wet.groupby(gap.cumsum()):
        tot = float(r.loc[g.index[0]:g.index[-1]].sum())
        if tot >= min_sum: out.append((g.index[0], g.index[-1], float(g.max()), round(tot, 1)))
    return out
