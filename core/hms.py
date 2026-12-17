"""HEC-HMS 연계 (A안: GUI로 만든 기존 프로젝트에 연결 / 단일 유역은 create_project로 새로 만들기)
프로젝트 폴더만 지정하면 .hms·.basin·.met·.gage·.control·.run 파일과 소유역·강우계·Run 이름을 자동으로 찾는다.
실행 순서: 강우를 DSS에 기록 → 매개변수·기간 설정 → Jython 스크립트로 HMS 실행 → 결과 DSS에서 유량 읽기"""
import re, os, subprocess, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from . import config as C

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _hms_date(t): return f"{t.day} {MONTHS[t.month-1]} {t.year}"
def _read(p): return Path(p).read_text(encoding="utf-8", errors="replace")
def _write(p, s): Path(p).write_text(s, encoding="utf-8")


def _blocks(text, kind):
    return [m.strip() for m in re.findall(rf"^{kind}:\s*(.*?)\s*$", text, flags=re.M)]


def _block(text, kind, name):
    m = re.search(rf"^{kind}:\s*{re.escape(name)}\s*$(.*?)^End:", text, flags=re.M | re.S)
    if not m: raise KeyError(f"{kind}: {name} 블록을 찾지 못했습니다")
    return m


def _set_in_block(path, kind, name, key, value):
    text = _read(path); m = _block(text, kind, name); blk = m.group(1)
    pat = rf"^(\s+{re.escape(key)}:).*$"
    if not re.search(pat, blk, flags=re.M): return False
    blk2 = re.sub(pat, lambda g: f"{g.group(1)} {value}", blk, count=1, flags=re.M)
    _write(path, text[:m.start(1)] + blk2 + text[m.end(1):]); return True


def _get_in_block(path, kind, name, key):
    m = _block(_read(path), kind, name)
    r = re.search(rf"^\s+{re.escape(key)}:\s*(.*)$", m.group(1), flags=re.M)
    return r.group(1).strip() if r else None


# ───────────────────────── 프로젝트 자동 인식 ─────────────────────────
def inspect(project_dir=None):
    """프로젝트 폴더를 읽어 파일과 요소 이름을 돌려준다. 문제가 있으면 problems에 적는다."""
    raw = str(project_dir or C.SETTINGS.get("hms", {}).get("project_dir", "") or "").strip()
    d = Path(raw); info = dict(dir=raw, problems=[])
    if not raw:
        info["problems"].append("HEC-HMS 프로젝트가 아직 연결되지 않았습니다. ③에서 새로 만들거나 기존 프로젝트를 연결하세요."); return info
    if not d.exists():
        info["problems"].append(f"폴더가 없습니다: {d}"); return info
    hms = sorted(d.glob("*.hms"))
    if not hms:
        info["problems"].append("*.hms 파일이 없습니다(HEC-HMS 프로젝트 폴더인지 확인)"); return info
    info["hms"] = hms[0]; t = _read(hms[0])
    info["project"] = (_blocks(t, "Project") or [hms[0].stem])[0]
    # .hms 안에 각 모델의 파일명이 적혀 있음
    def files_of(kind):
        out = {}
        for name in _blocks(t, kind):
            m = _block(t, kind, name).group(1)
            f = re.search(r"^\s+File[Nn]ame:\s*(.*)$", m, flags=re.M)
            if f: out[name] = d / f.group(1).strip()
        return out
    info["basins"], info["mets"], info["controls"] = files_of("Basin"), files_of("Precipitation"), files_of("Control")
    runf = sorted(d.glob("*.run")); gagef = sorted(d.glob("*.gage"))
    info["run_file"] = runf[0] if runf else None; info["gage_file"] = gagef[0] if gagef else None
    info["runs"] = _blocks(_read(runf[0]), "Run") if runf else []
    info["gages"] = _blocks(_read(gagef[0]), "Gage") if gagef else []
    if not info["runs"]: info["problems"].append("Simulation Run이 없습니다(GUI에서 Run을 하나 만들어 주세요)")
    if not info["gages"]: info["problems"].append("강우 게이지가 없습니다(Time-Series Data에 Precipitation Gage를 Manual Entry로 추가)")
    # 선택된 Run이 쓰는 basin·met·control
    run = C.HMS_NAMES.get("run") or (info["runs"][0] if info["runs"] else "")
    info["run"] = run
    if run and runf:
        for k, key in (("basin", "Basin"), ("met", "Precip"), ("control", "Control")):
            info[k] = _get_in_block(runf[0], "Run", run, key)
        info["dss_out"] = _get_in_block(runf[0], "Run", run, "DSS File")
    if info.get("basin") in info["basins"]:
        b = _read(info["basins"][info["basin"]])
        info["subbasins"], info["sinks"] = _blocks(b, "Subbasin"), _blocks(b, "Sink")
        if len(info["subbasins"]) == 0: info["problems"].append("Basin 모델에 Subbasin이 없습니다")
        if len(info["sinks"]) == 0: info["problems"].append("Basin 모델에 Sink(유역 출구)가 없습니다")
    info["subbasin"] = C.HMS_NAMES.get("subbasin") or (info.get("subbasins") or [""])[0]
    info["sink"] = C.HMS_NAMES.get("sink") or (info.get("sinks") or [""])[0]
    info["gage"] = C.HMS_NAMES.get("gage") or (info["gages"] or [""])[0]
    if info["gage_file"] and info["gage"]:
        if not (_get_in_block(info["gage_file"], "Gage", info["gage"], "Pathname")
                or _get_in_block(info["gage_file"], "Gage", info["gage"], "DSS Pathname")):
            info["problems"].append(f"게이지 {info['gage']}에 DSS 경로가 없습니다(Manual Entry로 만들었는지 확인)")
    return info


def _need(info):
    if info["problems"]: raise RuntimeError(" / ".join(info["problems"]))
    return info


def exe_path():
    exe = Path(C.hms_exe())
    if exe.exists(): return exe
    for alt in ("HEC-HMS.cmd", "hec-hms.cmd", "HEC-HMS.bat", "hec-hms.sh"):
        if (exe.parent / alt).exists(): return exe.parent / alt
    return None


def find_installed():
    """C:\\Program Files\\HEC\\HEC-HMS 아래 설치된 버전 목록"""
    base = Path(r"C:\Program Files\HEC\HEC-HMS")
    return [str(p / "HEC-HMS.cmd") for p in sorted(base.glob("*")) if (p / "HEC-HMS.cmd").exists()] if base.exists() else []


# ───────────────────────── 매개변수·기간·강우 ─────────────────────────
def set_params(CN=None, Tc=None, R=None, base_q=None, recession=None, info=None):
    info = _need(info or inspect()); p = info["basins"][info["basin"]]; sb = info["subbasin"]; done = {}
    for key, v in [("Curve Number", CN), ("Time of Concentration", Tc), ("Storage Coefficient", R),
                   ("Recession Factor", recession)]:
        if v is not None: done[key] = _set_in_block(p, "Subbasin", sb, key, round(float(v), 4))
    if base_q is not None:
        for key in ("Initial Baseflow", "Initial Flow", "Initial Discharge"):
            if _set_in_block(p, "Subbasin", sb, key, round(float(base_q), 3)):
                done[key] = True; break
    return done


def get_params(info=None):
    info = _need(info or inspect()); p = info["basins"][info["basin"]]
    return {k: _get_in_block(p, "Subbasin", info["subbasin"], k) for k in
            ["Area", "LossRate", "Curve Number", "Transform", "Time of Concentration", "Storage Coefficient",
             "Baseflow", "Recession Factor"]}


def set_control(t0, t1, info=None):
    info = _need(info or inspect()); p = info["controls"][info["control"]]; t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    _set_in_block(p, "Control", info["control"], "Time Interval", 60)
    for k, v in [("Start Date", _hms_date(t0)), ("Start Time", t0.strftime("%H:%M")),
                 ("End Date", _hms_date(t1)), ("End Time", t1.strftime("%H:%M"))]:
        _set_in_block(p, "Control", info["control"], k, v)


def write_rain(rain: pd.Series, info=None):
    """rain: 1시간 유역평균강우(mm), index=구간 끝 시각"""
    from hecdss import HecDss, RegularTimeSeries
    info = _need(info or inspect()); g = info["gage_file"]; name = info["gage"]; d = Path(info["dir"])
    key = "Pathname" if _get_in_block(g, "Gage", name, "Pathname") else "DSS Pathname"
    fkey = "Filename" if _get_in_block(g, "Gage", name, "Filename") else "DSS File Name"
    f = _get_in_block(g, "Gage", name, fkey) or f"{info['project']}.dss"
    dss = Path(f) if os.path.isabs(f) else d / f
    parts = _get_in_block(g, "Gage", name, key).split("/"); parts[4] = ""; parts[5] = "1HOUR"; path = "/".join(parts)
    _set_in_block(g, "Gage", name, key, path)
    times = [t.to_pydatetime() for t in rain.index]
    ts = RegularTimeSeries.create(rain.fillna(0).values.astype(float), times=times, units="MM",
                                  data_type="PER-CUM", interval="1Hour", path=path)
    h = HecDss(str(dss)); h.put(ts); h.close()
    t0 = rain.index[0] - pd.Timedelta(hours=1); t1 = rain.index[-1]
    _set_in_block(g, "Gage", name, "Start Time", f"{_hms_date(t0)}, {t0:%H:%M}")
    _set_in_block(g, "Gage", name, "End Time", f"{_hms_date(t1)}, {t1:%H:%M}")
    return str(dss), path


# ───────────────────────── 새 프로젝트 만들기(단일 유역) ─────────────────────────
def set_area(area, info=None):
    info = _need(info or inspect())
    return _set_in_block(info["basins"][info["basin"]], "Subbasin", info["subbasin"], "Area", round(float(area), 3))


def path_problem(folder):
    """HEC-HMS·DSS가 못 여는 경로면 이유를 돌려준다(한글·공백·특수문자 경로, 웹앱 폴더 안)"""
    f = str(folder).strip()
    if not f: return "저장할 폴더를 입력하세요."
    if any(ord(ch) > 127 for ch in f):
        return "경로에 한글이 있으면 HEC-HMS와 DSS 파일이 열리지 않습니다. 영문 경로를 쓰세요(예: D:\\HMS_2004635)."
    if " " in f: return "경로에 띄어쓰기가 있으면 HEC-HMS 실행이 실패할 수 있습니다. 띄어쓰기 없는 영문 경로를 쓰세요."
    import re as _re
    if _re.fullmatch(r"[A-Za-z]:[\\/]?", f) or f in ("/", "\\"):
        return "드라이브 맨 위(D:\\ 등)에 바로 만들면 파일이 흩어집니다. 폴더 이름을 붙이세요(예: D:\\HMS_2004635)."
    pf = Path(f)
    if pf.is_absolute() and (pf.resolve() == C.ROOT.resolve() or C.ROOT.resolve() in pf.resolve().parents):
        return "웹앱 폴더 안에는 만들 수 없습니다. 별도 폴더를 쓰세요(예: D:\\HMS_2004635)."
    return ""


def create_project(folder, name, area, CN, Tc, R, recession=0.85, base_q=3.0, overwrite=False):
    """HEC-HMS 4.x 프로젝트(소유역 1개 + 출구 1개)를 파일로 만든다.
    손실 SCS CN · 변환 Clark · 기저유출 Recession · 강우 Specified Average(게이지 1개, 1시간) · Run 1개.
    만든 뒤에는 기존 프로젝트와 똑같이 쓴다(강우·기간·매개변수는 계산할 때마다 웹앱이 써 넣음)."""
    d = Path(folder); name = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or "HMS_Basin"
    bad = path_problem(d)
    if bad: raise ValueError(bad)
    if d.exists() and any(d.glob("*.hms")) and not overwrite:
        raise FileExistsError(f"이미 HMS 프로젝트가 있는 폴더입니다: {d} (덮어쓰기를 선택하거나 다른 폴더 지정)")
    d.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(); dt = f"     Last Modified Date: {_hms_date(now)}\n     Last Modified Time: {now:%H:%M:%S}\n"
    hdr = "     Version: 4.14\n     Filepath Separator: \\\n"
    files = {
        f"{name}.hms": f"Project: {name}\n     Description: web app generated\n{hdr}     DSS File Name: {name}.dss\n     Time Zone ID: Asia/Seoul\nEnd:\n\n"
                       f"Precipitation: Met 1\n     Filename: Met_1.met\n     Description: \n{dt}End:\n\n"
                       f"Basin: {name}\n     Filename: {name}.basin\n     Description: \n{dt}End:\n\n"
                       f"Control: C1\n     FileName: C1.control\n     Description: \nEnd:\n\n",
        f"{name}.basin": f"Basin: {name}\n{dt}{hdr}     Unit System: Metric\n     Missing Flow To Zero: No\n     Enable Flow Ratio: No\n"
                         f"     Compute Local Flow At Junctions: No\n     Unregulated Output Required: No\n\n     Enable Sediment Routing: No\nEnd:\n\n"
                         f"Subbasin: W1\n{dt}     Canvas X: 0.0\n     Canvas Y: 1000.0\n     Area: {float(area):.3f}\n     Downstream: Outlet\n\n"
                         f"     Discretization: None\n\n     Canopy: None\n     Allow Simultaneous Precip Et: No\n     Plant Uptake Method: None\n\n     Surface: None\n\n"
                         f"     LossRate: SCS\n     Percent Impervious Area: 0\n     Curve Number: {float(CN):.2f}\n\n"
                         f"     Transform: Clark\n     Clark Method: Specified\n     Time of Concentration: {float(Tc):.3f}\n     Storage Coefficient: {float(R):.3f}\n     Time Area Method: Default\n\n"
                         f"     Baseflow: Recession\n     Recession Factor: {float(recession):.3f}\n     Initial Baseflow: {float(base_q):.3f}\n     Threshold Flow to Peak Ratio: 0.2\nEnd:\n\n"
                         f"Sink: Outlet\n{dt}     Canvas X: 0.0\n     Canvas Y: 0.0\nEnd:\n\n"
                         "Basin Schematic Properties:\n     Draw Icons: Yes\n     Draw Icon Labels: Name\nEnd:\n",
        "Met_1.met": f"Meteorology: Met 1\n{dt}     Version: 4.14\n     Unit System: Metric\n     Set Missing Data to Default: No\n"
                     "     Precipitation Method: Specified Average\n     Air Temperature Method: None\n     Atmospheric Pressure Method: None\n"
                     "     Dew Point Method: None\n     Wind Speed Method: None\n     Shortwave Radiation Method: None\n     Longwave Radiation Method: None\n"
                     f"     Snowmelt Method: None\n     Evapotranspiration Method: No Evapotranspiration\n     Use Basin Model: {name}\nEnd:\n\n"
                     f"Precip Method Parameters: Specified Average\n{dt}     Allow Depth Override: No\nEnd:\n\n"
                     f"Subbasin: W1\n{dt}     Gage: P_W1\nEnd:\n",
        "C1.control": f"Control: C1\n{dt}     Version: 4.14\n     Start Date: 1 July 2030\n     Start Time: 00:00\n"
                      "     End Date: 3 July 2030\n     End Time: 00:00\n     Time Interval: 60\nEnd:\n",
        f"{name}.gage": f"Gage Manager: \n     Gage Manager: \n{hdr}End: \n\nGage: P_W1\n     Gage: P_W1\n     Gage Type: Precipitation\n{dt}"
                        "     Reference Height Units: Meters\n     Reference Height: 9.9999\n     Data Source Type: Manual Entry\n"
                        f"     Filename: {name}.dss\n     Pathname: //P_W1/PRECIP-INC//1HOUR/GAGE/\n     Variant: Variant-1\n"
                        "       Start Time: 1 July 2030, 00:00\n       End Time: 3 July 2030, 00:00\n     End Variant: Variant-1\nEnd: \n",
        f"{name}.run": f"Run: Run 1\n     Default Description: Yes\n     Log File: Run_1.log\n     DSS File: Run_1.dss\n     Is Save Spatial Results: No\n{dt}"
                       f"     Basin: {name}\n     Precip: Met 1\n     Control: C1\n     Time-Series Output: Save All\nEnd:\n\n",
    }
    for fn, txt in files.items(): (d / fn).write_text(txt, encoding="ascii", newline="\r\n")
    return dict(dir=str(d), project=name, files=list(files), run="Run 1", subbasin="W1", sink="Outlet", gage="P_W1")


# ───────────────────────── 실행·결과 ─────────────────────────
def _jy_str(s):  # Jython(파이썬2) 유니코드 안전 문자열
    return "u'" + "".join(c if ord(c) < 128 and c not in "\\'" else ("\\\\" if c == "\\" else f"\\u{ord(c):04x}") for c in s) + "'"


def run(info=None, timeout=300):
    info = _need(info or inspect()); exe = exe_path()
    if exe is None: raise FileNotFoundError(f"HEC-HMS 실행파일이 없습니다: {C.hms_exe()} (③ HMS 연결 화면에서 경로 지정)")
    script = Path(tempfile.gettempdir()) / "run_hms_webapp.py"
    script.write_text("from hms.model import Project\nfrom hms import Hms\n"
                      f"p = Project.open({_jy_str(str(info['hms']))})\n"
                      f"p.computeRun({_jy_str(info['run'])})\np.close()\nHms.shutdownEngine()\n", encoding="ascii")
    cmd = ["cmd", "/c", str(exe), "-s", str(script)] if os.name == "nt" else [str(exe), "-s", str(script)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(exe.parent))
    return (r.stdout or "") + (r.stderr or "")


def read_outflow(t0=None, t1=None, info=None):
    from hecdss import HecDss
    info = _need(info or inspect()); d = Path(info["dir"]); sink, run = info["sink"].upper(), info["run"].upper()
    cands = ([d / info["dss_out"]] if info.get("dss_out") else []) + \
        sorted(d.glob("*.dss"), key=lambda p: p.stat().st_mtime, reverse=True)
    for f in cands:
        if not f.exists(): continue
        h = HecDss(str(f))
        try:
            paths = [str(p) for p in h.get_catalog().uncondensed_paths]
            hit = [p for p in paths if f"/{sink}/FLOW/" in p.upper() and f"RUN:{run}" in p.upper()]
            if not hit: continue
            hit = [p for p in hit if "/1HOUR/" in p.upper()] or hit
            if t0 is not None:
                ym = pd.Timestamp(t0).strftime("%b%Y").upper(); hit = [p for p in hit if ym in p.upper()] or hit
            base = hit[0].split("/"); base[4] = ""; base = "/".join(base)
            ts = h.get(base, pd.Timestamp(t0).to_pydatetime(), pd.Timestamp(t1).to_pydatetime()) if t0 is not None else h.get(hit[0])
            s = pd.Series(np.asarray(ts.values, float), pd.to_datetime(ts.times))
            return s.where(s > -1e30).rename("Q_sim")
        finally:
            h.close()
    raise FileNotFoundError(f"결과 DSS에서 {info['sink']} 유량을 찾지 못했습니다(실행 로그 확인)")


def simulate(rain: pd.Series, CN, Tc, R, base_q, recession=None, t_end=None):
    """강우 1건을 HMS로 계산해 출구 유량 시계열과 실행 로그를 돌려준다"""
    info = _need(inspect())
    t0 = rain.index[0] - pd.Timedelta(hours=1); t1 = t_end or rain.index[-1]
    write_rain(rain, info); set_control(t0, t1, info)
    set_params(CN=CN, Tc=Tc, R=R, base_q=base_q, recession=recession, info=info)
    out = Path(info["dir"]) / info["dss_out"] if info.get("dss_out") else None
    log, q = "", None
    for attempt in range(3):          # 이전 결과가 남아 잘못 읽히지 않도록 결과 DSS를 지우고 실행, 실패하면 다시 시도
        if out is not None:
            try: out.unlink(missing_ok=True)
            except OSError: pass
        log = run(info)
        try:
            q = read_outflow(t0, t1, info); q = q[(q.index >= t0) & (q.index <= t1)]
            if q.notna().any(): break
        except Exception:
            q = None
        import time as _t; _t.sleep(1.5)
    if q is None or not q.notna().any():
        raise RuntimeError("HEC-HMS 계산 결과가 비어 있습니다(3회 시도). 실행 로그: " + log[-600:])
    return q, log


def test_run():
    """연결 테스트: 10시간 동안 시간당 10mm 강우로 한 번 계산"""
    idx = pd.date_range("2030-07-01 01:00", periods=48, freq="1h")
    rain = pd.Series(np.r_[np.full(10, 10.0), np.zeros(38)], idx)
    p = __import__("core.runs", fromlist=["x"]).current_params()
    return simulate(rain, p["CN"], p["Tc"], p["R"], 3.0)
