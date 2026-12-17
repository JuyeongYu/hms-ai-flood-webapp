"""results 폴더 지점 관리 — 결과를 만든 지점을 기록하고, 지점이 바뀌면 이전 결과를 보관 폴더로 옮긴다."""
import shutil
from datetime import datetime
from . import config as C, inputs as I

TAG = "지점.txt"
KEEP = {"qc", TAG}          # qc는 파일 이름에 지점코드가 들어 있어 그대로 둠
SUBDIRS = ("scenarios", "models")


def owner():
    f = C.RESULTS / TAG
    return f.read_text(encoding="utf-8").strip() if f.exists() else None


def mark(code):
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / TAG).write_text(str(code), encoding="utf-8")


def _items():
    if not C.RESULTS.exists(): return []
    return [p for p in C.RESULTS.iterdir() if p.name not in KEEP and not p.name.startswith("보관_")]


def _has_files(paths):
    return any(p.is_file() or any(q.is_file() for q in p.rglob("*")) for p in paths)


def _ensure_dirs():
    for d in SUBDIRS: (C.RESULTS / d).mkdir(parents=True, exist_ok=True)


def switch(old, new):
    """old 지점 결과를 results/보관_<old>로 옮기고, results/보관_<new>가 있으면 되돌려 놓는다. 메시지 목록을 돌려준다."""
    msg = []
    items = _items()
    if old and _has_files(items):
        dst = C.RESULTS / f"보관_{old}"
        if dst.exists(): dst.rename(C.RESULTS / f"보관_{old}_{datetime.now():%Y%m%d_%H%M%S}")
        dst.mkdir(parents=True)
        for p in items: shutil.move(str(p), str(dst / p.name))
        msg.append(f"이전 지점({old}) 결과를 results/{dst.name}로 옮겼습니다.")
    else:
        for p in items:
            if p.is_dir(): shutil.rmtree(p, ignore_errors=True)
            else: p.unlink(missing_ok=True)
    src = C.RESULTS / f"보관_{new}"
    if src.exists():
        for p in src.iterdir(): shutil.move(str(p), str(C.RESULTS / p.name))
        src.rmdir(); msg.append(f"보관해 둔 {new} 지점 결과를 다시 불러왔습니다.")
    # HMS 프로젝트도 지점별로 기억해 두었다가 바꿔 끼움
    st_ = I.settings(); hs = st_.setdefault("hms", {}); by = hs.setdefault("by_target", {})
    keys = ("project_dir", "run", "subbasin", "sink", "gage", "auto")
    if old and hs.get("project_dir"): by[str(old)] = {k: hs.get(k) for k in keys}
    if str(new) in by:
        hs.update(by[str(new)]); msg.append(f"{new} 지점 HMS 프로젝트로 연결을 바꿨습니다: {hs['project_dir']}")
    elif old and hs.get("project_dir"):
        for k in keys: hs.pop(k, None)
        msg.append("새 지점용 HMS 프로젝트가 아직 없습니다. 3 HMS 연결·보정에서 만들거나 연결하세요.")
    I.save_settings(st_); C.reload()
    _ensure_dirs(); mark(new)
    return msg


def sync():
    """현재 대상 지점과 results 지점이 다르면 전환. 처음 실행이면 기록만 한다."""
    cur, own = C.target(), owner()
    if own is None: mark(cur); _ensure_dirs(); return []
    if own != cur: return switch(own, cur)
    _ensure_dirs(); return []


def reset_progress():
    """진행 현황 초기화: results의 현재 결과(자료검토 수정본 포함)를 results/보관_초기화_<시각>으로 옮긴다(삭제하지 않음)."""
    items = [p for p in C.RESULTS.iterdir() if p.name != TAG and not p.name.startswith("보관_")] if C.RESULTS.exists() else []
    if not _has_files(items):
        _ensure_dirs(); return None
    dst = C.RESULTS / f"보관_초기화_{datetime.now():%Y%m%d_%H%M%S}"; dst.mkdir(parents=True)
    for p in items: shutil.move(str(p), str(dst / p.name))
    stamp = I.CACHE / "hourly_stamp.json"          # 자료검토 수정본이 빠졌으니 1시간 자료를 다시 만들도록
    if stamp.exists(): stamp.unlink()
    _ensure_dirs()
    return dst.name
