"""결과보고서 Word(DOCX) 저장.
report.py가 만든 블록(문단·표·그래프)을 Word 문서로 쓴다. 추가 패키지 없이 DOCX(XML)를 직접 만들고,
그래프는 matplotlib이 설치되어 있으면 그림(PNG)으로 넣는다(없으면 그 자리에 안내 문구)."""
import io, re, zipfile
from xml.sax.saxutils import escape
import numpy as np, pandas as pd

NAVY, BLUE, GRAY, LINE, HEAD, SOFT = "0F2A47", "1D5FA8", "64748B", "DCE3EC", "EAF1FA", "F3F6FA"
COLORWAY = ["#1D5FA8", "#D64545", "#2E9E6A", "#E8833A", "#7A5BC2", "#2BA3B5", "#B5832B", "#64748B"]
PAGE_W, PAGE_H, MARGIN = 11906, 16838, 1134          # A4, 여백 20 mm (단위: 1/20 pt)
TEXT_W = PAGE_W - 2 * MARGIN                          # 본문 폭 9638
EMU_PER_DXA = 635

NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')


# ───────────────────────── 글·문단 ─────────────────────────
def _x(t):
    """XML용 글자. 보고서 HTML용으로 이스케이프된 글자(&amp; 등)는 원래 글자로 되돌린다."""
    t = str(t).replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"').replace("&#x27;", "'").replace("&amp;", "&")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    return escape(t)


def _run(t, b=False, sz=None, color=None):
    rpr = ("<w:b/>" if b else "") + (f'<w:color w:val="{color}"/>' if color else "") + (f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>' if sz else "")
    parts = str(t).split("\n")
    body = "<w:br/>".join(f'<w:t xml:space="preserve">{_x(p)}</w:t>' for p in parts)
    return f"<w:r>{'<w:rPr>' + rpr + '</w:rPr>' if rpr else ''}{body}</w:r>"


def _p(t="", style=None, jc=None, b=False, sz=None, color=None, runs=None):
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + (f'<w:jc w:val="{jc}"/>' if jc else "")
    return f"<w:p>{'<w:pPr>' + ppr + '</w:pPr>' if ppr else ''}{runs if runs is not None else (_run(t, b, sz, color) if t != '' else '')}</w:p>"


# ───────────────────────── 표 ─────────────────────────
def _num(x):
    if isinstance(x, (int, np.integer)): return f"{x:,}"
    if pd.isna(x): return "-"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def _cell_text(v):
    """HTML 표(pandas to_html)와 같은 표시: 실수는 _num, 결측은 '-'"""
    if v is None: return "-"
    if isinstance(v, (float, np.floating)): return "-" if pd.isna(v) else _num(float(v))
    if isinstance(v, (int, np.integer, bool, np.bool_)): return str(v)
    try:
        if pd.isna(v): return "-"
    except (TypeError, ValueError): pass
    return str(v)


def _w(s):
    return sum(2 if ord(c) > 0x2E80 else 1 for c in str(s))


def _table(df, n=40):
    if df is None or len(df) == 0: return _p("자료 없음", "Note")
    df = df.head(n)
    cols = [str(c) for c in df.columns]
    rows = [[_cell_text(v) for v in r] for r in df.itertuples(index=False, name=None)]
    wide = len(cols) > 9
    sz = 14 if wide else 18                                  # 7 pt / 9 pt
    # 열 폭: 내용 길이에 비례(너무 좁거나 넓지 않게), 합계 = 본문 폭
    need = [max([_w(c)] + [_w(r[i]) for r in rows]) for i, c in enumerate(cols)]
    need = [min(max(x, 4), 40) for x in need]
    base = min(500, TEXT_W // len(cols)); spare = TEXT_W - base * len(cols); tot = sum(need)
    widths = [base + int(spare * x / tot) for x in need]
    widths[-1] += TEXT_W - sum(widths)
    bd = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="{LINE}"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:tblBorders>{bd}</w:tblBorders><w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:top w:w="28" w:type="dxa"/><w:left w:w="60" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/>'
           '<w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
           + "".join(f'<w:gridCol w:w="{x}"/>' for x in widths) + "</w:tblGrid>"]

    def tr(vals, head):
        cells = []
        for v, wd in zip(vals, widths):
            shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{HEAD}"/>' if head else ""
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{wd}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
                         + _p(style="TableText", jc="center", runs=_run(v, b=head, sz=sz, color=NAVY if head else None)) + "</w:tc>")
        trpr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if head else "") + "</w:trPr>"
        return f"<w:tr>{trpr}{''.join(cells)}</w:tr>"

    out.append(tr(cols, True))
    out += [tr(r, False) for r in rows]
    out.append("</w:tbl>")
    return "".join(out) + _p(style="AfterTable")


# ───────────────────────── 그래프(plotly → matplotlib PNG) ─────────────────────────
_MPL = None


def _mpl():
    """matplotlib과 한글 글꼴 준비(없으면 None)"""
    global _MPL
    if _MPL is None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib import font_manager as fm
            have = {f.name for f in fm.fontManager.ttflist}
            for name in ("Malgun Gothic", "맑은 고딕", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"):
                if name in have:
                    plt.rcParams["font.family"] = name; break
            plt.rcParams["axes.unicode_minus"] = False
            _MPL = plt
        except Exception:
            _MPL = False
    return _MPL or None


_DASH = {"dash": "--", "dot": ":", "dashdot": "-.", "longdash": (0, (8, 3)), "longdashdot": (0, (8, 3, 2, 3))}


def _color(c, i):
    if not c: return COLORWAY[i % len(COLORWAY)]
    m = re.match(r"rgba?\(([^)]+)\)", str(c))
    if m:
        v = [float(x) for x in m.group(1).split(",")]
        return tuple([x / 255 for x in v[:3]] + ([v[3]] if len(v) > 3 else []))
    return c


def _xvals(x):
    a = np.asarray(x)
    if a.dtype.kind == "M": return pd.to_datetime(a), True
    if a.dtype.kind == "O" and len(a):
        from .figfmt import _is_date
        if _is_date(a[0]): return pd.to_datetime(a), True
    return a, False


def _png(fig, h=380):
    plt = _mpl()
    if plt is None: return None
    import matplotlib.dates as mdates
    import matplotlib.transforms as mtr
    traces = [t for t in fig.data if getattr(t, "type", "") in ("scatter", "scattergl")]
    named = [t for t in traces if t.name and t.showlegend is not False]
    named_ids = {id(t) for t in named}
    many = len(named) > 8
    w_in = 6.6
    h_in = w_in * h / 980 * 1.2 + (0.25 * int(np.ceil(len(named) / 5)) if many else 0)
    f, ax = plt.subplots(figsize=(w_in, h_in), dpi=200)
    is_date, xs_all = False, []
    for i, t in enumerate(traces):
        if t.x is None or t.y is None: continue
        x, d = _xvals(t.x); is_date = is_date or d
        ln = t.line
        ax.plot(x, np.asarray(t.y, dtype=float), label=t.name if id(t) in named_ids else None, color=_color(ln.color, i),
                ls=_DASH.get(ln.dash, "-"), lw=(ln.width or 2) * 0.55, marker="o" if len(x) <= 3 else None, ms=3)
        if len(x): xs_all += [x[0], x[-1]]
    lay = fig.layout
    for sh in lay.shapes or []:
        if sh.type == "line" and sh.y0 is not None and sh.y0 == sh.y1 and str(sh.xref or "").endswith(("domain", "paper")):
            ax.axhline(sh.y0, color=_color(sh.line.color, 0) if sh.line else "#94A3B8", ls=_DASH.get(sh.line.dash if sh.line else None, ":"),
                       lw=(sh.line.width or 1) * 0.7 if sh.line else 0.7)
    blend = mtr.blended_transform_factory(ax.transAxes, ax.transData)
    for an in lay.annotations or []:
        if an.text and an.y is not None and str(an.xref or "").endswith(("domain", "paper")):
            ax.text(0.005, an.y, re.sub(r"<[^>]+>", "", an.text), transform=blend, fontsize=6.5, va="bottom", color="#475569")
    title = lay.title.text if lay.title else None
    if title: ax.set_title(title, loc="left", fontsize=9.5, color="#" + NAVY, fontweight="bold")
    if lay.xaxis and lay.xaxis.title and lay.xaxis.title.text: ax.set_xlabel(lay.xaxis.title.text, fontsize=8)
    if lay.yaxis and lay.yaxis.title and lay.yaxis.title.text: ax.set_ylabel(lay.yaxis.title.text, fontsize=8)
    if lay.yaxis and lay.yaxis.type == "log":
        from matplotlib.ticker import FuncFormatter
        ax.set_yscale("log"); g = FuncFormatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(g); ax.yaxis.set_minor_formatter(g)
    if is_date and xs_all:
        span = (max(xs_all) - min(xs_all)) / pd.Timedelta("1D")      # 기간(일)에 맞춰 눈금 간격·숫자형 날짜
        if span <= 1.5: loc, fmt = mdates.HourLocator(interval=3 if span <= 0.75 else 6), "%m-%d %H:%M"
        elif span <= 4: loc, fmt = mdates.HourLocator(byhour=[0, 12]), "%m-%d %H:%M"
        elif span <= 14: loc, fmt = mdates.DayLocator(interval=1 if span <= 8 else 2), "%m-%d"
        elif span <= 75: loc, fmt = mdates.DayLocator(interval=7), "%m-%d"
        elif span <= 900: loc, fmt = mdates.MonthLocator(interval=1 if span <= 240 else 3), "%Y-%m"
        else: loc, fmt = mdates.YearLocator(), "%Y"
        ax.xaxis.set_major_locator(loc); ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    ax.tick_params(labelsize=7, colors="#334155")
    ax.grid(True, color="#EDF1F6", lw=0.6); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_color("#" + LINE)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if named:
        if many:
            ax.legend(fontsize=5.5, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
        else:
            ax.legend(fontsize=7, ncol=min(len(named), 4), frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                      borderaxespad=0.2, handlelength=2.2)
    buf = io.BytesIO()
    f.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(f)
    return buf.getvalue()


def _png_size(b):
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


def _image(rid, n, png):
    pw, ph = _png_size(png)
    cx = TEXT_W * EMU_PER_DXA; cy = int(cx * ph / pw)
    max_cy = int((PAGE_H - 2 * MARGIN) * EMU_PER_DXA * 0.6)
    if cy > max_cy: cx, cy = int(cx * max_cy / cy), max_cy
    return ('<w:p><w:pPr><w:pStyle w:val="Figure"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{n}" name="그림 {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{n}" name="fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


# ───────────────────────── 문서 부품 ─────────────────────────
STYLES = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Malgun Gothic" w:hAnsi="Malgun Gothic" w:eastAsia="맑은 고딕" w:cs="Malgun Gothic"/>
<w:color w:val="1E293B"/><w:sz w:val="20"/><w:szCs w:val="20"/><w:lang w:val="en-US" w:eastAsia="ko-KR"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="80" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:before="0" w:after="120"/></w:pPr><w:rPr><w:b/><w:color w:val="{NAVY}"/><w:sz w:val="40"/><w:szCs w:val="40"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:pBdr><w:bottom w:val="single" w:sz="12" w:space="4" w:color="{BLUE}"/></w:pBdr>
<w:spacing w:before="360" w:after="160"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:color w:val="{NAVY}"/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="220" w:after="80"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:color w:val="{BLUE}"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Note"><w:name w:val="Note"/><w:basedOn w:val="Normal"/><w:rPr><w:color w:val="{GRAY}"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Box"><w:name w:val="Box"/><w:basedOn w:val="Normal"/>
<w:pPr><w:pBdr><w:left w:val="single" w:sz="24" w:space="8" w:color="{BLUE}"/></w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="{SOFT}"/>
<w:spacing w:before="120" w:after="120"/><w:ind w:left="200" w:right="120"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="AfterTable"><w:name w:val="After Table"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="12"/><w:szCs w:val="12"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Figure"><w:name w:val="Figure"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepLines/><w:spacing w:before="120" w:after="160"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="0"/><w:jc w:val="center"/></w:pPr><w:rPr><w:color w:val="94A3B8"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/>
<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>'''

SETTINGS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:defaultTabStop w:val="800"/>'
            '<w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting w:name="compatibilityMode" '
            'w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>')

FOOTER = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
          '<w:r><w:t xml:space="preserve">- </w:t></w:r><w:fldSimple w:instr=" PAGE "><w:r><w:t>1</w:t></w:r></w:fldSimple>'
          '<w:r><w:t xml:space="preserve"> -</w:t></w:r></w:p></w:ftr>')


def _package(body, images, title, made):
    ct = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
          '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
          '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
          '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
          '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
          '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
          '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
          '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            '</Relationships>')
    drels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
             '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
             '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>'
             '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
             + "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{fn}"/>'
                       for rid, fn, _ in images) + '</Relationships>')
    ts = made.strftime("%Y-%m-%dT%H:%M:%SZ")
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{_x(title)}</dc:title><dc:creator>HEC-HMS 연계 AI 홍수예측 웹앱</dc:creator>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{ts}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{ts}</dcterms:modified>'
            '</cp:coreProperties>')
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>HEC-HMS AI Webapp</Application></Properties>')
    sect = (f'<w:sectPr><w:footerReference w:type="default" r:id="rId3"/><w:pgSz w:w="{PAGE_W}" w:h="{PAGE_H}"/>'
            f'<w:pgMar w:top="{MARGIN}" w:right="{MARGIN}" w:bottom="{MARGIN}" w:left="{MARGIN}" w:header="567" w:footer="567" w:gutter="0"/></w:sectPr>')
    doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{body}{sect}</w:body></w:document>'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct); z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", doc); z.writestr("word/_rels/document.xml.rels", drels)
        z.writestr("word/styles.xml", STYLES); z.writestr("word/settings.xml", SETTINGS); z.writestr("word/footer1.xml", FOOTER)
        z.writestr("docProps/core.xml", core); z.writestr("docProps/app.xml", app)
        for _, fn, data in images: z.writestr(f"word/media/{fn}", data, compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


def build(title, made, chips, kpi_lead, kpi_items, sections):
    """sections: [(장 제목, 블록 목록), ...] → (DOCX 바이트, 넣지 못한 그래프 수)"""
    body, images, n_skip = [], [], 0
    body.append(_p(title, "Title"))
    body.append(_p(f"작성일 {made:%Y-%m-%d %H:%M} · HEC-HMS 연계 AI 홍수예측 통합 웹앱 자동 생성", "Note"))
    if chips: body.append(_p("   |   ".join(chips), b=True, sz=19, color=BLUE))
    if kpi_items:
        body.append(_p(kpi_lead, "Note"))
        body.append(_table(pd.DataFrame(kpi_items, columns=["핵심 결과", "값", "설명"])))
    body.append(_p("목차", "Heading2"))
    body += [_p(name, sz=19) for name, _ in sections]
    for name, blocks in sections:
        body.append(_p(name, "Heading1"))
        for b in blocks:
            k = b[0]
            if k == "p": body.append(_p(b[1]))
            elif k == "note": body.append(_p(b[1], "Note"))
            elif k == "h3": body.append(_p(b[1], "Heading2"))
            elif k == "box": body.append(_p(b[1], "Box"))
            elif k == "table": body.append(_table(b[1], b[2]))
            elif k == "fig":
                try: png = _png(b[1], b[2])
                except Exception: png = None
                if png:
                    rid = f"rId{10 + len(images)}"; images.append((rid, f"fig{len(images) + 1}.png", png))
                    body.append(_image(rid, len(images), png))
                else:
                    n_skip += 1
                    body.append(_p("(그래프: matplotlib 설치 후 포함됩니다. HTML 보고서를 참고하세요.)", "Note"))
    body.append(_p("HEC-HMS 연계 AI 홍수예측 통합 웹앱 · 자동 생성 보고서", "Note", jc="center"))
    return _package("".join(body), images, title, made), n_skip
