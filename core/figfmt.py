"""그래프 날짜 표시를 숫자형(2026-11, 2026-11-19 03:00)으로 통일"""
import datetime as _dt, re
import numpy as np, pandas as pd

STOPS = [
    dict(dtickrange=[None, 86400000], value="%m-%d %H:%M"),          # 하루 미만 간격
    dict(dtickrange=[86400000, 2592000000], value="%Y-%m-%d"),       # 하루 ~ 한 달
    dict(dtickrange=[2592000000, 31536000000], value="%Y-%m"),       # 한 달 ~ 1년
    dict(dtickrange=[31536000000, None], value="%Y"),                # 1년 이상
]


def _is_date(v):
    if isinstance(v, (pd.Timestamp, np.datetime64, _dt.datetime, _dt.date)): return True
    return isinstance(v, str) and bool(re.match(r"^\d{4}-\d{2}-\d{2}", v))


def kdate(fig):
    """x축이 날짜인 그래프면 눈금·마우스 표시를 숫자형으로 바꾼다"""
    for tr in fig.data:
        x = getattr(tr, "x", None)
        if x is not None and len(x):
            if _is_date(x[0]):
                fig.update_xaxes(tickformatstops=STOPS, hoverformat="%Y-%m-%d %H:%M")
            break
    return fig
