"""AI 수위예측 모형: 과거 lookback시간 입력 → lead시간 뒤 수위.
LSTM·GRU(PyTorch)와 MLP(scikit-learn)를 같은 함수로 학습하고, 학습·검증 손실 이력을 함께 돌려준다."""
import copy
import numpy as np, pandas as pd

FEATS = ["RF_mean", "RF_cum3", "RF_cum6", "Target"]
WARN_NAMES = ["관심", "주의", "경계", "심각"]


def windows(df, lookback=24, lead=3, feats=FEATS):
    X, y, t = [], [], []
    a = df[feats].values.astype(np.float32); tg = df["Target"].values.astype(np.float32)
    ok = ~np.isnan(a).any(axis=1)
    # 구간(관측/각 시나리오)이 섞이지 않도록 시간 연속성 + 시나리오 동일성 확인
    seg = (df.index.to_series().diff() != pd.Timedelta("1h")) | (df["scenario_id"] != df["scenario_id"].shift())
    seg_id = seg.cumsum().values
    for i in range(lookback, len(df) - lead + 1):
        j = i + lead - 1                       # 입력 마지막 시각(i-1)에서 lead시간 뒤
        if seg_id[i - lookback] != seg_id[j]: continue
        if not ok[i - lookback:i].all() or np.isnan(tg[j]): continue
        X.append(a[i - lookback:i]); y.append(tg[j]); t.append(df.index[j])
    if not X:
        return np.zeros((0, lookback, len(feats)), np.float32), np.zeros(0, np.float32), pd.DatetimeIndex([])
    return np.array(X), np.array(y), pd.DatetimeIndex(t)


def has_torch():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def backend():
    return "LSTM (PyTorch)" if has_torch() else "MLP (scikit-learn, PyTorch 미설치 시 대체)"




DEFAULT = dict(kind="LSTM", lookback=24, lead=3, hidden=32, layers=1, epochs=20, batch=256, lr=3e-3,
               val_ratio=0.2, norm="표준화(z-score)", w_peak=True, patience=5)


class _Scaler:
    def __init__(self, X, y, how):
        f = X.reshape(-1, X.shape[-1])
        if how.startswith("최소"):
            self.xa, self.xb = f.min(0), f.max(0) - f.min(0) + 1e-6
            self.ya, self.yb = y.min(), y.max() - y.min() + 1e-6
        else:
            self.xa, self.xb = f.mean(0), f.std(0) + 1e-6
            self.ya, self.yb = y.mean(), y.std() + 1e-6
    def x(self, X): return ((X - self.xa) / self.xb).astype(np.float32)
    def y(self, y): return ((y - self.ya) / self.yb).astype(np.float32)
    def inv(self, yn): return yn * self.yb + self.ya


def _split(n, ratio, seed):
    idx = np.random.default_rng(seed).permutation(n)
    nv = int(n * ratio)
    return idx[nv:], idx[:nv]


def _weights(y, w_peak):
    return (1 + 4 * (y > np.quantile(y, 0.99))).astype(np.float32) if w_peak else np.ones(len(y), np.float32)


def train(X, y, cfg=None, seed=0, log=print):
    """반환: (Trained 모형, 손실이력 DataFrame[epoch, 학습손실, 검증손실], (학습 인덱스, 검증 인덱스))"""
    c = {**DEFAULT, **(cfg or {})}
    if c["kind"] in ("LSTM", "GRU") and not has_torch():
        log("PyTorch가 없어 MLP로 대신 학습합니다(설치: 1_설치.bat)."); c["kind"] = "MLP"
    if c["kind"] == "MLP" and not has_torch():
        return _train_sklearn(X, y, c, seed, log)
    return _train_torch(X, y, c, seed, log)


def _build_net(kind, nf, lookback, H, L):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            if kind == "MLP":
                s.f = nn.Sequential(nn.Flatten(), nn.Linear(lookback * nf, H), nn.ReLU(), nn.Linear(H, H // 2), nn.ReLU(),
                                    nn.Linear(H // 2, 1))
            else:
                rnn = nn.LSTM if kind == "LSTM" else nn.GRU
                s.r = rnn(nf, H, num_layers=L, batch_first=True); s.o = nn.Linear(H, 1)
        def forward(s, x):
            if kind == "MLP": return s.f(x).squeeze(-1)
            h, _ = s.r(x); return s.o(h[:, -1]).squeeze(-1)
    return Net()


class Trained:
    """학습된 모형 1개: predict(X) → 수위. save/load로 파일 저장·재사용"""
    def __init__(self, kind, cfg, scaler, shape, state=None, sk=None):
        self.kind, self.cfg, self.sc, self.shape, self.state, self.sk = kind, cfg, scaler, shape, state, sk
        self._net = None
    def _torch_net(self):
        if self._net is None:
            self._net = _build_net(self.kind, self.shape[1], self.shape[0], int(self.cfg["hidden"]), int(self.cfg["layers"]))
            self._net.load_state_dict(self.state); self._net.eval()
        return self._net
    def predict(self, Xq):
        if len(Xq) == 0: return np.zeros(0)
        if self.sk is not None:
            return self.sc.inv(self.sk.predict(self.sc.x(Xq).reshape(len(Xq), -1)))
        import torch
        net = self._torch_net()
        with torch.no_grad():
            out = [net(torch.tensor(self.sc.x(Xq[b:b + 4096]))).numpy() for b in range(0, len(Xq), 4096)]
        return self.sc.inv(np.concatenate(out))
    def __getstate__(self):
        d = dict(self.__dict__); d["_net"] = None; return d


def save_models(path, models, meta):
    import pickle
    with open(path, "wb") as f: pickle.dump(dict(models=models, meta=meta), f)


def load_models(path):
    import pickle
    with open(path, "rb") as f: return pickle.load(f)


def _train_torch(X, y, c, seed, log):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    sc = _Scaler(X, y, c["norm"]); Xn, yn = sc.x(X), sc.y(y); w = _weights(y, c["w_peak"])
    tr, va = _split(len(Xn), c["val_ratio"], seed)
    net = _build_net(c["kind"], X.shape[-1], X.shape[1], int(c["hidden"]), int(c["layers"]))
    opt = torch.optim.Adam(net.parameters(), float(c["lr"]))
    Xt, yt, wt = torch.tensor(Xn), torch.tensor(yn), torch.tensor(w)

    def mse(idx):
        if len(idx) == 0: return float("nan")
        with torch.no_grad():
            out = []
            for b in range(0, len(idx), 4096):
                k = torch.tensor(idx[b:b + 4096]); out.append(((net(Xt[k]) - yt[k]) ** 2).mean().item() * len(k))
            return sum(out) / len(idx)

    hist, best, best_state, wait = [], np.inf, None, 0
    B = int(c["batch"])
    for ep in range(int(c["epochs"])):
        net.train(); perm = np.random.permutation(tr)
        for b in range(0, len(perm), B):
            k = torch.tensor(perm[b:b + B])
            loss = (wt[k] * (net(Xt[k]) - yt[k]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); lt, lv = mse(tr), mse(va)
        hist.append(dict(epoch=ep + 1, 학습손실=lt, 검증손실=lv)); log(f"epoch {ep+1}/{c['epochs']}  학습 {lt:.4f}  검증 {lv:.4f}")
        crit = lv if len(va) else lt
        if crit < best - 1e-5: best, best_state, wait = crit, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= int(c["patience"]): log(f"검증손실이 {wait}회 개선되지 않아 조기 종료"); break
    state = best_state if best_state is not None else net.state_dict()
    return Trained(c["kind"], c, sc, X.shape[1:], state=state), pd.DataFrame(hist), (tr, va)


def _train_sklearn(X, y, c, seed, log):
    """PyTorch가 없을 때: 입력창을 펼친 MLP. partial_fit으로 epoch마다 손실을 기록한다."""
    from sklearn.neural_network import MLPRegressor
    sc = _Scaler(X, y, c["norm"]); Xf = sc.x(X).reshape(len(X), -1); yn = sc.y(y)
    tr, va = _split(len(Xf), c["val_ratio"], seed)
    if c["w_peak"]:      # 첨두 가중: 상위 1% 표본을 4번 더 넣음
        hi = tr[y[tr] > np.quantile(y[tr], 0.99)]; tr_fit = np.r_[tr, np.repeat(hi, 4)]
    else:
        tr_fit = tr
    H = int(c["hidden"])
    m = MLPRegressor(hidden_layer_sizes=(H, max(H // 2, 4)), learning_rate_init=float(c["lr"]),
                     batch_size=int(c["batch"]), random_state=seed)
    rng = np.random.default_rng(seed)
    hist, best, best_m, wait = [], np.inf, None, 0
    for ep in range(int(c["epochs"])):
        p = rng.permutation(tr_fit)
        m.partial_fit(Xf[p], yn[p])
        lt = float(((m.predict(Xf[tr]) - yn[tr]) ** 2).mean())
        lv = float(((m.predict(Xf[va]) - yn[va]) ** 2).mean()) if len(va) else float("nan")
        hist.append(dict(epoch=ep + 1, 학습손실=lt, 검증손실=lv)); log(f"epoch {ep+1}/{c['epochs']}  학습 {lt:.4f}  검증 {lv:.4f}")
        crit = lv if len(va) else lt
        if crit < best - 1e-5: best, best_m, wait = crit, copy.deepcopy(m), 0
        else:
            wait += 1
            if wait >= int(c["patience"]): log(f"검증손실이 {wait}회 개선되지 않아 조기 종료"); break
    m = best_m or m
    return Trained("MLP", c, sc, X.shape[1:], sk=m), pd.DataFrame(hist), (tr, va)


def metrics(obs, sim):
    obs, sim = np.asarray(obs, float), np.asarray(sim, float); m = ~np.isnan(obs) & ~np.isnan(sim)
    o, s = obs[m], sim[m]
    if len(o) < 2: return dict(NSE=np.nan, R2=np.nan, RMSE=np.nan, 첨두오차=np.nan, 관측첨두=np.nan, 예측첨두=np.nan)
    nse = 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    r2 = np.corrcoef(o, s)[0, 1] ** 2
    return dict(NSE=round(float(nse), 3), R2=round(float(r2), 3), RMSE=round(float(np.sqrt(((o - s) ** 2).mean())), 3),
                첨두오차=round(float(s.max() - o.max()), 3), 관측첨두=round(float(o.max()), 2), 예측첨두=round(float(s.max()), 2))


def first_cross(s: pd.Series, level):
    hit = s[s >= level]
    return hit.index[0] if len(hit) else None


def warn_eval(obs: pd.Series, pred: pd.Series, levels: dict):
    """기준수위별 도달 여부와 최초 도달시각 오차(예측 − 관측, 시간). 음수면 예측이 먼저 도달."""
    rows = []
    for name, lv in levels.items():
        if lv is None or not np.isfinite(lv) or lv <= 0: continue
        to, tp = first_cross(obs, lv), first_cross(pred, lv)
        if to is None and tp is None: judge = "둘 다 미도달(정상)"
        elif to is not None and tp is not None: judge = "적중"
        elif to is not None: judge = "놓침"
        else: judge = "오경보"
        err = (tp - to) / pd.Timedelta("1h") if (to is not None and tp is not None) else np.nan
        rows.append({"단계": name, "기준수위(m)": lv, "관측 도달": "-" if to is None else f"{to:%m-%d %H시}",
                     "예측 도달": "-" if tp is None else f"{tp:%m-%d %H시}", "도달시각 오차(h)": err, "판정": judge})
    return pd.DataFrame(rows)
