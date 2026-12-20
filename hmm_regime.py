"""HMM regime detection + regime-conditional allocation on SPY. Run: python3 hmm_regime.py"""
import os, json, warnings, time
import numpy as np, pandas as pd, yfinance as yf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
warnings.filterwarnings("ignore")
D = os.path.dirname(os.path.abspath(__file__)); os.chdir(D)
COST = 2e-4; FIRST_TEST_YEAR = 2005; SEED = 0
out = {}

# ---------- data ----------
def get(tk, f):
    if os.path.exists(f): return pd.read_csv(f, index_col=0, parse_dates=True)
    for i in range(2):
        try:
            d = yf.download(tk, start="2000-01-01", auto_adjust=True, progress=False)
            if len(d): d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]; d.to_csv(f); return d
        except Exception as e: print("retry", e); time.sleep(3)
    raise SystemExit("download failed")
spy = get("SPY", "spy_raw.csv"); vix = get("^VIX", "vix_raw.csv")
df = pd.DataFrame({"px": spy["Close"], "vix": vix["Close"]}).dropna()
df["r"] = np.log(df.px).diff() * 100            # daily log return, %
df["rv"] = np.log(df.r.rolling(20).std() + 1e-3)  # causal 20d realised vol feature
df = df.dropna()
out["data"] = dict(start=str(df.index[0].date()), end=str(df.index[-1].date()), n=len(df))

def feats(d, kind): return d[["r"]].values if kind == "ret" else d[["r", "rv"]].values
def fit(X, k, n_init=8):
    best = None
    for s in range(n_init):
        m = GaussianHMM(k, covariance_type="full", n_iter=300, tol=1e-4, random_state=SEED + s, min_covar=1e-4).fit(X)
        ll = m.score(X)
        if best is None or ll > best[0]: best = (ll, m)
    return best[1]
def nparams(k, d): return k * (k - 1) + (k - 1) + k * d + k * d * (d + 1) // 2
def order(m):  # state indices sorted by return variance ascending (0 = calm)
    return np.argsort([m.covars_[i][0, 0] for i in range(m.n_components)])
def filtered(m, X):  # forward algorithm only: P(state_t | x_1..t), no smoothing
    lf = m._compute_log_likelihood(X); T, k = lf.shape
    A = m.transmat_; a = np.zeros((T, k)); p = m.startprob_ * np.exp(lf[0] - lf[0].max()); a[0] = p / p.sum()
    for t in range(1, T):
        p = (a[t-1] @ A) * np.exp(lf[t] - lf[t].max()); a[t] = p / p.sum()
    return a
def describe(m):
    o = order(m); rows = []
    for rank, i in enumerate(o):
        dur = 1 / (1 - m.transmat_[i, i])
        rows.append(dict(state=rank, mean_pct_day=float(m.means_[i][0]), vol_pct_day=float(np.sqrt(m.covars_[i][0, 0])),
                         ann_vol_pct=float(np.sqrt(m.covars_[i][0, 0] * 252)), exp_duration_days=float(dur)))
    return rows, m.transmat_[np.ix_(o, o)].tolist()

# ---------- 1. full-sample fits, BIC/AIC ----------
sel = {}
for kind in ["ret", "ret+rv"]:
    X = feats(df, kind); d = X.shape[1]
    for k in [1, 2, 3, 4]:
        m = fit(X, k, 5); ll = m.score(X) * 1; p = nparams(k, d)
        sel[f"{kind}|k={k}"] = dict(loglik=ll, params=p, AIC=2*p-2*ll, BIC=p*np.log(len(X))-2*ll)
out["model_selection"] = sel
full = {}
for kind in ["ret", "ret+rv"]:
    for k in [2, 3]:
        m = fit(feats(df, kind), k); rows, T = describe(m)
        full[f"{kind}|k={k}"] = dict(states=rows, transmat_ordered_by_variance=T)
        if kind == "ret": full[f"{kind}|k={k}"]["model"] = m
out["full_sample_LOOKAHEAD_description_only"] = {a: {b: c for b, c in v.items() if b != "model"} for a, v in full.items()}
# smoothed labels (look-ahead) for chart
m2 = full["ret|k=2"]["model"]; o = order(m2); post = m2.predict_proba(df[["r"]].values)[:, o]
df["p_turb_smoothed"] = post[:, -1]

# ---------- 2. walk-forward ----------
def walk(kind, k):
    P = pd.Series(np.nan, index=df.index); log = []
    for y in range(FIRST_TEST_YEAR, df.index[-1].year + 1):
        tr = df[df.index.year < y]; te_idx = df.index.year == y
        if te_idx.sum() == 0: continue
        m = fit(feats(tr, kind), k, 5); o = order(m)
        # filter through train+test using parameters estimated on train only
        a = filtered(m, feats(df[df.index.year <= y], kind))[:, o]
        seg = a[-te_idx.sum():]; P[df.index[te_idx]] = seg[:, -1]   # P(highest-variance state)
        rows, T = describe(m)
        log.append(dict(year=y, calm_vol=rows[0]["vol_pct_day"], turb_vol=rows[-1]["vol_pct_day"],
                        turb_mean=rows[-1]["mean_pct_day"], calm_stay=T[0][0], turb_stay=T[-1][-1]))
    return P, pd.DataFrame(log)
WF = {}; logs = {}
for kind, k in [("ret", 2), ("ret", 3), ("ret+rv", 2)]:
    P, lg = walk(kind, k); WF[f"{kind}|k={k}"] = P; logs[f"{kind}|k={k}"] = lg
    lg.to_csv(f"refit_log_{kind.replace('+','_')}_k{k}.csv", index=False)
out["label_stability"] = {n: dict(
    turb_vol_min=float(l.turb_vol.min()), turb_vol_max=float(l.turb_vol.max()),
    calm_vol_min=float(l.calm_vol.min()), calm_vol_max=float(l.calm_vol.max()),
    turb_stay_min=float(l.turb_stay.min()), turb_stay_max=float(l.turb_stay.max()),
    refits=len(l), refits_turb_mean_negative=int((l.turb_mean < 0).sum()),
    refits_vol_ratio_lt_1_5=int((l.turb_vol / l.calm_vol < 1.5).sum())) for n, l in logs.items()}

# ---------- 3. strategies ----------
ret = np.exp(df.r / 100) - 1                       # simple daily return
ev = df.index >= f"{FIRST_TEST_YEAR}-01-01"
def run(expo):  # expo decided at close t, earned on t+1
    e = expo.shift(1).reindex(df.index).fillna(1.0); e = e[ev]
    turn = e.diff().abs().fillna(0); net = e * ret[ev] - turn * COST
    return net, e, turn
def stats(net, e, turn):
    eq = (1 + net).cumprod(); yrs = len(net) / 252
    dd = (eq / eq.cummax() - 1).min()
    def per(a, b):
        s = net[a:b]; return float((1 + s).prod() - 1)
    return dict(ann_return_pct=100*(eq.iloc[-1]**(1/yrs)-1), ann_vol_pct=100*net.std()*np.sqrt(252),
                sharpe=net.mean()/net.std()*np.sqrt(252), max_dd_pct=100*dd, avg_exposure_pct=100*e.mean(),
                turnover_per_year=turn.sum()/yrs, ret_2008_pct=100*per("2008-01-01","2008-12-31"),
                ret_2020_pct=100*per("2020-01-01","2020-12-31"), ret_2020_feb_mar_pct=100*per("2020-02-19","2020-03-23"),
                ret_2008_H2_pct=100*per("2008-06-01","2008-12-31"))
strat = {}
strat["Buy&Hold"] = run(pd.Series(1.0, index=df.index))
sma = (df.px > df.px.rolling(200).mean()).astype(float); sma[df.px.rolling(200).mean().isna()] = 1.0
strat["SMA200 (0/1)"] = run(sma)
for name, P in WF.items():
    for low in [0.0, 0.5]:
        for th in [0.5]:
            strat[f"HMM WF {name} thr={th} low={low}"] = run(pd.Series(np.where(P > th, low, 1.0), index=df.index))
# threshold chosen on PRIOR data only: each year pick from grid the one with best prior-years Sharpe (filtered probs from that prior-year walk)
def tuned(P, low=0.0, grid=(0.3, 0.5, 0.7)):
    ex = pd.Series(1.0, index=df.index)
    for y in range(FIRST_TEST_YEAR + 3, df.index[-1].year + 1):
        past = df.index.year < y; past &= P.notna().values
        best = max(grid, key=lambda t: (lambda n: n.mean()/n.std())((np.where(P[past].shift(1) > t, low, 1.0) * ret[past]).dropna()))
        m = df.index.year == y; ex[m] = np.where(P[m] > best, low, 1.0)
    return ex
strat["HMM WF ret|k=2 tuned-thr(prior data) low=0.0"] = run(tuned(WF["ret|k=2"]))
# look-ahead reference
strat["[LOOK-AHEAD] full-sample smoothed k=2 low=0.0"] = run(pd.Series(np.where(df.p_turb_smoothed > 0.5, 0.0, 1.0), index=df.index))
# evaluation window for tuned strategy starts 2008 -> report B&H/SMA on 2005+ (note in notes)
res = {n: stats(*v) for n, v in strat.items()}
out["strategies_2005_onward"] = res
tab = pd.DataFrame(res).T.round(2); tab.to_csv("results_table.csv"); print(tab.to_string())
# same-window comparison from 2008 for tuned
ev8 = df.index >= "2008-01-01"
def s8(v):
    net, e, t = v; net = net[ev8[ev]] if False else net[net.index >= "2008-01-01"]; return net.mean()/net.std()*np.sqrt(252)
out["sharpe_from_2008"] = {n: float(s8(v)) for n, v in strat.items()}
# bootstrap-ish check: Sharpe difference vs B&H, block bootstrap
rng = np.random.default_rng(0); bh = strat["Buy&Hold"][0]
def sd_ci(key):
    x = strat[key][0]; d = (x - bh).values; n = len(d); B = 21; out_ = []
    for _ in range(1000):
        st = rng.integers(0, n - B, n // B + 1); idx = (st[:, None] + np.arange(B)).ravel()[:n]
        xb, bb = x.values[idx], bh.values[idx]; out_.append(xb.mean()/xb.std()*np.sqrt(252) - bb.mean()/bb.std()*np.sqrt(252))
    return [float(np.percentile(out_, 5)), float(np.percentile(out_, 95))]
out["sharpe_diff_vs_BH_90pct_block_bootstrap"] = {k: sd_ci(k) for k in ["HMM WF ret|k=2 thr=0.5 low=0.0", "HMM WF ret|k=2 thr=0.5 low=0.5", "SMA200 (0/1)"]}
json.dump(out, open("results.json", "w"), indent=1, default=float)

# ---------- 4. charts ----------
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
ax[0].semilogy(df.index, df.px, color="#1f3b5c", lw=1)
turb = (df.p_turb_smoothed > 0.5).values
ax[0].fill_between(df.index, df.px.min(), df.px.max(), where=turb, color="#c0392b", alpha=.25, lw=0, label="turbulent (full-sample smoothed, look-ahead)")
P = WF["ret|k=2"]; wt = (P > 0.5).values
ax[1].fill_between(df.index, 0, 1, where=wt, color="#c0392b", alpha=.6, lw=0, step="mid"); ax[1].set_yticks([])
ax[1].set_title("Walk-forward filtered signal (turbulent if P>0.5), no look-ahead", fontsize=9)
ax[0].set_title("SPY with 2-state Gaussian HMM regimes"); ax[0].legend(loc="upper left", fontsize=8); ax[0].set_ylabel("SPY (log)")
plt.tight_layout(); plt.savefig("chart_regimes.png", dpi=130); plt.close()
plt.figure(figsize=(12, 5))
for n in ["Buy&Hold", "SMA200 (0/1)", "HMM WF ret|k=2 thr=0.5 low=0.0", "HMM WF ret|k=2 thr=0.5 low=0.5", "[LOOK-AHEAD] full-sample smoothed k=2 low=0.0"]:
    net = strat[n][0]; plt.semilogy((1 + net).cumprod(), label=n, lw=1, ls="--" if "LOOK" in n else "-")
plt.legend(fontsize=8); plt.title("Equity curves net of 2 bps costs, 2005 onward"); plt.tight_layout(); plt.savefig("chart_equity.png", dpi=130)
print(json.dumps({k: out[k] for k in ["data", "label_stability", "sharpe_from_2008", "sharpe_diff_vs_BH_90pct_block_bootstrap"]}, indent=1))
