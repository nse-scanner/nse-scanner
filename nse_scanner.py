#!/usr/bin/env python3
"""
NSE Stock Scanner (Daily timeframe) - Indian market
----------------------------------------------------
Data   : yfinance (NSE tickers end with .NS, BSE with .BO)
Checks : EMA trend, RSI, MACD, Supertrend, ADX, ATR, Bollinger, RVOL
Patterns: Breakout/Breakdown, Cup & Handle, Double Bottom/Top, 52-week high
Output : scan_results.csv + scan_report.html (+ optional Claude explanation, Telegram)

Install : pip install yfinance pandas numpy requests
Run     : python nse_scanner.py                 (Nifty 50 list below, daily + weekly)
          python nse_scanner.py --index nifty750 --tf weekly
          python nse_scanner.py --index smallcap250   (NSE Smallcap 250; nifty500, midsmallcap400, midcap150 bhi chalta hai)
          python nse_scanner.py --file my.txt   (your own watchlist, one symbol per line)
          python nse_scanner.py --demo          (fake data, to test the logic offline)
Optional: set env ANTHROPIC_API_KEY  -> Hinglish explanation for top stocks
          set env TG_TOKEN, TG_CHAT_ID -> Telegram alert

Disclaimer: sirf analysis tool hai, investment advice nahi. Backtest zaroor karein.
"""
import argparse, os, sys, json, datetime as dt
import numpy as np
import pandas as pd

# Nifty 50 list badalti rehti hai - apni watchlist file se override kar sakte hain.
NIFTY50 = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL
BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HINDALCO
HINDUNILVR ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC
ONGC POWERGRID RELIANCE SBILIFE SBIN SHRIRAMFIN SUNPHARMA TCS TATACONSUM TATASTEEL TECHM TITAN
TRENT ULTRACEMCO WIPRO""".split()


# ------------------------------------------------------- timeframe settings
TF = {  # daily aur weekly candles ke liye pattern ke size alag hote hain
    "daily":  dict(min_bars=210, brk=20, cup_lb=130, cup_leg=12, h_min=3, h_max=25, dbl_look=100, dbl_min=12,
                   dbl_max=60, dbl_recent=25, y=252, sr=250, bpd=1.0, label="2-6 hafte (swing)"),
    "weekly": dict(min_bars=100, brk=10, cup_lb=65, cup_leg=6, h_min=2, h_max=10, dbl_look=52, dbl_min=6,
                   dbl_max=30, dbl_recent=12, y=52, sr=104, bpd=0.2, label="2-6 mahine (weekly swing)"),
}
CFG = dict(TF["daily"])
def set_tf(name): CFG.clear(); CFG.update(TF[name])

def session_fraction(ts):
    """Market chalte waqt aaj ki candle adhoori hoti hai; volume ko poore din ke hisaab se scale karne ke liye."""
    ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    if pd.Timestamp(ts).date() != ist.date(): return 1.0
    mins = ist.hour * 60 + ist.minute - (9 * 60 + 15)
    return 1.0 if mins >= 375 or mins < 0 else max(mins / 375, 0.15)

def to_weekly(d):
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()


# ----------------------------------------------------------------- indicators
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def adx(df, n=14):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()

def supertrend_dir(df, n=10, mult=3.0):
    a = atr(df, n)
    hl2 = (df.High + df.Low) / 2
    ub, lb = (hl2 + mult * a).values, (hl2 - mult * a).values
    c = df.Close.values
    fu, fl, d = ub.copy(), lb.copy(), np.ones(len(df))
    for i in range(1, len(df)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if d[i - 1] == 1:
            d[i] = -1 if c[i] < fl[i] else 1
        else:
            d[i] = 1 if c[i] > fu[i] else -1
    return pd.Series(d, index=df.index)

def add_indicators(df):
    df = df.copy()
    c = df.Close
    for n in (9, 21, 50, 200): df[f"EMA{n}"] = ema(c, n)
    df["RSI"] = rsi(c)
    m = ema(c, 12) - ema(c, 26)
    df["MACD"], df["MACDsig"] = m, ema(m, 9)
    df["ATR"] = atr(df)
    df["ADX"] = adx(df)
    df["ST"] = supertrend_dir(df)
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    df["BBu"], df["BBl"] = mid + 2 * sd, mid - 2 * sd
    df["BBwidth"] = (df.BBu - df.BBl) / mid
    df["RVOL"] = df.Volume / df.Volume.rolling(20).mean().shift()
    return df


# ------------------------------------------------------------------- patterns
def pivots(x, w=5, kind="low"):
    out = []
    for i in range(w, len(x) - w):
        seg = x[i - w:i + w + 1]
        if (kind == "low" and x[i] == seg.min()) or (kind == "high" and x[i] == seg.max()):
            out.append(i)
    return out


def support_resistance(df, look=250, w=5, tol=0.015):
    """Swing highs/lows ko cluster karke sabse paas ka Support (neeche) aur Resistance (upar) nikalta hai."""
    d = df.tail(look)
    hi, lo = d.High.values, d.Low.values
    pts = sorted([hi[i] for i in pivots(hi, w, "high")] + [lo[i] for i in pivots(lo, w, "low")])
    clusters = []
    for v in pts:
        if clusters and abs(v - np.mean(clusters[-1])) / np.mean(clusters[-1]) <= tol: clusters[-1].append(v)
        else: clusters.append([v])
    lv = [np.mean(c) for c in clusters]
    close = float(df.Close.iloc[-1])
    sup = [x for x in lv if x < close * 0.995]
    res = sorted(x for x in lv if x > close * 1.005)
    s1 = max(sup) if sup else float(d.Low.min())
    r1 = res[0] if res else None
    r2 = res[1] if len(res) > 1 else None
    return s1, r1, r2

def breakout(df, look=None):
    look = look or CFG['brk']
    prev = df.iloc[-look - 1:-1]
    last = df.iloc[-1]
    res, sup = prev.High.max(), prev.Low.min()
    if last.Close > res and last.RVOL >= 1.5: return "BREAKOUT", f"{look}-bar high {res:.1f} ke upar close, volume {last.RVOL:.1f}x"
    if last.Close < sup and last.RVOL >= 1.5: return "BREAKDOWN", f"{look}-bar low {sup:.1f} ke neeche close, volume {last.RVOL:.1f}x"
    return None, ""

def cup_handle(df, lookback=None):
    lookback = lookback or CFG['cup_lb']
    c = df.Close.values[-lookback:]
    n = len(c)
    if n < lookback: return None, ""
    li = int(np.argmax(c[:n // 2])); lp = c[li]
    bi = li + int(np.argmin(c[li:n - 8])); bp = c[bi]
    ri = bi + int(np.argmax(c[bi:])); rp = c[ri]
    depth = (lp - bp) / lp
    hlen = n - 1 - ri
    if not (0.12 <= depth <= 0.40): return None, ""
    if bi - li < CFG['cup_leg'] or ri - bi < CFG['cup_leg']: return None, ""
    if abs(rp - lp) / lp > 0.05: return None, ""
    if not (CFG['h_min'] <= hlen <= CFG['h_max']): return None, ""
    hmin = c[ri:].min()
    pull = (rp - hmin) / rp
    if not (0.02 <= pull <= 0.15) or hmin < bp + 0.5 * (rp - bp): return None, ""
    rim = max(lp, rp)
    if c[-1] > rim: return "CUP&HANDLE BREAKOUT", f"rim {rim:.1f} ke upar, cup depth {depth*100:.0f}%"
    if c[-1] >= rim * 0.97: return "CUP&HANDLE (ready)", f"rim {rim:.1f} ke paas, breakout ka wait"
    return None, ""

def double_bottom_top(df, look=None):
    look = look or CFG['dbl_look']
    c = df.Close.values[-look:]
    lo, hi = pivots(c, 4, "low"), pivots(c, 4, "high")
    if len(lo) >= 2:
        a, b = lo[-2], lo[-1]
        if CFG['dbl_min'] <= b - a <= CFG['dbl_max'] and abs(c[a] - c[b]) / c[a] < 0.03:
            neck = c[a:b + 1].max()
            if neck > c[a] * 1.05 and c[-1] > neck and b > len(c) - CFG['dbl_recent']:
                return "DOUBLE BOTTOM", f"neckline {neck:.1f} ke upar"
    if len(hi) >= 2:
        a, b = hi[-2], hi[-1]
        if CFG['dbl_min'] <= b - a <= CFG['dbl_max'] and abs(c[a] - c[b]) / c[a] < 0.03:
            neck = c[a:b + 1].min()
            if neck < c[a] * 0.95 and c[-1] < neck and b > len(c) - CFG['dbl_recent']:
                return "DOUBLE TOP", f"neckline {neck:.1f} ke neeche"
    return None, ""


# --------------------------------------------------------------------- scoring
def analyse(sym, raw, tf="daily"):
    set_tf(tf)
    if raw is None or len(raw) < CFG['min_bars']: return None
    df = add_indicators(raw.dropna())
    if tf == "daily":
        fr = session_fraction(df.index[-1])
        if fr < 1: df.loc[df.index[-1], "RVOL"] = df.RVOL.iloc[-1] / fr
    L, P = df.iloc[-1], df.iloc[-2]
    score, notes, patterns = 0, [], []

    if L.Close > L.EMA50 > L.EMA200: score += 2; notes.append("EMA50>EMA200, uptrend")
    elif L.Close < L.EMA50 < L.EMA200: score -= 2; notes.append("downtrend")
    if L.EMA9 > L.EMA21: score += 1
    else: score -= 1
    if L.MACD > L.MACDsig: score += 1
    else: score -= 1
    if L.ST == 1: score += 1
    else: score -= 1
    if L.ADX > 25: notes.append(f"ADX {L.ADX:.0f} (trend strong)")
    if L.RSI > 70: notes.append(f"RSI {L.RSI:.0f} overbought")
    elif L.RSI < 30: notes.append(f"RSI {L.RSI:.0f} oversold")
    elif 50 < L.RSI <= 70: score += 1
    if L.RVOL >= 1.5: notes.append(f"volume {L.RVOL:.1f}x")
    if L.BBwidth <= df.BBwidth.tail(120).quantile(0.15): notes.append("Bollinger squeeze (breakout ban sakta hai)")
    hi52 = df.High.tail(CFG['y']).max()
    if L.Close >= 0.97 * hi52: score += 1; notes.append("52-week high ke paas")

    confirmed = forming = bear = False
    for fn in (breakout, cup_handle, double_bottom_top):
        name, why = fn(df)
        if name:
            patterns.append(f"{name} ({why})")
            bullish = ("BREAKOUT" in name and "DOWN" not in name) or "BOTTOM" in name or "CUP" in name
            score += 3 if bullish else -3
            if bullish:
                if "ready" in name: forming = True
                else: confirmed = True
            else: bear = True
    status = "Confirmed ▲" if confirmed else "Forming" if forming else "Breakdown ▼" if bear else "-"
    conf = 0  # 0-100, mechanical quality score (probability nahi)
    if confirmed or forming:
        conf = 35 if confirmed else 20
        conf += 15 if L.RVOL >= 1.5 else 8 if L.RVOL >= 1.0 else 0
        conf += 15 if L.Close > L.EMA50 > L.EMA200 else 0
        conf += 10 if L.ADX > 20 else 0
        conf += 10 if 50 < L.RSI <= 70 else 5 if 70 < L.RSI <= 80 else 0
        conf += 5 if L.MACD > L.MACDsig else 0
        conf += 10 if L.Close >= 0.97 * hi52 else 0
        conf = min(conf, 100)

    bias = "BULLISH" if score >= 4 else "BEARISH" if score <= -3 else "NEUTRAL"
    atr_v = L.ATR
    s1, r1, r2 = support_resistance(df, look=CFG['sr'])
    sig = float(np.log(df.Close).diff().tail(CFG['y']).std())
    def rng(days):  # +-1 sigma range (random-walk assumption), ~68% probability
        lo, hi = L.Close * np.exp(-sig * np.sqrt(days * CFG['bpd'])), L.Close * np.exp(sig * np.sqrt(days * CFG['bpd']))
        return f"{lo:.0f} - {hi:.0f}"
    bull = bias == "BULLISH"
    # ---- buy price / zone, stop loss, sell target (sab ATR + support/resistance ke formula se)
    action, zone, E = "WAIT", "-", None
    if bull:
        if confirmed:
            E, action = float(L.Close), "BUY (breakout; chase mat karo)"
            zone = f"{L.Close - 0.5 * atr_v:.0f} - {L.Close:.0f}"
        elif forming and r1:
            E, action = r1 * 1.002, "BUY ABOVE trigger (volume ke saath)"
            zone = f"above {E:.0f}"
        else:
            E = float(min(L.Close, L.EMA21))
            lo_z = max(s1, E - 1.0 * atr_v)
            if lo_z >= E: lo_z = E - 0.5 * atr_v
            action = "BUY ON DIP"
            zone = f"{lo_z:.0f} - {E:.0f}"
        sl = E - 1.5 * atr_v
        if E - 3 * atr_v <= s1 < E: sl = min(sl, s1 - 0.5 * atr_v)
        tgt = E + 2 * (E - sl)
        if r1 and r1 < tgt: notes.append(f"target se pehle resistance {r1:.0f} par rukawat ho sakti hai")
    elif bias == "BEARISH":
        action, zone = "AVOID / SELL", f"exit agar {s1:.0f} ke neeche close ho"
    return dict(Action=action, BuyZone=zone, Symbol=sym, TF=tf, Status=status, Confidence=conf, Close=round(L.Close, 2), Score=score, Bias=bias,
                Patterns=" | ".join(patterns) or "-", RSI=round(L.RSI, 1), ADX=round(L.ADX, 1),
                RVOL=round(L.RVOL, 2),
                RefSL=round(sl, 1) if bull else "-",
                RefTarget=round(tgt, 1) if bull else "-",
                Support=round(s1, 1), Resistance1=round(r1, 1) if r1 else "52w high ke paas (upar resistance nahi)",
                Resistance2=round(r2, 1) if r2 else "-",
                TargetTime=CFG["label"] if bull else "-",
                Range1M=rng(21) if bull else "-", Range3M=rng(63) if bull else "-", Range12M=rng(252) if bull else "-",
                Notes="; ".join(notes))



LABEL = {"nifty50": "Nifty 50", "next50": "Next 50", "midcap150": "Midcap 150", "smallcap50": "Smallcap 50",
         "smallcap100": "Smallcap 100", "smallcap250": "Smallcap 250", "smallcap500": "Smallcap 500", "microcap250": "Microcap 250",
         "nifty500": "Nifty 500", "midsmallcap400": "MidSmallcap 400", "nifty750": "Nifty 750", "all": "All NSE"}

INDEX_FILES = {  # NSE ki official constituent CSV files
    "nifty50": "ind_nifty50list.csv", "next50": "ind_niftynext50list.csv",
    "midcap150": "ind_niftymidcap150list.csv", "smallcap50": "ind_niftysmallcap50list.csv",
    "smallcap100": "ind_niftysmallcap100list.csv", "smallcap250": "ind_niftysmallcap250list.csv",
    "smallcap500": "ind_niftysmallcap500list.csv",
    "microcap250": "ind_niftymicrocap250_list.csv", "nifty500": "ind_nifty500list.csv",
    "midsmallcap400": "ind_niftymidsmallcap400list.csv",
}

def load_index(name):
    """NSE se index ki latest stock list download karta hai (Colab / apne PC se, internet chahiye)."""
    import io, requests
    if name == "all":  # NSE ke saare EQ-series stocks
        for base in ("https://nsearchives.nseindia.com/content/equities/", "https://archives.nseindia.com/content/equities/"):
            try:
                r = requests.get(base + "EQUITY_L.csv", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.ok and "SYMBOL" in r.text[:300].upper():
                    return read_symbols_csv(io.StringIO(r.text))
            except Exception:
                pass
        sys.exit("NSE ki poori list download nahi hui. NSE site se 'EQUITY_L.csv' download karke "
                 "lists/all.csv naam se repo mein upload karein, ya --csv se chalayein.")
    if name == "nifty750":  # Nifty 500 + Microcap 250
        return list(dict.fromkeys(load_index("nifty500") + load_index("microcap250")))
    f = INDEX_FILES[name]
    hdr = {"User-Agent": "Mozilla/5.0"}
    for base in ("https://nsearchives.nseindia.com/content/indices/", "https://niftyindices.com/IndexConstituent/",
                 "https://archives.nseindia.com/content/indices/"):
        try:
            r = requests.get(base + f, headers=hdr, timeout=30)
            if r.ok and "Symbol" in r.text[:500]:
                return read_symbols_csv(io.StringIO(r.text))
        except Exception:
            pass
    sys.exit(f"{name} list download nahi hui. NSE site se CSV manually download karke "
             f"'python nse_scanner.py --csv <file.csv>' chalayein.")

def read_symbols_csv(src):
    """NSE CSV (Symbol column) ya BSE CSV (Security Id / Security Code column) dono padhta hai.
    NSE -> RELIANCE.NS ; BSE -> 500325.BO"""
    d = pd.read_csv(src)
    d.columns = [c.strip() for c in d.columns]
    low = {c.lower(): c for c in d.columns}
    if "series" in low:  # sirf EQ series (SME / trade-to-trade hata do)
        d = d[d[low["series"]].astype(str).str.strip().str.upper() == "EQ"]
    if "symbol" in low:
        col, suf = low["symbol"], ""
    else:
        for k in ("security code", "scrip code", "security id", "scrip id", "code"):
            if k in low: col, suf = low[k], ".BO"; break
        else:
            sys.exit(f"CSV mein Symbol / Security Code column nahi mila. Columns: {list(d.columns)}")
    out = []
    for x in d[col].dropna():
        x = str(x).strip().upper()
        if x.endswith(".0"): x = x[:-2]
        if suf and "." not in x: x += suf
        out.append(x)
    return list(dict.fromkeys(out))  # duplicates hatao

# ----------------------------------------------------------------------- data
def fetch(sym, period="2y"):
    import yfinance as yf
    t = sym if sym.startswith("^") or "." in sym else sym + ".NS"
    d = yf.download(t, period=period, interval="1d", auto_adjust=True, progress=False)
    if d.empty: return None
    if isinstance(d.columns, pd.MultiIndex): d.columns = d.columns.get_level_values(0)
    return d[["Open", "High", "Low", "Close", "Volume"]]

def fetch_many(symbols, period="2y", chunk=80):
    """Bahut saare stocks ek saath (batch mein) download karta hai - ek ek karke se kai guna tez."""
    import yfinance as yf
    out = {}
    def run(batch):
        tick = [x if x.startswith("^") or "." in x else x + ".NS" for x in batch]
        try:
            d = yf.download(tick, period=period, interval="1d", auto_adjust=True, group_by="ticker",
                            threads=True, progress=False)
        except Exception as e:
            print("batch download error:", e); return
        for sym, t in zip(batch, tick):
            try:
                x = d[t] if isinstance(d.columns, pd.MultiIndex) else d
                x = x[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(x): out[sym] = x
            except Exception:
                pass
    batches = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    for i, b in enumerate(batches):
        print(f"download {i + 1}/{len(batches)}", flush=True); run(b)
    miss = [x for x in symbols if x not in out]
    if miss and len(miss) <= 500:
        print(f"retry {len(miss)} missing stocks", flush=True)
        for i in range(0, len(miss), 30): run(miss[i:i + 30])
    return out

def fake(seed, cup=False):
    rng = np.random.default_rng(seed)
    n = 1300
    r = np.cumsum(rng.normal(0.0004, 0.014, n)) + np.log(1000)
    if cup:
        x = np.linspace(0, np.pi, 80)
        r[-110:-30] = r[-110] - 0.22 * np.sin(x)
        r[-30:-12] = np.linspace(r[-31], r[-110] - 0.01, 18)
        r[-12:] = r[-13] - np.linspace(0, 0.04, 12) + rng.normal(0, 0.002, 12)
    c = np.exp(r)
    idx = pd.bdate_range(end=dt.date.today(), periods=n)
    o = c * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame(dict(Open=o, High=np.maximum(o, c) * 1.007, Low=np.minimum(o, c) * 0.993,
                             Close=c, Volume=rng.integers(1e6, 2e6, n).astype(float)), index=idx)



# ------------------------------------------------- deep analysis (shortlist only)
def fundamentals(sym):
    """yfinance se ROE, ROCE, PE, debt, growth, analyst targets, next earnings date, news headlines."""
    import yfinance as yf
    tk = yf.Ticker(sym if "." in sym or sym.startswith("^") else sym + ".NS")
    try: info = tk.info or {}
    except Exception: info = {}
    pct = lambda k: round(info[k] * 100, 1) if info.get(k) is not None else None
    f = {"ROE%": pct("returnOnEquity"), "Rev growth%": pct("revenueGrowth"), "Profit growth%": pct("earningsGrowth"),
         "PE": round(info["trailingPE"], 1) if info.get("trailingPE") else None,
         "Debt/Equity": round(info["debtToEquity"], 1) if info.get("debtToEquity") is not None else None,
         "MarketCap Cr": round(info["marketCap"] / 1e7) if info.get("marketCap") else None,
         "Analyst mean": info.get("targetMeanPrice"), "Analyst low": info.get("targetLowPrice"),
         "Analyst high": info.get("targetHighPrice"), "Analysts": info.get("numberOfAnalystOpinions"),
         "Rating": info.get("recommendationKey")}
    try:  # ROCE = EBIT / (Total Assets - Current Liabilities)
        fin, bs = tk.financials, tk.balance_sheet
        f["ROCE%"] = round(float(fin.loc["EBIT"].iloc[0]) / float(bs.loc["Total Assets"].iloc[0] - bs.loc["Current Liabilities"].iloc[0]) * 100, 1)
    except Exception: f["ROCE%"] = None
    try:
        e = tk.calendar.get("Earnings Date")
        f["Next earnings"] = ", ".join(str(x) for x in e) if e else None
    except Exception: f["Next earnings"] = None
    try:
        f["Headlines"] = [(n.get("title") or n.get("content", {}).get("title") or "") for n in (tk.news or [])[:5]]
    except Exception: f["Headlines"] = []
    return f

def ai_view(row, f):
    """Claude web search ke saath news / upcoming events dhoondhkar scenario-based view likhta hai."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key: return None
    import requests
    prompt = ("Tum ek Indian stock research assistant ho. Neeche NSE stock ka technical + fundamental data hai. "
        "Web search se is company ki taaza news aur aane wale events (quarterly results ki date, dividend, "
        "regulatory/sector news) dhoondho. Phir simple Hinglish mein, 8-10 line mein likho:\n"
        "1) Taaza news/events jo price ko hila sakte hain (source ka naam likho)\n"
        "2) ROE/ROCE/debt/growth ka matlab\n"
        "3) Scenario view: Bull / Base / Bear case ka price zone aur kitne time ka (1M/3M/12M), "
        "support-resistance aur analyst target ko dhyan mein rakhkar\n"
        "4) Sabse bada risk\n"
        "Zaroori: jo cheez data ya search mein nahi mili use 'data nahi mila' likho, andaza mat lagao. "
        "Ye prediction nahi hai, guarantee mat do.\n\nTECHNICAL: " + json.dumps(row, ensure_ascii=False, default=str) +
        "\nFUNDAMENTAL: " + json.dumps(f, ensure_ascii=False, default=str))
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=180,
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"), "max_tokens": 1800,
              "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
              "messages": [{"role": "user", "content": prompt}]})
    if not r.ok: return f"(Claude error {r.status_code})"
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()

def deep_dive(row):
    f = fundamentals(row["Symbol"])
    try: ai = ai_view(row, f)
    except Exception as e: ai = f"(AI view fail: {e})"
    up = None
    if f.get("Analyst mean") and row["Close"]: up = round((f["Analyst mean"] / row["Close"] - 1) * 100, 1)
    return dict(row=row, f=f, analyst_upside=up, ai=ai)

def deep_html(deep):
    import html as H
    if not deep: return ""
    out = ["<h2>Deep Analysis (top setups)</h2><p>Fundamentals yfinance se hain (Indian companies ka data kabhi kabhi adhoora ya purana hota hai, screener.in se mila lein). "
           "Analyst target = brokers ki average rai, guarantee nahi. AI view web search par based opinion hai, prediction nahi.</p>"]
    for d in deep:
        r, f = d["row"], d["f"]
        an = "-"
        if f.get("Analyst mean"):
            an = f"{f['Analyst mean']:.0f} (range {f.get('Analyst low') or '-'} - {f.get('Analyst high') or '-'}, {f.get('Analysts') or '?'} analysts), upside {d['analyst_upside']}%"
        heads = "".join(f"<li>{H.escape(h)}</li>" for h in f.get("Headlines", []) if h) or "<li>-</li>"
        out.append(f"""<div style='border:1px solid #ccc;padding:10px;margin:12px 0'>
<h3>{r['Symbol']} - {r['Bias']} ({r['Close']})</h3>
<p><b>Support:</b> {r['Support']} &nbsp; <b>Resistance:</b> {r['Resistance1']} / {r['Resistance2']} &nbsp; <b>Patterns:</b> {H.escape(str(r['Patterns']))}</p>
<p><b>ROE:</b> {f.get('ROE%')}% &nbsp; <b>ROCE:</b> {f.get('ROCE%')}% &nbsp; <b>PE:</b> {f.get('PE')} &nbsp; <b>Debt/Equity:</b> {f.get('Debt/Equity')}
 &nbsp; <b>Rev growth:</b> {f.get('Rev growth%')}% &nbsp; <b>Profit growth:</b> {f.get('Profit growth%')}%</p>
<p><b>Analyst target:</b> {an} &nbsp; <b>Rating:</b> {f.get('Rating')}</p>
<p><b>Next earnings:</b> {f.get('Next earnings')}</p>
<p><b>Headlines:</b></p><ul>{heads}</ul>
<p><b>AI view:</b></p><div style='white-space:pre-wrap;background:#f6f6f6;padding:8px'>{H.escape(d['ai']) if d['ai'] else 'ANTHROPIC_API_KEY set nahi hai, isliye AI view nahi bana.'}</div></div>""")
    return "".join(out)

# --------------------------------------------------------------------- output
def explain_with_claude(rows):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key or not rows: return None
    import requests
    prompt = ("Neeche Indian stocks ke technical scan results hain. Har stock ke liye 2-3 line ki simple Hinglish "
              "explanation do: setup kya hai, risk kya hai. Buy/sell ki guarantee mat do.\n" + json.dumps(rows, ensure_ascii=False))
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
                      headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                      json={"model": "claude-sonnet-4-5", "max_tokens": 1500,
                            "messages": [{"role": "user", "content": prompt}]})
    return r.json()["content"][0]["text"] if r.ok else f"(Claude error {r.status_code})"

def telegram(text):
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if tok and chat:
        import requests
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": text[:4000]})

def write_html(res, ai_text, deep=None):
    now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d-%b-%Y %I:%M %p IST")
    data = res.to_json(orient="records", force_ascii=False).replace("</", "<\\/")
    ai = f"<h3>AI Explanation</h3><pre style='white-space:pre-wrap'>{ai_text}</pre>" if ai_text else ""
    page = """<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>
<meta http-equiv='refresh' content='900'><title>NSE Pattern Scan</title>
<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse;width:100%}
td,th{border:1px solid #ccc;padding:5px;font-size:12px;vertical-align:top}th{background:#eee;position:sticky;top:0}
.bar{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.bar>*{padding:5px;font-size:13px}
.wrap{overflow-x:auto;max-height:80vh}.g{color:#0a7d33}.r{color:#b3261e}.n{color:#666}</style></head><body>
<h2>NSE Pattern Scan (Daily + Weekly)</h2>
<p><b>Last updated: __NOW__</b> (yfinance data, kuch minute delayed ho sakta hai). Cross-check ke liye:
<a href='https://intern2-collab.github.io/aascans/' target='_blank'>AASCANS</a> (alag tool, alag algorithm).</p>
<p><small>Status: <b>Confirmed ▲</b> = pattern ka breakout ho chuka, <b>Forming</b> = abhi ban raha hai. Confidence (0-100) = pattern + volume + trend + momentum ka mechanical score, jeet ki probability nahi.
Buy zone / Stop loss / Sell target sirf BULLISH par: entry se ATR aur support ke hisaab se stop loss, aur target = entry + 2x risk (1:2). Ye prices har scan mein current price ke saath badalte hain; target tak pahunchne ki guarantee nahi. 1/3/12 Month range = +-1 sigma volatility range, target nahi. Weekly candle chalte hafte mein adhoori hoti hai. Investment advice nahi.</small></p>
<div class='bar'>
<input id='q' placeholder='Symbol search' oninput='render()'>
<select id='tf' onchange='render()'><option value='all'>Daily + Weekly</option><option value='daily'>Daily</option><option value='weekly'>Weekly</option></select>
<select id='pat' onchange='render()'><option value='all'>All patterns</option><option value='BREAKOUT'>Breakout</option><option value='CUP'>Cup &amp; Handle</option><option value='DOUBLE BOTTOM'>Double Bottom</option><option value='BREAKDOWN'>Breakdown</option><option value='DOUBLE TOP'>Double Top</option></select>
<select id='idx' onchange='render()'><option value='all'>All indices</option><option>Nifty 50</option><option>Midcap 150</option><option>Smallcap 50</option><option>Smallcap 250</option><option>Smallcap 500</option><option>Microcap 250</option><option>Nifty 500</option></select>
<select id='bias' onchange='render()'><option value='all'>All bias</option><option>BULLISH</option><option>NEUTRAL</option><option>BEARISH</option></select>
<select id='sort' onchange='render()'><option value='brk'>Sort: breakouts first</option><option value='conf'>Sort: confidence</option><option value='sym'>Sort: symbol</option></select>
<label>Min confidence <input id='minc' type='number' value='0' min='0' max='100' style='width:60px' oninput='render()'></label>
<label><input id='onlyb' type='checkbox' onchange='render()'> Confirmed breakouts only</label>
<span id='cnt'></span></div>
<div class='wrap'><table><thead><tr><th>Stock</th><th>Index</th><th>TF</th><th>Status</th><th>Conf</th><th>Close</th><th>Action</th><th>Buy price / zone</th><th>Bias</th><th>Patterns</th><th>RSI</th><th>RVOL</th><th>Support</th><th>Resistance 1 / 2</th><th>Stop loss</th><th>Sell target (time)</th><th>1M range</th><th>3M range</th><th>12M range</th><th>Notes</th></tr></thead>
<tbody id='tb'></tbody></table></div>
__AI____DEEP__
<script>
const DATA=__DATA__;
const esc=s=>String(s==null?'-':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function render(){
 const g=id=>document.getElementById(id).value, q=g('q').toUpperCase(), tf=g('tf'), pat=g('pat'), bias=g('bias'), idx=g('idx'),
  minc=+g('minc')||0, onlyb=document.getElementById('onlyb').checked, sort=g('sort');
 let rows=DATA.filter(r=>(!q||r.Symbol.toUpperCase().includes(q))&&(tf=='all'||r.TF==tf)&&(bias=='all'||r.Bias==bias)&&(idx=='all'||String(r.Index).includes(idx))
  &&r.Confidence>=minc&&(pat=='all'||String(r.Patterns).toUpperCase().includes(pat))&&(!onlyb||String(r.Status).startsWith('Confirmed')));
 const cf=r=>String(r.Status).startsWith('Confirmed')?1:0;
 if(sort=='sym')rows.sort((a,b)=>a.Symbol.localeCompare(b.Symbol));
 else if(sort=='conf')rows.sort((a,b)=>b.Confidence-a.Confidence||b.Score-a.Score);
 else rows.sort((a,b)=>cf(b)-cf(a)||b.Confidence-a.Confidence||b.Score-a.Score);
 const cl={BULLISH:'g',BEARISH:'r',NEUTRAL:'n'};
 document.getElementById('tb').innerHTML=rows.slice(0,1500).map(r=>`<tr><td><b>${esc(r.Symbol)}</b></td><td><small>${esc(r.Index)}</small></td><td>${esc(r.TF)}</td><td>${esc(r.Status)}</td>
 <td>${r.Confidence?r.Confidence:'-'}</td><td>${esc(r.Close)}</td><td><b>${esc(r.Action)}</b></td><td>${esc(r.BuyZone)}</td><td class='${cl[r.Bias]}'><b>${esc(r.Bias)}</b> (${esc(r.Score)})</td>
 <td>${esc(r.Patterns)}</td><td>${esc(r.RSI)}</td><td>${esc(r.RVOL)}</td><td>${esc(r.Support)}</td><td>${esc(r.Resistance1)}<br>${esc(r.Resistance2)}</td>
 <td>${esc(r.RefSL)}</td><td>${esc(r.RefTarget)}<br><small>${esc(r.TargetTime)}</small></td><td>${esc(r.Range1M)}</td><td>${esc(r.Range3M)}</td><td>${esc(r.Range12M)}</td><td>${esc(r.Notes)}</td></tr>`).join('');
 const u=new Set(rows.map(r=>r.Symbol)).size, ua=new Set(DATA.map(r=>r.Symbol)).size;
 document.getElementById('cnt').textContent=rows.length+' rows ('+u+' stocks) of '+DATA.length+' rows ('+ua+' stocks scanned)'+(rows.length>1500?' - pehli 1500 dikh rahi hain, filter use karein':'');
}
render();
</script></body></html>"""
    page = page.replace("__NOW__", now_ist).replace("__AI__", ai).replace("__DEEP__", deep_html(deep or [])).replace("__DATA__", data)
    open("scan_report.html", "w", encoding="utf-8").write(page)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--index", help="ek ya kai (comma se), jaise: nifty500  ya  nifty500,smallcap50  (options: " + ", ".join(list(INDEX_FILES) + ["nifty750", "all"]) + ")")
    ap.add_argument("--no-tags", action="store_true", help="report mein Index (Smallcap 50 / Nifty 50 ...) wala tag column na banao")
    ap.add_argument("--tf", choices=["daily", "weekly", "both"], default="both", help="candle timeframe (default both)")
    ap.add_argument("--deep", type=int, default=10, help="top N setups ka fundamentals+news+AI analysis (0 = band)")
    ap.add_argument("--csv", help="NSE ya BSE se download ki hui index CSV (BSE 400 MidSmallCap ke liye ye use karein)")
    ap.add_argument("--min-turnover", type=float, default=1.0,
                    help="20-din avg traded value (Rs crore) ka minimum, kam liquid stocks hata deta hai (default 1)")
    a = ap.parse_args()
    tags = {}
    if a.csv: syms = read_symbols_csv(a.csv)
    elif a.index:
        names = [n.strip().lower() for n in a.index.split(",") if n.strip()]
        bad = [n for n in names if n not in INDEX_FILES and n not in ("nifty750", "all")]
        if bad: sys.exit(f"Galat index: {bad}. Options: {list(INDEX_FILES) + ['nifty750', 'all']}")
        syms = []
        for n in names:
            lst = load_index(n)
            syms += lst
            for x in lst: tags.setdefault(x, set()).add(LABEL[n])
        syms = list(dict.fromkeys(syms))
        if not a.demo and not a.no_tags:  # Smallcap 50 / Nifty 50 etc. ke tag (filter ke liye)
            symset = set(syms)
            for n in ("nifty50", "nifty500", "midcap150", "smallcap50", "smallcap250", "smallcap500", "microcap250"):
                if n in names: continue
                try:
                    for x in load_index(n):
                        if x in symset: tags.setdefault(x, set()).add(LABEL[n])
                except SystemExit: pass
    elif a.file: syms = [s.strip().upper() for s in open(a.file)]
    else: syms = NIFTY50
    syms = [s for s in syms if s]
    print(f"{len(syms)} stocks scan honge...")
    tfs = ["daily", "weekly"] if a.tf == "both" else [a.tf]
    period = "6y" if "weekly" in tfs else "2y"
    data = {} if a.demo else fetch_many(syms, period)
    stats = {"illiquid": 0, "nodata": 0}
    out = []
    for i, s in enumerate(syms):
        try:
            raw = fake(i, cup=(i == 0)) if a.demo else data.get(s)
            if raw is not None and not a.demo:
                turn = (raw.Close * raw.Volume).tail(20).mean() / 1e7
                if turn < a.min_turnover:
                    stats["illiquid"] += 1; continue
            got = False
            for tf in tfs:
                d = raw if tf == "daily" else (to_weekly(raw) if raw is not None else None)
                r = analyse(s, d, tf)
                if r:
                    r["Index"] = ", ".join(sorted(tags.get(s, []))) or "-"
                    out.append(r); got = True
            if not got: stats["nodata"] += 1
        except Exception as e:
            print(f"error {s}: {e}")
    if not out: sys.exit("Koi data nahi mila. Internet / ticker check karein.")
    print(f"\nUniverse {len(syms)} stocks | illiquid skip {stats['illiquid']} | data kam/nahi mila {stats['nodata']} | "
          f"scanned {len({r['Symbol'] for r in out})} stocks")
    res = pd.DataFrame(out).sort_values(["Confidence", "Score"], ascending=False)
    res.to_csv("scan_results.csv", index=False)
    top = res[(res.Patterns != "-") | (res.Score.abs() >= 4)].head(10)
    deep = []
    if a.deep > 0 and not a.demo:
        cand = res[(res.Patterns != "-") | (res.Bias == "BULLISH")].drop_duplicates("Symbol").head(a.deep)
        for row in cand.to_dict("records"):
            print("deep analysis:", row["Symbol"])
            try: deep.append(deep_dive(row))
            except Exception as e: print(f"deep analysis fail {row['Symbol']}: {e}")
    ai = None if deep else explain_with_claude(top.to_dict("records"))
    write_html(res, ai, deep)
    print(res[["Symbol", "TF", "Status", "Confidence", "Close", "Bias", "Patterns"]].head(15).to_string(index=False))
    print("\nSaved: scan_results.csv, scan_report.html")
    alerts = res[res.Status.astype(str).str.startswith("Confirmed") & (res.Confidence >= 60)].head(10)
    if len(alerts):
        repo = os.getenv("GITHUB_REPOSITORY", "")
        link = f"\nReport: https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/" if "/" in repo else ""
        telegram("NSE scan - confirmed breakouts (conf>=60):\n" +
                 "\n".join(f"{r.Symbol} [{r.TF}] conf {r.Confidence} | buy {r.BuyZone} | SL {r.RefSL} | target {r.RefTarget}" for r in alerts.itertuples()) + link)


if __name__ == "__main__":
    main()
