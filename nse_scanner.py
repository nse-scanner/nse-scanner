#!/usr/bin/env python3
"""
NSE Stock Scanner (Daily timeframe) - Indian market
----------------------------------------------------
Data   : yfinance (NSE tickers end with .NS, BSE with .BO)
Checks : EMA trend, RSI, MACD, Supertrend, ADX, ATR, Bollinger, RVOL
Patterns: Breakout/Breakdown, Cup & Handle, Double Bottom/Top, 52-week high
Output : scan_results.csv + scan_report.html (+ optional Claude explanation, Telegram)

Install : pip install yfinance pandas numpy requests
Run     : python nse_scanner.py                 (Nifty 50 list below)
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

def breakout(df, look=20):
    prev = df.iloc[-look - 1:-1]
    last = df.iloc[-1]
    res, sup = prev.High.max(), prev.Low.min()
    if last.Close > res and last.RVOL >= 1.5: return "BREAKOUT", f"{look}-din high {res:.1f} ke upar close, volume {last.RVOL:.1f}x"
    if last.Close < sup and last.RVOL >= 1.5: return "BREAKDOWN", f"{look}-din low {sup:.1f} ke neeche close, volume {last.RVOL:.1f}x"
    return None, ""

def cup_handle(df, lookback=130):
    c = df.Close.values[-lookback:]
    n = len(c)
    if n < lookback: return None, ""
    li = int(np.argmax(c[:n // 2])); lp = c[li]
    bi = li + int(np.argmin(c[li:n - 8])); bp = c[bi]
    ri = bi + int(np.argmax(c[bi:])); rp = c[ri]
    depth = (lp - bp) / lp
    hlen = n - 1 - ri
    if not (0.12 <= depth <= 0.40): return None, ""
    if bi - li < 12 or ri - bi < 12: return None, ""
    if abs(rp - lp) / lp > 0.05: return None, ""
    if not (3 <= hlen <= 25): return None, ""
    hmin = c[ri:].min()
    pull = (rp - hmin) / rp
    if not (0.02 <= pull <= 0.15) or hmin < bp + 0.5 * (rp - bp): return None, ""
    rim = max(lp, rp)
    if c[-1] > rim: return "CUP&HANDLE BREAKOUT", f"rim {rim:.1f} ke upar, cup depth {depth*100:.0f}%"
    if c[-1] >= rim * 0.97: return "CUP&HANDLE (ready)", f"rim {rim:.1f} ke paas, breakout ka wait"
    return None, ""

def double_bottom_top(df, look=100):
    c = df.Close.values[-look:]
    lo, hi = pivots(c, 4, "low"), pivots(c, 4, "high")
    if len(lo) >= 2:
        a, b = lo[-2], lo[-1]
        if 12 <= b - a <= 60 and abs(c[a] - c[b]) / c[a] < 0.03:
            neck = c[a:b + 1].max()
            if neck > c[a] * 1.05 and c[-1] > neck and b > len(c) - 25:
                return "DOUBLE BOTTOM", f"neckline {neck:.1f} ke upar"
    if len(hi) >= 2:
        a, b = hi[-2], hi[-1]
        if 12 <= b - a <= 60 and abs(c[a] - c[b]) / c[a] < 0.03:
            neck = c[a:b + 1].min()
            if neck < c[a] * 0.95 and c[-1] < neck and b > len(c) - 25:
                return "DOUBLE TOP", f"neckline {neck:.1f} ke neeche"
    return None, ""


# --------------------------------------------------------------------- scoring
def analyse(sym, raw):
    if raw is None or len(raw) < 210: return None
    df = add_indicators(raw.dropna())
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
    hi52 = df.High.tail(252).max()
    if L.Close >= 0.97 * hi52: score += 1; notes.append("52-week high ke paas")

    for fn in (breakout, cup_handle, double_bottom_top):
        name, why = fn(df)
        if name:
            patterns.append(f"{name} ({why})")
            bullish = ("BREAKOUT" in name and "DOWN" not in name) or "BOTTOM" in name or "CUP" in name
            score += 3 if bullish else -3

    bias = "BULLISH" if score >= 4 else "BEARISH" if score <= -3 else "NEUTRAL"
    atr_v = L.ATR
    return dict(Symbol=sym, Close=round(L.Close, 2), Score=score, Bias=bias,
                Patterns=" | ".join(patterns) or "-", RSI=round(L.RSI, 1), ADX=round(L.ADX, 1),
                RVOL=round(L.RVOL, 2),
                RefSL=round(L.Close - 1.5 * atr_v, 2) if bias == "BULLISH" else "-",
                RefTarget=round(L.Close + 3 * atr_v, 2) if bias == "BULLISH" else "-",
                Notes="; ".join(notes))



INDEX_FILES = {  # NSE ki official constituent CSV files
    "nifty50": "ind_nifty50list.csv", "next50": "ind_niftynext50list.csv",
    "midcap150": "ind_niftymidcap150list.csv", "smallcap50": "ind_niftysmallcap50list.csv",
    "smallcap100": "ind_niftysmallcap100list.csv", "smallcap250": "ind_niftysmallcap250list.csv",
    "microcap250": "ind_niftymicrocap250_list.csv", "nifty500": "ind_nifty500list.csv",
    "midsmallcap400": "ind_niftymidsmallcap400list.csv",
}

def load_index(name):
    """NSE se index ki latest stock list download karta hai (Colab / apne PC se, internet chahiye)."""
    import io, requests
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

def fake(seed, cup=False):
    rng = np.random.default_rng(seed)
    n = 400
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

def write_html(res, ai_text):
    colour = {"BULLISH": "#0a7d33", "BEARISH": "#b3261e", "NEUTRAL": "#666"}
    rows = "".join(
        f"<tr><td><b>{r.Symbol}</b></td><td>{r.Close}</td><td style='color:{colour[r.Bias]}'><b>{r.Bias}</b> ({r.Score})</td>"
        f"<td>{r.Patterns}</td><td>{r.RSI}</td><td>{r.RVOL}</td><td>{r.RefSL}</td><td>{r.RefTarget}</td><td>{r.Notes}</td></tr>"
        for r in res.itertuples())
    now_ist = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d-%b-%Y %I:%M %p IST")
    ai = f"<h3>AI Explanation</h3><pre style='white-space:pre-wrap'>{ai_text}</pre>" if ai_text else ""
    html = f"""<html><head><meta charset='utf-8'><meta http-equiv='refresh' content='900'><title>NSE Scan</title>
<style>body{{font-family:sans-serif;margin:20px}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;font-size:13px}}th{{background:#eee}}</style></head><body>
<h2>NSE Daily Scan</h2><p><b>Last updated: {now_ist}</b> (data yfinance se, ~15 min delayed ho sakta hai)</p>
<p>RefSL / RefTarget sirf BULLISH setups par dikhte hain: Close -/+ ATR ka formula (1:2 risk-reward). Ye prediction nahi hai, koi share target tak jaayega ye guarantee nahi. Investment advice nahi.</p>
<table><tr><th>Stock</th><th>Close</th><th>Bias</th><th>Patterns</th><th>RSI</th><th>RVOL</th><th>RefSL</th><th>RefTarget</th><th>Notes</th></tr>
{rows}</table>{ai}</body></html>"""
    open("scan_report.html", "w", encoding="utf-8").write(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--index", choices=list(INDEX_FILES), help="nifty500, midsmallcap400, smallcap250, midcap150 ...")
    ap.add_argument("--csv", help="NSE ya BSE se download ki hui index CSV (BSE 400 MidSmallCap ke liye ye use karein)")
    ap.add_argument("--min-turnover", type=float, default=1.0,
                    help="20-din avg traded value (Rs crore) ka minimum, kam liquid stocks hata deta hai (default 1)")
    a = ap.parse_args()
    if a.csv: syms = read_symbols_csv(a.csv)
    elif a.index: syms = load_index(a.index)
    elif a.file: syms = [s.strip().upper() for s in open(a.file)]
    else: syms = NIFTY50
    syms = [s for s in syms if s]
    print(f"{len(syms)} stocks scan honge...")
    out = []
    for i, s in enumerate(syms):
        try:
            raw = fake(i, cup=(i == 0)) if a.demo else fetch(s)
            if raw is not None and not a.demo:
                turn = (raw.Close * raw.Volume).tail(20).mean() / 1e7
                if turn < a.min_turnover:
                    print(f"skip {s} (illiquid, avg turnover {turn:.2f} Cr)"); continue
            r = analyse(s, raw)
            if r: out.append(r)
            else: print(f"skip {s} (data kam/nahi mila)")
        except Exception as e:
            print(f"error {s}: {e}")
    if not out: sys.exit("Koi data nahi mila. Internet / ticker check karein.")
    res = pd.DataFrame(out).sort_values("Score", ascending=False)
    res.to_csv("scan_results.csv", index=False)
    top = res[(res.Patterns != "-") | (res.Score.abs() >= 4)].head(10)
    ai = explain_with_claude(top.to_dict("records"))
    write_html(res, ai)
    print(res[["Symbol", "Close", "Score", "Bias", "Patterns"]].head(15).to_string(index=False))
    print("\nSaved: scan_results.csv, scan_report.html")
    telegram("NSE scan top picks:\n" + "\n".join(f"{r.Symbol} {r.Bias} {r.Patterns}" for r in top.itertuples()))


if __name__ == "__main__":
    main()
