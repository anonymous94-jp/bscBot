#!/usr/bin/env python3
"""
trendbot.py - Công cụ tự chạy: thu thập dữ liệu Binance -> phân tích xu hướng ->
backtest -> đối chiếu dự báo với thực tế -> học và nâng cấp chiến lược (có kiểm soát).

Cài đặt:   pip install requests pandas numpy
Chạy:
    python3 trendbot.py once                  # chạy một vòng (thu thập, báo cáo, học nếu đến hạn)
    python3 trendbot.py run                   # chạy liên tục, tự động theo lịch
    python3 trendbot.py learn --force         # ép chạy chu trình học ngay
    python3 trendbot.py backtest BTCUSDT      # backtest chiến lược đang dùng trên 1 token
    python3 trendbot.py status                # xem chiến lược, lịch sử học, đối chiếu live
    python3 trendbot.py rollback              # quay lại phiên bản chiến lược trước
    python3 trendbot.py telegram-setup --token <TOKEN>   # kết nối Telegram (làm 1 lần)
    python3 trendbot.py digest [--dry]        # gửi ngay bản tin tổng hợp (--dry: chỉ in ra)

Dữ liệu, cấu hình (config.json), log và báo cáo nằm trong thư mục ./trendbot_data
(đổi bằng --home). Chỉ dùng API công khai của Binance, KHÔNG đặt lệnh thật.

CƠ CHẾ "HỌC" (champion / challenger):
  1. Chiến lược = trọng số của các tín hiệu + ngưỡng vào/thoát + stop-loss.
  2. Mỗi chu trình sinh nhiều "ứng viên" (hồi quy ridge trên giai đoạn train, đột biến
     từ chiến lược hiện tại, ...), chọn ứng viên tốt nhất trên giai đoạn validation.
  3. Ứng viên đó phải thắng chiến lược hiện tại trên giai đoạn HOLDOUT (mới nhất, chưa dùng
     để chọn) theo nhiều tiêu chí cùng lúc, trên nhiều token, thì mới được thay thế.
  4. Mọi dự báo live được ghi sổ và đối chiếu với giá thực tế sau N nến; nếu hiệu quả live
     suy giảm, bot kích hoạt học lại. Phần lớn thời gian chiến lược cũ sẽ được giữ nguyên -
     đó là hành vi đúng, vì chống overfitting.
Chỉ mang tính nghiên cứu, không phải lời khuyên đầu tư.
"""
import argparse
import html
import json
import logging
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("trendbot")

BASE_URLS = ["https://api.binance.com", "https://data-api.binance.vision"]
W = 200  # số nến khởi động cho EMA200 (bỏ khỏi mọi backtest)
FEATURES = ["above_ema50", "ema20_50", "ema50_200", "macd", "rsi", "di", "breakout",
            "breakout_vol", "mom", "obv", "bb_pos"]
BASE_FEATURES = FEATURES[:8]  # 8 tín hiệu gốc của bản binance_trend.py
STABLES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE", "USD1", "EUR", "EURI", "AEUR", "XUSD"}
UNIT_MIN = {"m": 1, "h": 60, "d": 1440, "w": 10080}
VAL, TRAIN, HOLD = (0.6, 0.8), (0.0, 0.6), (0.8, 1.0)

DEFAULT_CFG = {
    "symbols": "auto:20",            # "auto:N" = top N USDT theo volume, hoặc ["BTCUSDT","ETHUSDT",...]
    "intervals": ["4h"],
    "history_bars": 3000,
    "min_bars_learn": 800,           # số nến tối thiểu (sau khởi động) để token tham gia học
    "signal_bars": 800,
    "fee": 0.001,
    "slip": 0.0005,
    "check_every_minutes": 15,
    "learn_every_hours": 24,
    "horizon_bars": 12,              # đối chiếu giá sau bấy nhiêu nến
    "n_mutations": 40,
    "seed": 42,
    "min_trades_total": 30,          # tổng số lệnh tối thiểu (gộp mọi token) để một kết quả được tin
    "promote_margin_sharpe": 0.15,
    "promote_min_symbols_improved": 0.55,
    "promote_max_dd_worse": 0.05,
    "promote_cooldown_hours": 72,
    "drift_min_signals": 100,
    # --- Telegram (hoặc dùng biến môi trường TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID) ---
    "telegram_token": "",
    "telegram_chat_id": "",
    "telegram_alerts": True,         # cảnh báo tức thời khi có sự kiện quan trọng
    "digest_times": ["08:00", "20:00"],  # giờ gửi bản tin tổng hợp (theo múi giờ bên dưới)
    "timezone_offset_hours": 7,      # múi giờ của bạn so với UTC (VN = 7, Nhật = 9)
    "alert_cooldown_hours": 12,      # không lặp lại cùng loại cảnh báo cho cùng token trong khoảng này
    "alert_rsi_high": 78,
    "alert_rsi_low": 22,
    "digest_top_n": 5,
}


# ==========================================================================
# 1. KẾT NỐI BINANCE + KHO DỮ LIỆU
# ==========================================================================
def api_get(path, params=None):
    last = None
    for base in BASE_URLS:
        for attempt in range(3):
            try:
                r = requests.get(base + path, params=params, timeout=15)
            except requests.RequestException as e:
                last = f"{base}: {e}"
                time.sleep(1 + attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (418, 429):
                wait = min(int(r.headers.get("Retry-After", "30")), 120)
                log.warning("Bị giới hạn tốc độ, chờ %ss", wait)
                time.sleep(wait)
                last = f"{base}: HTTP {r.status_code}"
                continue
            last = f"{base}: HTTP {r.status_code} {r.text[:120]}"
            break
    raise RuntimeError(f"Không gọi được Binance: {last}")


def interval_ms(iv):
    return int(iv[:-1]) * UNIT_MIN[iv[-1]] * 60_000


def periods_per_year(iv):
    return 525600 / (int(iv[:-1]) * UNIT_MIN[iv[-1]])


SCHEMA = """
CREATE TABLE IF NOT EXISTS candles(symbol TEXT, interval TEXT, open_time INTEGER, open REAL, high REAL,
    low REAL, close REAL, volume REAL, close_time INTEGER, PRIMARY KEY(symbol, interval, open_time));
CREATE TABLE IF NOT EXISTS strategies(id INTEGER PRIMARY KEY AUTOINCREMENT, interval TEXT, version INTEGER,
    params TEXT, active INTEGER, created_at TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS signals(symbol TEXT, interval TEXT, open_time INTEGER, version INTEGER,
    score REAL, regime TEXT, side TEXT, adx REAL, rsi REAL, close REAL, atrp REAL,
    evaluated INTEGER DEFAULT 0, fwd_ret REAL, hit INTEGER, PRIMARY KEY(symbol, interval, open_time));
CREATE TABLE IF NOT EXISTS learn_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, interval TEXT,
    champion INTEGER, decision TEXT, reason TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS alerts(symbol TEXT, interval TEXT, event TEXT, open_time INTEGER, ts REAL,
    PRIMARY KEY(symbol, interval, event, open_time));
"""


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def fmt_ms(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def meta_get(con, k):
    r = con.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
    return r[0] if r else None


def meta_set(con, k, v):
    con.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, str(v)))
    con.commit()


def parse_rows(batch, sym, iv, now_ms):
    """Chỉ giữ nến ĐÃ ĐÓNG - nến đang chạy sẽ làm sai tín hiệu."""
    return [(sym, iv, int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), int(k[6]))
            for k in batch if int(k[6]) < now_ms]


def update_candles(con, sym, iv, history_bars):
    """Tải bổ sung: lần đầu tải `history_bars` nến gần nhất, các lần sau chỉ tải phần mới."""
    now_ms = int(time.time() * 1000)
    last = con.execute("SELECT MAX(open_time) FROM candles WHERE symbol=? AND interval=?", (sym, iv)).fetchone()[0]
    rows = []
    if last is None:
        end = None
        while len(rows) < history_bars:
            lim = min(1000, history_bars - len(rows))
            params = {"symbol": sym, "interval": iv, "limit": lim}
            if end:
                params["endTime"] = end
            batch = api_get("/api/v3/klines", params)
            if not batch:
                break
            rows = parse_rows(batch, sym, iv, now_ms) + rows
            end = int(batch[0][0]) - 1
            if len(batch) < lim:
                break
            time.sleep(0.1)
    else:
        start = last + 1
        while True:
            batch = api_get("/api/v3/klines", {"symbol": sym, "interval": iv, "startTime": start, "limit": 1000})
            if not batch:
                break
            rows += parse_rows(batch, sym, iv, now_ms)
            start = int(batch[-1][0]) + 1
            if len(batch) < 1000:
                break
            time.sleep(0.1)
    if rows:
        con.executemany("INSERT OR IGNORE INTO candles VALUES(?,?,?,?,?,?,?,?,?)", rows)
        con.commit()
    return len(rows)


def load_df(con, sym, iv, limit):
    rows = con.execute("SELECT open_time,open,high,low,close,volume FROM candles WHERE symbol=? AND interval=? "
                       "ORDER BY open_time DESC LIMIT ?", (sym, iv, limit)).fetchall()[::-1]
    return pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume"])


def resolve_symbols(cfg, con):
    s = cfg["symbols"]
    if isinstance(s, list):
        return [x.upper() for x in s]
    n = int(str(s).split(":")[1])
    cached = meta_get(con, "universe")
    d = json.loads(cached) if cached else None
    if d and d["n"] == n and time.time() - d["ts"] < 6 * 3600:
        return d["symbols"]
    try:
        cand = []
        for t in api_get("/api/v3/ticker/24hr"):
            sym = t["symbol"]
            if sym.endswith("USDT") and sym[:-4] not in STABLES:
                cand.append((float(t["quoteVolume"]), sym))
        syms = [x for _, x in sorted(cand, reverse=True)[:n]]
        meta_set(con, "universe", json.dumps({"ts": time.time(), "n": n, "symbols": syms}))
        return syms
    except Exception as e:
        if d:
            log.warning("Không cập nhật được danh sách token (%s), dùng bản cũ", e)
            return d["symbols"]
        raise


# ==========================================================================
# 2. CHỈ BÁO + TÍN HIỆU (FEATURES)
# ==========================================================================
def add_indicators(df):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    for n in (20, 50, 200):
        df[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["macd"], df["macd_signal"] = macd, macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    up, down = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["atr"] = atr
    df["plus_di"] = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    df["minus_di"] = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (df["plus_di"] - df["minus_di"]).abs() / (df["plus_di"] + df["minus_di"])
    df["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()
    mid, std = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_upper"], df["bb_lower"] = mid + 2 * std, mid - 2 * std
    df["vol_ratio"] = v / v.rolling(20).mean()
    df["obv"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    df["high20_prev"], df["low20_prev"] = h.shift(1).rolling(20).max(), l.shift(1).rolling(20).min()
    return df


def build_features(df):
    """Mỗi tín hiệu nằm trong [-1, 1]: +1 ủng hộ tăng, -1 ủng hộ giảm."""
    c = df["close"]
    F = pd.DataFrame(index=df.index)
    F["above_ema50"] = np.where(c > df.ema50, 1.0, -1.0)
    F["ema20_50"] = np.where(df.ema20 > df.ema50, 1.0, -1.0)
    F["ema50_200"] = np.where(df.ema50 > df.ema200, 1.0, -1.0)
    m_up = (df.macd > df.macd_signal) & (df.macd_hist > df.macd_hist.shift())
    m_dn = (df.macd < df.macd_signal) & (df.macd_hist < df.macd_hist.shift())
    F["macd"] = m_up.astype(float) - m_dn.astype(float)
    F["rsi"] = (df.rsi > 55).astype(float) - (df.rsi < 45).astype(float)
    F["di"] = np.where(df.plus_di > df.minus_di, 1.0, -1.0)
    bo, bd, big = c > df.high20_prev, c < df.low20_prev, df.vol_ratio > 1.5
    F["breakout"] = bo.astype(float) - bd.astype(float)
    F["breakout_vol"] = (bo & big).astype(float) - (bd & big).astype(float)
    atrp = (df.atr / c).replace(0, np.nan)
    F["mom"] = ((c / c.shift(20) - 1) / (atrp * 5)).clip(-1, 1)
    F["obv"] = np.sign(df.obv - df.obv.shift(20))
    mid = (df.bb_upper + df.bb_lower) / 2
    F["bb_pos"] = ((c - mid) / (df.bb_upper - mid)).clip(-1, 1)
    return F[FEATURES].replace([np.inf, -np.inf], 0.0).fillna(0.0)


# ==========================================================================
# 3. CHIẾN LƯỢC + BACKTEST
# ==========================================================================
def default_params():
    return {"weights": {f: (1.0 if f in BASE_FEATURES else 0.0) for f in FEATURES},
            "entry": 3.0, "exit": 0.0, "sl_atr": 0.0, "adx_min": 20.0, "origin": "baseline"}


def wvec(p):
    return np.array([p["weights"].get(f, 0.0) for f in FEATURES])


def regime_arr(score, adx, p):
    return np.where(adx < p["adx_min"], "SIDEWAYS",
                    np.where(score >= p["entry"], "UP", np.where(score <= -p["entry"], "DOWN", "MIXED")))


def describe(p):
    ws = sorted(((f, w) for f, w in p["weights"].items() if abs(w) > 1e-9), key=lambda t: -abs(t[1]))
    top = ", ".join(f"{f}={w:+.2f}" for f, w in ws[:6])
    sl = f"{p['sl_atr']:g}xATR" if p["sl_atr"] else "tắt"
    return f"vào>={p['entry']:g} thoát<={p['exit']:g} SL={sl} ADX>={p['adx_min']:g} | {top}"


def simulate(o, h, l, c, score, adx, atr, s, e, p, fee, slip):
    """Spot, chỉ mua. Tín hiệu trên nến đóng -> khớp ở GIÁ MỞ nến kế tiếp (không nhìn trước tương lai)."""
    entry, exit_, sl, adx_min = p["entry"], p["exit"], p["sl_atr"], p["adx_min"]
    r = [0.0] * (e - s)
    trades = []
    pos = pend_entry = pend_exit = False
    pend_atr = entry_px = stop = 0.0
    mult, ebar, ref = 1.0, 0, 0.0
    for i in range(s, e):
        factor, entered = 1.0, False
        if pend_entry and not pos:
            entry_px = o[i] * (1 + slip)
            pos, entered, ebar, mult = True, True, i, 1.0
            stop = entry_px - sl * pend_atr if sl > 0 else -1e18
            ref = entry_px
            factor *= (1 - fee)
            pend_entry = False
        elif pos:
            ref = c[i - 1]
        if pos:
            px = None
            if pend_exit and not entered:
                px = o[i] * (1 - slip)
            elif l[i] <= stop:
                px = min(o[i], stop) * (1 - slip)
            factor *= (px / ref * (1 - fee)) if px is not None else (c[i] / ref)
            mult *= factor
            r[i - s] = factor - 1
            if px is not None:
                trades.append((mult - 1, i - ebar + 1))
                pos = False
        pend_entry = (not pos) and score[i] >= entry and adx[i] >= adx_min
        pend_exit = pos and score[i] <= exit_
        pend_atr = atr[i]
    if pos:
        mult *= (1 - fee)
        r[-1] = (1 + r[-1]) * (1 - fee) - 1
        trades.append((mult - 1, e - ebar))
    return r, trades


def calc_sharpe(rr, ppy):
    sd = rr.std()
    return float(rr.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


def max_dd(eq):
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def prepare(con, symbols, iv, limit, min_bars):
    P = {}
    for sym in symbols:
        df = load_df(con, sym, iv, limit)
        if len(df) < W + min_bars:
            continue
        df = add_indicators(df)
        F = build_features(df).values
        c = df["close"].values
        P[sym] = dict(F=F, n=len(df), o=df.open.tolist(), h=df.high.tolist(), l=df.low.tolist(),
                      c=c.tolist(), c_np=c, adx=df.adx.fillna(0).tolist(), adx_np=df.adx.fillna(0).values,
                      atr=df.atr.fillna(0).tolist(),
                      atrp=np.maximum((df.atr / df.close).fillna(1e-3).values, 1e-6))
    return P


def seg_bounds(n, a, b):
    return W + int((n - W) * a), W + int((n - W) * b)


def eval_segment(P, p, a, b, fee, slip, ppy):
    w, out = wvec(p), []
    for sym, d in P.items():
        s, e = seg_bounds(d["n"], a, b)
        score = (d["F"] @ w).tolist()
        r, tr = simulate(d["o"], d["h"], d["l"], d["c"], score, d["adx"], d["atr"], s, e, p, fee, slip)
        rr = np.asarray(r)
        eq = np.cumprod(1 + rr)
        out.append(dict(sym=sym, ret=float(eq[-1] - 1), sharpe=calc_sharpe(rr, ppy), mdd=max_dd(eq),
                        n=len(tr), bh=d["c"][e - 1] / d["c"][s - 1] - 1))
    return out


def agg(res):
    return dict(sharpe=float(np.mean([x["sharpe"] for x in res])), ret=float(np.mean([x["ret"] for x in res])),
                mdd=float(np.mean([x["mdd"] for x in res])), bh=float(np.mean([x["bh"] for x in res])),
                n=int(sum(x["n"] for x in res)))


def ref_fwd(P, p, a, b, h):
    """Kỳ vọng từ backtest: sau mỗi nhãn xu hướng, giá h nến sau đi bao nhiêu (để đối chiếu với live)."""
    w, acc = wvec(p), {}
    for d in P.values():
        s, e = seg_bounds(d["n"], a, b)
        n, c = d["n"], d["c_np"]
        fwd = np.full(n, np.nan)
        fwd[:-h] = c[h:] / c[:-h] - 1
        reg = regime_arr(d["F"] @ w, d["adx_np"], p)[s:e]
        f = fwd[s:e]
        for rg in ("UP", "DOWN", "SIDEWAYS", "MIXED"):
            m = (reg == rg) & ~np.isnan(f)
            acc.setdefault(rg, []).extend(f[m].tolist())
    return {rg: {"mean": float(np.mean(v)), "n": len(v)} for rg, v in acc.items() if v}


# ==========================================================================
# 4. HỌC: SINH ỨNG VIÊN -> CHỌN TRÊN VALIDATION -> KIỂM TRA TRÊN HOLDOUT
# ==========================================================================
def ridge(X, y, lam):
    n, k = X.shape
    X1 = np.hstack([X, np.ones((n, 1))])
    A = X1.T @ X1 / n
    A[:k, :k] += lam * np.eye(k)  # không phạt hệ số chặn (nó hấp thụ xu hướng chung của thị trường)
    return np.linalg.solve(A, X1.T @ y / n)[:k]


def normalize(w):
    s = np.abs(w).sum()
    return None if s < 1e-9 else w * (len(BASE_FEATURES) / s)  # cùng thang đo với chiến lược gốc


def train_matrix(P, h):
    X, Y = [], []
    for d in P.values():
        e = seg_bounds(d["n"], *TRAIN)[1] - h  # bỏ h nến cuối train để nhãn không "chạm" sang validation
        idx = np.arange(W, e)
        fwd = d["c_np"][idx + h] / d["c_np"][idx] - 1
        Y.append(np.clip(fwd / (d["atrp"][idx] * math.sqrt(h)), -3, 3))
        X.append(d["F"][idx])
    return np.vstack(X), np.concatenate(Y)


def gen_candidates(champ, P, h, rng, n_mut):
    cands = {}

    def add(w, entry, ex, sl, origin):
        wn = normalize(w)
        if wn is None or ex >= entry:
            return
        p = {"weights": {f: round(float(x), 3) for f, x in zip(FEATURES, wn)}, "entry": float(entry),
             "exit": float(ex), "sl_atr": float(sl), "adx_min": 20.0, "origin": origin}
        cands[json.dumps([p["weights"], p["entry"], p["exit"], p["sl_atr"]], sort_keys=True)] = p

    X, Y = train_matrix(P, h)
    for lam in (0.02, 0.2, 1.0):
        w = ridge(X, Y, lam)
        for nonneg in (False, True):
            w2 = np.clip(w, 0, None) if nonneg else w
            for entry in (2, 3, 4, 5):
                for ex in (-1, 0, 1):
                    for sl in (0, 2.5):
                        add(w2, entry, ex, sl, f"ridge lam={lam}{' >=0' if nonneg else ''}")
    wc, wr = wvec(champ), np.clip(ridge(X, Y, 0.2), 0, None)
    if normalize(wr) is not None and normalize(wc) is not None:
        wb = 0.5 * normalize(wc) + 0.5 * normalize(wr)
        for entry in (3, 4):
            for ex in (0, 1):
                add(wb, entry, ex, champ["sl_atr"], "blend champion+ridge")
    for _ in range(n_mut):
        w = wc * np.exp(rng.normal(0, 0.35, len(wc)))
        w = w + (wc == 0) * rng.normal(0, 0.15, len(wc)) * (rng.random(len(wc)) < 0.3)
        if rng.random() < 0.25:
            w[rng.integers(len(w))] = 0
        entry = max(1.0, champ["entry"] + float(rng.choice([-1, -0.5, 0, 0.5, 1])))
        ex = min(champ["exit"] + float(rng.choice([-1, -0.5, 0, 0.5, 1])), entry - 0.5)
        add(w, entry, ex, float(rng.choice([0, 2, 2.5, 3])), "mutation")
    return list(cands.values())


def get_active(con, iv):
    row = con.execute("SELECT version, params FROM strategies WHERE interval=? AND active=1", (iv,)).fetchone()
    if row:
        return row[0], json.loads(row[1])
    p = default_params()
    con.execute("INSERT INTO strategies(interval,version,params,active,created_at,note) VALUES(?,?,?,?,?,?)",
                (iv, 1, json.dumps(p), 1, now_iso(), "baseline"))
    con.commit()
    return 1, p


def log_learn(con, iv, ver, decision, reason, detail):
    con.execute("INSERT INTO learn_log(ts,interval,champion,decision,reason,detail) VALUES(?,?,?,?,?,?)",
                (now_iso(), iv, ver, decision, reason, json.dumps(detail, ensure_ascii=False)))
    con.commit()
    log.info("[%s] %s: %s", iv, decision.upper(), reason)


def learn_cycle(cfg, con, iv, why):
    ver, champ = get_active(con, iv)
    h, fee, slip, ppy = cfg["horizon_bars"], cfg["fee"], cfg["slip"], periods_per_year(iv)
    syms = resolve_symbols(cfg, con)
    P = prepare(con, syms, iv, cfg["history_bars"], cfg["min_bars_learn"])
    meta_set(con, f"last_learn:{iv}", time.time())
    if len(P) < 5:
        log_learn(con, iv, ver, "skip", f"chỉ có {len(P)} token đủ dữ liệu (cần >= 5)", {})
        return
    log.info("[%s] Bắt đầu học (%s) trên %d token", iv, why, len(P))
    count = int(meta_get(con, "learn_count") or 0)
    meta_set(con, "learn_count", count + 1)
    rng = np.random.default_rng(cfg["seed"] + count)

    cands = gen_candidates(champ, P, h, rng, cfg["n_mutations"])
    champ_val = agg(eval_segment(P, champ, *VAL, fee, slip, ppy))
    scored = []
    for c in cands:
        a = agg(eval_segment(P, c, *VAL, fee, slip, ppy))
        if a["n"] >= cfg["min_trades_total"] and a["ret"] > 0:
            scored.append((a["sharpe"], c, a))
    detail = {"candidates": len(cands), "qualified_on_val": len(scored), "why": why,
              "champion_val": champ_val}
    if not scored:
        return log_learn(con, iv, ver, "keep", "không ứng viên nào đạt điều kiện tối thiểu trên validation", detail)

    _, best, best_val = max(scored, key=lambda t: t[0])
    best_train = agg(eval_segment(P, best, *TRAIN, fee, slip, ppy))
    detail.update(challenger=best, challenger_val=best_val, challenger_train=best_train)
    if best_train["sharpe"] <= 0:
        return log_learn(con, iv, ver, "keep", "ứng viên tốt nhất trên validation lại không có lãi trên train "
                         "(nghi chỉ khớp ngẫu nhiên)", detail)

    ho_new, ho_old = eval_segment(P, best, *HOLD, fee, slip, ppy), eval_segment(P, champ, *HOLD, fee, slip, ppy)
    A, B = agg(ho_new), agg(ho_old)
    frac = float(np.mean([x["sharpe"] > y["sharpe"] for x, y in zip(ho_new, ho_old)]))
    last_promo = con.execute("SELECT MAX(created_at) FROM strategies WHERE interval=? AND note LIKE 'promoted%'",
                             (iv,)).fetchone()[0]
    hours = ((datetime.now(timezone.utc) - datetime.fromisoformat(last_promo).replace(tzinfo=timezone.utc))
             .total_seconds() / 3600) if last_promo else 1e9
    checks = [
        (f"Sharpe holdout hơn chiến lược cũ >= {cfg['promote_margin_sharpe']:g} ({A['sharpe']:.2f} vs {B['sharpe']:.2f})",
         A["sharpe"] >= B["sharpe"] + cfg["promote_margin_sharpe"]),
        (f"lợi nhuận holdout trung bình > 0 ({A['ret'] * 100:+.1f}%)", A["ret"] > 0),
        (f"thắng ở >= {cfg['promote_min_symbols_improved'] * 100:.0f}% token ({frac * 100:.0f}%)",
         frac >= cfg["promote_min_symbols_improved"]),
        (f"đủ {cfg['min_trades_total']}+ lệnh holdout ({A['n']})", A["n"] >= cfg["min_trades_total"]),
        (f"drawdown không tệ hơn quá {cfg['promote_max_dd_worse'] * 100:.0f}đ ({A['mdd'] * 100:.1f}% vs {B['mdd'] * 100:.1f}%)",
         A["mdd"] >= B["mdd"] - cfg["promote_max_dd_worse"]),
        (f"ngoài thời gian chờ {cfg['promote_cooldown_hours']}h kể từ lần nâng cấp trước",
         hours >= cfg["promote_cooldown_hours"]),
    ]
    detail.update(holdout_challenger=A, holdout_champion=B, symbols_improved=frac,
                  checks=[{"check": t, "pass": bool(ok)} for t, ok in checks])
    failed = [t for t, ok in checks if not ok]
    if failed:
        return log_learn(con, iv, ver, "keep", "giữ chiến lược cũ - chưa đạt: " + "; ".join(failed), detail)

    best["ref_fwd"] = ref_fwd(P, best, *HOLD, h)
    best["parent"] = ver
    new_ver = con.execute("SELECT MAX(version) FROM strategies WHERE interval=?", (iv,)).fetchone()[0] + 1
    con.execute("UPDATE strategies SET active=0 WHERE interval=?", (iv,))
    con.execute("INSERT INTO strategies(interval,version,params,active,created_at,note) VALUES(?,?,?,?,?,?)",
                (iv, new_ver, json.dumps(best), 1, now_iso(), f"promoted from v{ver} ({best['origin']})"))
    con.commit()
    log_learn(con, iv, ver, "promote", f"nâng cấp v{ver} -> v{new_ver} ({best['origin']})", detail)


def ensure_ref(cfg, con, iv, ver, p):
    """Gắn kỳ vọng backtest cho chiến lược gốc nếu chưa có, để đối chiếu live."""
    if "ref_fwd" in p:
        return p
    P = prepare(con, resolve_symbols(cfg, con), iv, cfg["history_bars"], cfg["min_bars_learn"])
    if len(P) >= 3:
        p["ref_fwd"] = ref_fwd(P, p, *HOLD, cfg["horizon_bars"])
        con.execute("UPDATE strategies SET params=? WHERE interval=? AND version=?", (json.dumps(p), iv, ver))
        con.commit()
    return p


# ==========================================================================
# 5. SỔ TÍN HIỆU LIVE + ĐỐI CHIẾU VỚI GIÁ THỰC TẾ
# ==========================================================================
def log_signals(con, cfg, iv, symbols, ver, p):
    w, rows = wvec(p), []
    for sym in symbols:
        df = load_df(con, sym, iv, cfg["signal_bars"])
        if len(df) < W + 50:
            continue
        df = add_indicators(df)
        F = build_features(df).values
        score, adx = float(F[-1] @ w), float(df.adx.iloc[-1])
        reg = str(regime_arr(np.array([score]), np.array([adx]), p)[0])
        side = "LONG" if reg == "UP" else ("EXIT" if score <= p["exit"] else "HOLD")
        close, atrp = float(df.close.iloc[-1]), float(df.atr.iloc[-1] / df.close.iloc[-1])
        ot = int(df.open_time.iloc[-1])
        hist = con.execute("SELECT side,regime FROM signals WHERE symbol=? AND interval=? AND open_time<? "
                           "ORDER BY open_time DESC LIMIT 12", (sym, iv, ot)).fetchall()
        bpd = max(1, int(round(86400000 / interval_ms(iv))))
        chg = lambda k: (close / float(df.close.iloc[-1 - k]) - 1) if len(df) > k + 1 else None
        con.execute("INSERT OR IGNORE INTO signals(symbol,interval,open_time,version,score,regime,side,adx,rsi,"
                    "close,atrp) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (sym, iv, ot, ver, score, reg, side, adx, float(df.rsi.iloc[-1]), close, atrp))
        rows.append(dict(sym=sym, close=close, score=score, adx=adx, rsi=float(df.rsi.iloc[-1]), regime=reg,
                         side=side, ot=ot, prev_side=hist[0][0] if hist else None,
                         prev_regime=hist[0][1] if hist else None, had_long=any(h[0] == "LONG" for h in hist),
                         brkv=float(F[-1][FEATURES.index("breakout_vol")]), r1d=chg(bpd), r7d=chg(7 * bpd)))
    con.commit()
    return rows


def evaluate_matured(con, cfg):
    """Đối chiếu: dự báo đã ghi sổ -> giá thực tế sau `horizon_bars` nến."""
    h, done = cfg["horizon_bars"], 0
    pending = con.execute("SELECT symbol,interval,open_time,close,regime,atrp FROM signals WHERE evaluated=0").fetchall()
    for sym, iv, ot, close, reg, atrp in pending:
        r = con.execute("SELECT close FROM candles WHERE symbol=? AND interval=? AND open_time=?",
                        (sym, iv, ot + h * interval_ms(iv))).fetchone()
        if not r:
            continue
        fwd = r[0] / close - 1
        hit = (fwd > 0) if reg == "UP" else (fwd < 0) if reg == "DOWN" else \
              (abs(fwd) <= atrp * math.sqrt(h)) if reg == "SIDEWAYS" else None
        con.execute("UPDATE signals SET evaluated=1, fwd_ret=?, hit=? WHERE symbol=? AND interval=? AND open_time=?",
                    (fwd, None if hit is None else int(hit), sym, iv, ot))
        done += 1
    con.commit()
    if done:
        log.info("Đã đối chiếu %d dự báo với giá thực tế", done)
    return done


def detect_drift(con, cfg, iv, ver):
    n, avg, hit = con.execute("SELECT COUNT(*),AVG(fwd_ret),AVG(hit) FROM signals WHERE interval=? AND version=? "
                              "AND evaluated=1 AND side='LONG'", (iv, ver)).fetchone()
    return bool(n and n >= cfg["drift_min_signals"] and avg < 0 and hit is not None and hit < 0.45)


def live_section(con, cfg, iv, ver, p):
    out = [f"ĐỐI CHIẾU LIVE (v{ver}, sau {cfg['horizon_bars']} nến) so với kỳ vọng backtest"]
    rows = con.execute("SELECT regime,COUNT(*),AVG(fwd_ret),AVG(hit) FROM signals WHERE interval=? AND version=? "
                       "AND evaluated=1 GROUP BY regime", (iv, ver)).fetchall()
    if not rows:
        total = con.execute("SELECT COUNT(*) FROM signals WHERE interval=? AND version=?", (iv, ver)).fetchone()[0]
        return "\n".join(out + [f"  Chưa có dự báo nào đủ thời gian đối chiếu (đã ghi sổ {total} tín hiệu)."])
    out.append(f"  {'Nhãn':<10}{'Số mẫu':>8}{'TB live':>10}{'% đúng':>9}{'TB backtest':>13}")
    ref = p.get("ref_fwd", {})
    for rg, n, avg, hit in sorted(rows, key=lambda r: ["UP", "DOWN", "SIDEWAYS", "MIXED"].index(r[0])):
        rf = f"{ref[rg]['mean'] * 100:+.2f}%" if rg in ref else "n/a"
        hit_s = f"{hit * 100:.0f}%" if hit is not None else "-"
        out.append(f"  {rg:<10}{n:>8}{avg * 100:>+9.2f}%{hit_s:>9}{rf:>13}")
    if detect_drift(con, cfg, iv, ver):
        out.append("  ! CẢNH BÁO: hiệu quả live của tín hiệu MUA đã suy giảm -> sẽ kích hoạt học lại")
    return "\n".join(out)


# ==========================================================================
# 6. BÁO CÁO + QUY TRÌNH TỰ ĐỘNG
# ==========================================================================
def build_report(con, cfg, iv, rows, ver, p):
    cnt = {k: sum(r["regime"] == k for r in rows) for k in ("UP", "DOWN", "SIDEWAYS", "MIXED")}
    out = [f"{'=' * 72}", f"TRENDBOT {iv} | {now_iso()} UTC | chiến lược v{ver}", describe(p),
           f"Tổng quan {len(rows)} token: tăng {cnt['UP']} | giảm {cnt['DOWN']} | đi ngang {cnt['SIDEWAYS']} | "
           f"không rõ {cnt['MIXED']}", "-" * 72,
           f"{'Token':<11}{'Giá':>12}{'Điểm':>7}{'ADX':>6}{'RSI':>6}  {'Nhãn':<9}{'Tín hiệu'}"]
    for r in sorted(rows, key=lambda r: -r["score"]):
        act = {"LONG": "MUA/GIỮ", "EXIT": "THOÁT/ĐỨNG NGOÀI", "HOLD": "CHỜ"}[r["side"]]
        out.append(f"{r['sym']:<11}{r['close']:>12,.6g}{r['score']:>7.1f}{r['adx']:>6.1f}{r['rsi']:>6.1f}  "
                   f"{r['regime']:<9}{act}")
    out += ["-" * 72, live_section(con, cfg, iv, ver, p)]
    return "\n".join(out)


def learn_due(con, cfg, iv, force):
    if force:
        return "thủ công"
    last = meta_get(con, f"last_learn:{iv}")
    if last is None:
        return "lần đầu"
    if time.time() - float(last) >= cfg["learn_every_hours"] * 3600:
        return "định kỳ"
    if detect_drift(con, cfg, iv, get_active(con, iv)[0]):
        return "phát hiện suy giảm live"
    return None


def run_once(cfg, con, home, force_learn=False, allow_learn=True):
    symbols = resolve_symbols(cfg, con)
    refresh_data(cfg, con, symbols)
    evaluate_matured(con, cfg)
    slot = digest_due(con, cfg) if tg_ready(cfg) else None
    digest_ok = True
    for iv in cfg["intervals"]:
        ver, p = get_active(con, iv)
        if allow_learn:
            why = learn_due(con, cfg, iv, force_learn)
            if why:
                try:
                    learn_cycle(cfg, con, iv, why)
                except Exception:
                    log.exception("Lỗi chu trình học")
                ver, p = get_active(con, iv)
        p = ensure_ref(cfg, con, iv, ver, p)
        rows = log_signals(con, cfg, iv, symbols, ver, p)
        rep = build_report(con, cfg, iv, rows, ver, p)
        (home / "reports").mkdir(exist_ok=True)
        (home / "reports" / f"{iv}_latest.txt").write_text(rep, encoding="utf-8")
        print("\n" + rep)
        try:
            send_alerts(con, cfg, iv, rows, ver)
            if slot:
                if tg_send(cfg, build_digest(con, cfg, iv, rows, ver, p)):
                    save_digest_snapshot(con, iv, rows)
                    log.info("[%s] Đã gửi bản tin tổng hợp Telegram (%s)", iv, slot)
                else:
                    digest_ok = False
        except Exception:
            digest_ok = False
            log.exception("Lỗi khi gửi Telegram")
    if slot and digest_ok:
        meta_set(con, "last_digest_slot", slot)


# ==========================================================================
# 7. TELEGRAM: CẢNH BÁO TỨC THỜI + BẢN TIN TỔNG HỢP
# ==========================================================================
REG_VI = {"UP": "Tăng", "DOWN": "Giảm", "SIDEWAYS": "Đi ngang", "MIXED": "Không rõ"}
EVENT_ORDER = ["NEW_LONG", "EXIT", "BREAKOUT_UP", "BREAKOUT_DN", "RSI_HIGH", "RSI_LOW"]
esc = html.escape


def short(sym):
    return sym[:-4] if sym.endswith("USDT") else sym


def px(x):
    return f"{x:,.6g}"


def pc(x):
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def tg_creds(cfg):
    return (os.environ.get("TELEGRAM_BOT_TOKEN") or cfg.get("telegram_token") or "",
            os.environ.get("TELEGRAM_CHAT_ID") or str(cfg.get("telegram_chat_id") or ""))


def tg_ready(cfg):
    t, c = tg_creds(cfg)
    return bool(t and c)


def _scrub(s, token):
    """Không bao giờ để token lọt vào log (URL của Telegram chứa token)."""
    return str(s).replace(token, "***") if token else str(s)


def split_message(text, limit=3800):
    chunks, cur = [], ""
    for ln in text.split("\n"):
        if cur and len(cur) + len(ln) + 1 > limit:
            chunks.append(cur)
            cur = ln
        else:
            cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        chunks.append(cur)
    return chunks


def tg_send(cfg, text):
    token, chat = tg_creds(cfg)
    if not (token and chat):
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    for chunk in split_message(text):
        sent = False
        for attempt in range(3):
            try:
                r = requests.post(url, json={"chat_id": chat, "text": chunk, "parse_mode": "HTML",
                                             "disable_web_page_preview": True}, timeout=15)
            except requests.RequestException as e:
                log.warning("Telegram lỗi mạng: %s", _scrub(e, token))
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200:
                sent = True
                break
            if r.status_code == 429:
                try:
                    wait = int(r.json().get("parameters", {}).get("retry_after", 5))
                except Exception:
                    wait = 5
                time.sleep(min(wait, 60))
                continue
            log.warning("Telegram từ chối (HTTP %s): %s", r.status_code, _scrub(r.text[:200], token))
            return False
        if not sent:
            return False
    return True


# ---- Cảnh báo tức thời ------------------------------------------------------
def collect_events(cfg, rows):
    evs = []
    for r in rows:
        ps = r.get("prev_side")
        if ps is not None:  # lần chạy đầu chưa có lịch sử -> không báo để tránh tràn tin
            if r["side"] == "LONG" and ps != "LONG":
                evs.append((r, "NEW_LONG", "🟢", "Tín hiệu MUA mới"))
            elif r["side"] == "EXIT" and ps != "EXIT" and r["had_long"]:
                evs.append((r, "EXIT", "🔴", "Tín hiệu THOÁT (mất xu hướng tăng)"))
        if r["brkv"] > 0:
            evs.append((r, "BREAKOUT_UP", "⚡", "Phá đỉnh 20 nến kèm volume lớn"))
        elif r["brkv"] < 0:
            evs.append((r, "BREAKOUT_DN", "⚠️", "Thủng đáy 20 nến kèm volume lớn"))
        if r["rsi"] >= cfg["alert_rsi_high"]:
            evs.append((r, "RSI_HIGH", "🌡", f"RSI quá mua (>= {cfg['alert_rsi_high']})"))
        elif r["rsi"] <= cfg["alert_rsi_low"]:
            evs.append((r, "RSI_LOW", "🧊", f"RSI quá bán (<= {cfg['alert_rsi_low']})"))
    return evs


def filter_new_events(con, cfg, iv, evs):
    out, cooldown = [], cfg["alert_cooldown_hours"] * 3600
    for r, ev, icon, label in evs:
        if con.execute("SELECT 1 FROM alerts WHERE symbol=? AND interval=? AND event=? AND open_time=?",
                       (r["sym"], iv, ev, r["ot"])).fetchone():
            continue
        last = con.execute("SELECT MAX(ts) FROM alerts WHERE symbol=? AND interval=? AND event=?",
                           (r["sym"], iv, ev)).fetchone()[0]
        if last and time.time() - last < cooldown:
            continue
        out.append((r, ev, icon, label))
    return out


def system_events(con, cfg, iv, ver):
    """Sự kiện của chính bot: nâng cấp / quay lại chiến lược, suy giảm hiệu quả live."""
    key = f"last_notified_learn:{iv}"
    max_id = con.execute("SELECT COALESCE(MAX(id),0) FROM learn_log WHERE interval=?", (iv,)).fetchone()[0]
    if meta_get(con, key) is None:
        meta_set(con, key, max_id)  # lần đầu bật Telegram: bỏ qua lịch sử cũ
        last_id = max_id
    else:
        last_id = int(meta_get(con, key))
    lines = [f"🧠 {esc(reason)}" for _, reason in con.execute(
        "SELECT id,reason FROM learn_log WHERE interval=? AND id>? AND decision IN ('promote','rollback') "
        "ORDER BY id", (iv, last_id))]
    day, ev = int(time.time() // 86400), f"DRIFT_v{ver}"
    drift = detect_drift(con, cfg, iv, ver) and not con.execute(
        "SELECT 1 FROM alerts WHERE symbol='*' AND interval=? AND event=? AND open_time=?", (iv, ev, day)).fetchone()
    if drift:
        lines.append(f"⚠️ Hiệu quả LIVE của chiến lược v{ver} đang suy giảm - bot sẽ học lại để tìm phiên bản tốt hơn")

    def commit():
        meta_set(con, key, max_id)
        if drift:
            con.execute("INSERT OR IGNORE INTO alerts VALUES('*',?,?,?,?)", (iv, ev, day, time.time()))
            con.commit()
    return lines, commit


def build_alert(iv, evs, sys_lines):
    L = [f"🔔 <b>TRENDBOT {iv}</b> · cảnh báo"]
    groups = {}
    for r, ev, icon, label in evs:
        groups.setdefault(ev, (icon, label, []))[2].append(r)
    for ev in EVENT_ORDER:
        if ev not in groups:
            continue
        icon, label, rs = groups[ev]
        L.append(f"\n{icon} <b>{esc(label)}</b>")
        for r in rs[:8]:
            L.append(f"• <b>{esc(short(r['sym']))}</b> {px(r['close'])} · điểm {r['score']:.0f} · "
                     f"ADX {r['adx']:.0f} · RSI {r['rsi']:.0f}")
        if len(rs) > 8:
            L.append(f"… và {len(rs) - 8} token khác")
    if sys_lines:
        L += [""] + sys_lines
    return "\n".join(L)


def send_alerts(con, cfg, iv, rows, ver):
    if not (cfg["telegram_alerts"] and tg_ready(cfg)):
        return
    evs = filter_new_events(con, cfg, iv, collect_events(cfg, rows))
    sys_lines, commit = system_events(con, cfg, iv, ver)
    if not evs and not sys_lines:
        return
    if tg_send(cfg, build_alert(iv, evs, sys_lines)):
        con.executemany("INSERT OR IGNORE INTO alerts VALUES(?,?,?,?,?)",
                        [(r["sym"], iv, ev, r["ot"], time.time()) for r, ev, _, _ in evs])
        con.commit()
        commit()
        log.info("[%s] Đã gửi cảnh báo Telegram (%d sự kiện token, %d sự kiện hệ thống)", iv, len(evs), len(sys_lines))


# ---- Bản tin tổng hợp ----------------------------------------------------------
def local_now(cfg):
    return datetime.now(timezone.utc) + timedelta(hours=cfg["timezone_offset_hours"])


def digest_due(con, cfg):
    ln = local_now(cfg)
    today, now_s = ln.strftime("%Y-%m-%d"), ln.strftime("%Y-%m-%d %H:%M")
    due = [f"{today} {t}" for t in sorted(cfg["digest_times"]) if f"{today} {t}" <= now_s]
    if not due:
        return None
    last = meta_get(con, "last_digest_slot")
    return due[-1] if (last is None or due[-1] > last) else None


def build_digest(con, cfg, iv, rows, ver, p):
    n_top = cfg["digest_top_n"]
    snap = json.loads(meta_get(con, f"digest_snapshot:{iv}") or "null")
    cnt = Counter(r["regime"] for r in rows)

    def delta(k):
        if not snap:
            return ""
        d = cnt.get(k, 0) - snap["counts"].get(k, 0)
        return f" ({d:+d})" if d else ""

    L = [f"📊 <b>TRENDBOT {iv}</b> · {local_now(cfg):%d/%m %H:%M}", f"Chiến lược v{ver}", "",
         f"<b>Toàn thị trường</b> ({len(rows)} token" + (", so với bản tin trước" if snap else "") + ")",
         f"🟢 Tăng {cnt['UP']}{delta('UP')} · 🔴 Giảm {cnt['DOWN']}{delta('DOWN')} · "
         f"⚪ Đi ngang {cnt['SIDEWAYS']}{delta('SIDEWAYS')} · 🟡 Không rõ {cnt['MIXED']}{delta('MIXED')}"]
    btc = next((r for r in rows if r["sym"] == "BTCUSDT"), None)
    if btc:
        L.append(f"BTC: {REG_VI[btc['regime']]} · điểm {btc['score']:.0f} · ADX {btc['adx']:.0f} · "
                 f"24h {pc(btc['r1d'])} · 7d {pc(btc['r7d'])}")

    def line(r):
        return (f"• <b>{esc(short(r['sym']))}</b> {px(r['close'])} · điểm {r['score']:.0f} · ADX {r['adx']:.0f} · "
                f"24h {pc(r['r1d'])} · 7d {pc(r['r7d'])}")

    strong = sorted((r for r in rows if r["regime"] == "UP"), key=lambda r: (-r["score"], -r["adx"]))[:n_top]
    if strong:
        L += ["", "🟢 <b>Xu hướng tăng mạnh nhất</b>"] + [line(r) for r in strong]
    weak = sorted((r for r in rows if r["regime"] == "DOWN"), key=lambda r: (r["score"], -r["adx"]))[:3]
    if weak:
        L += ["", "🔴 <b>Yếu nhất</b>"] + [line(r) for r in weak]

    if snap:
        flips = [r for r in rows if snap["regimes"].get(r["sym"]) not in (None, r["regime"])]
        flips.sort(key=lambda r: (r["regime"] not in ("UP", "DOWN"), -abs(r["score"])))
        if flips:
            L += ["", "🔄 <b>Đổi trạng thái từ bản tin trước</b>"]
            L += [f"• <b>{esc(short(r['sym']))}</b>: {REG_VI[snap['regimes'][r['sym']]]} → {REG_VI[r['regime']]}"
                  for r in flips[:8]]
            if len(flips) > 8:
                L.append(f"… và {len(flips) - 8} token khác")
    brk = [r for r in rows if r["brkv"] != 0]
    if brk:
        L += ["", "⚡ <b>Breakout kèm volume (nến mới nhất)</b>"]
        L += [f"• <b>{esc(short(r['sym']))}</b>: {'phá đỉnh' if r['brkv'] > 0 else 'thủng đáy'} · {px(r['close'])}"
              for r in brk[:6]]
    ext = [r for r in rows if r["rsi"] >= cfg["alert_rsi_high"] or r["rsi"] <= cfg["alert_rsi_low"]]
    if ext:
        L += ["", "🌡 <b>RSI cực đoan</b>"]
        L += [f"• <b>{esc(short(r['sym']))}</b>: RSI {r['rsi']:.0f} ({'quá mua' if r['rsi'] > 50 else 'quá bán'})"
              for r in sorted(ext, key=lambda r: -abs(r["rsi"] - 50))[:6]]

    # Đối chiếu live: dự báo MUA đã ghi sổ so với giá thực tế
    n, avg, hit = con.execute("SELECT COUNT(*),AVG(fwd_ret),AVG(hit) FROM signals WHERE interval=? AND version=? "
                              "AND evaluated=1 AND side='LONG'", (iv, ver)).fetchone()
    ref = p.get("ref_fwd", {}).get("UP")
    L += ["", f"🧪 <b>Đối chiếu live</b> ({cfg['horizon_bars']} nến sau tín hiệu)"]
    if n:
        L.append(f"Tín hiệu MUA: {n} mẫu · TB {avg * 100:+.2f}% · đúng {hit * 100:.0f}%" +
                 (f" · backtest kỳ vọng {ref['mean'] * 100:+.2f}%" if ref else ""))
    else:
        total = con.execute("SELECT COUNT(*) FROM signals WHERE interval=? AND version=?", (iv, ver)).fetchone()[0]
        L.append(f"Chưa đủ dữ liệu đối chiếu (đã ghi sổ {total} tín hiệu)")

    decisions = con.execute("SELECT decision,COUNT(*) FROM learn_log WHERE interval=? AND ts>=datetime('now','-1 day') "
                            "GROUP BY decision", (iv,)).fetchall()
    last = con.execute("SELECT decision,reason FROM learn_log WHERE interval=? ORDER BY id DESC LIMIT 1", (iv,)).fetchone()
    if last:
        summary = ", ".join(f"{d} ×{c}" for d, c in decisions) or "không có chu trình học mới"
        L += ["", "🧠 <b>Học & chiến lược</b> (24h qua)", f"{esc(summary)}",
              f"Gần nhất: {esc(last[0].upper())} - {esc(last[1][:160])}"]

    latest = max((r["ot"] for r in rows), default=0)
    if latest and time.time() * 1000 - (latest + interval_ms(iv)) > 2 * interval_ms(iv):
        L += ["", "⚠️ Dữ liệu đang chậm hơn 2 nến - kiểm tra kết nối Binance"]
    L += ["", "<i>Chỉ mang tính tham khảo, không phải lời khuyên đầu tư.</i>"]
    return "\n".join(L)


def save_digest_snapshot(con, iv, rows):
    meta_set(con, f"digest_snapshot:{iv}", json.dumps(
        {"regimes": {r["sym"]: r["regime"] for r in rows}, "counts": dict(Counter(r["regime"] for r in rows)),
         "ts": time.time()}))


# ---- Lệnh người dùng -----------------------------------------------------------
def refresh_data(cfg, con, symbols):
    for iv in cfg["intervals"]:
        new = 0
        for sym in symbols:
            try:
                new += update_candles(con, sym, iv, cfg["history_bars"])
            except Exception as e:
                log.warning("Lỗi tải %s %s: %s", sym, iv, e)
        log.info("[%s] Đã cập nhật %d token, %d nến mới", iv, len(symbols), new)


def plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def cmd_digest(cfg, con, a):
    symbols = resolve_symbols(cfg, con)
    refresh_data(cfg, con, symbols)
    evaluate_matured(con, cfg)
    for iv in cfg["intervals"]:
        ver, p = get_active(con, iv)
        p = ensure_ref(cfg, con, iv, ver, p)
        rows = log_signals(con, cfg, iv, symbols, ver, p)
        text = build_digest(con, cfg, iv, rows, ver, p)
        print("\n" + plain(text))
        if a.dry:
            continue
        if not tg_ready(cfg):
            print("\n! Chưa cấu hình Telegram. Chạy: python3 trendbot.py telegram-setup --token <TOKEN>")
        elif tg_send(cfg, text):
            save_digest_snapshot(con, iv, rows)
            print(f"\n✓ Đã gửi bản tin {iv} tới Telegram")
        else:
            print("\n✗ Gửi Telegram thất bại, xem trendbot.log")


SETUP_GUIDE = """Cách lấy token Telegram bot (làm 1 lần, ~1 phút):
  1. Mở Telegram, tìm @BotFather, gửi /newbot, đặt tên -> nhận TOKEN dạng 123456:ABC-DEF...
  2. Mở cuộc trò chuyện với bot vừa tạo và bấm Start (hoặc gửi một tin bất kỳ).
     Muốn nhận trong nhóm: thêm bot vào nhóm rồi gửi một tin trong nhóm.
  3. Chạy:  python3 trendbot.py telegram-setup --token <TOKEN>
Token là mật khẩu của bot: không chia sẻ/commit lên git. Có thể dùng biến môi trường
TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID thay vì lưu trong config.json."""


def cmd_telegram_setup(cfg, home, a):
    token, chat = tg_creds(cfg)
    token = a.token or token
    if not token:
        print(SETUP_GUIDE)
        return
    if a.token or not chat:
        try:
            r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15)
        except requests.RequestException as e:
            sys.exit(f"Không kết nối được Telegram: {_scrub(e, token)}")
        if r.status_code != 200:
            sys.exit(f"Token không hợp lệ hoặc Telegram từ chối (HTTP {r.status_code}).")
        chat_id = None
        for u in reversed(r.json().get("result", [])):
            m = u.get("message") or u.get("edited_message") or u.get("channel_post") or {}
            if m.get("chat", {}).get("id") is not None:
                chat_id = m["chat"]["id"]
                break
        if chat_id is None:
            sys.exit("Chưa thấy tin nhắn nào gửi tới bot. Hãy mở bot trong Telegram, bấm Start/gửi một tin, rồi chạy lại.")
        path = home / "config.json"
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(DEFAULT_CFG)
        raw["telegram_token"], raw["telegram_chat_id"] = token, str(chat_id)
        path.write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(path, 0o600)  # chỉ chủ file đọc được
        except OSError:
            pass
        cfg["telegram_token"], cfg["telegram_chat_id"] = token, str(chat_id)
        print(f"Đã lưu cấu hình Telegram vào {path} (chat_id {chat_id})")
    ok = tg_send(cfg, "✅ <b>TRENDBOT</b> đã kết nối Telegram thành công.\n"
                      f"Bản tin tổng hợp: {esc(', '.join(cfg['digest_times']))} (UTC{cfg['timezone_offset_hours']:+d}). "
                      "Cảnh báo sự kiện quan trọng sẽ gửi ngay khi xuất hiện.")
    print("✓ Đã gửi tin nhắn thử, kiểm tra Telegram của bạn." if ok else "✗ Gửi thử thất bại, xem trendbot.log")


def cmd_status(cfg, con):
    for iv in cfg["intervals"]:
        ver, p = get_active(con, iv)
        print(f"\n[{iv}] Chiến lược đang dùng: v{ver}  ({p.get('origin')})\n  {describe(p)}")
        print("  Lịch sử phiên bản:")
        for v, note, ts in con.execute("SELECT version,note,created_at FROM strategies WHERE interval=? "
                                       "ORDER BY version", (iv,)):
            print(f"    v{v}  {ts}  {note}")
        print("  Lịch sử học gần đây:")
        for ts, dec, reason in con.execute("SELECT ts,decision,reason FROM learn_log WHERE interval=? "
                                           "ORDER BY id DESC LIMIT 6", (iv,)):
            print(f"    {ts}  {dec.upper():<8}{reason[:150]}")
        print("\n" + live_section(con, cfg, iv, ver, p))
    n = con.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
    print(f"\nKho dữ liệu: {n:,} nến")


def cmd_backtest(cfg, con, a):
    sym, iv = a.symbol.upper(), a.interval or cfg["intervals"][0]
    update_candles(con, sym, iv, cfg["history_bars"])
    P = prepare(con, [sym], iv, cfg["history_bars"], 300)
    if not P:
        sys.exit("Không đủ dữ liệu để backtest.")
    ver, p = get_active(con, iv)
    ppy = periods_per_year(iv)
    n = P[sym]["n"]
    print(f"\nBACKTEST {sym} {iv} | {n - W} nến | phí {cfg['fee'] * 100:.2f}% + trượt giá {cfg['slip'] * 100:.3f}%/chiều")
    print(f"  Đang dùng v{ver}: {describe(p)}")
    print(f"\n  {'Giai đoạn':<12}{'Chiến lược':>34}{'Chiến lược gốc v1':>34}{'Mua&giữ':>10}")
    for name, seg in (("Train", TRAIN), ("Validation", VAL), ("Holdout", HOLD)):
        res = []
        for pp in (p, default_params()):
            x = eval_segment(P, pp, *seg, cfg["fee"], cfg["slip"], ppy)[0]
            res.append(f"{x['ret'] * 100:+7.1f}% Sh {x['sharpe']:5.2f} DD {x['mdd'] * 100:6.1f}% {x['n']:>3} lệnh")
        bh = eval_segment(P, p, *seg, cfg["fee"], cfg["slip"], ppy)[0]["bh"]
        print(f"  {name:<12}{res[0]:>34}{res[1]:>34}{bh * 100:>+9.1f}%")
    print("\n  Lưu ý: Holdout là giai đoạn mới nhất; hãy so sánh nhiều token bằng lệnh `learn`/`status`.")


def cmd_rollback(cfg, con, a):
    iv = a.interval or cfg["intervals"][0]
    ver, _ = get_active(con, iv)
    prev = con.execute("SELECT version FROM strategies WHERE interval=? AND version<? ORDER BY version DESC LIMIT 1",
                       (iv, ver)).fetchone()
    if not prev:
        sys.exit(f"v{ver} là phiên bản đầu tiên, không có gì để quay lại.")
    con.execute("UPDATE strategies SET active=CASE WHEN version=? THEN 1 ELSE 0 END WHERE interval=?", (prev[0], iv))
    con.commit()
    log_learn(con, iv, ver, "rollback", f"quay lại v{prev[0]} theo yêu cầu", {})


# ==========================================================================
def setup(home):
    home.mkdir(parents=True, exist_ok=True)
    path = home / "config.json"
    cfg = dict(DEFAULT_CFG)
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(DEFAULT_CFG, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã tạo file cấu hình: {path}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(home / "trendbot.log", encoding="utf-8")])
    con = sqlite3.connect(home / "trendbot.db")
    con.executescript(SCHEMA)
    return cfg, con


def main():
    ap = argparse.ArgumentParser(description="Bot phân tích xu hướng tự học (Binance, chỉ đọc dữ liệu)")
    ap.add_argument("--home", default="trendbot_data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("once"); o.add_argument("--no-learn", action="store_true")
    sub.add_parser("run")
    le = sub.add_parser("learn"); le.add_argument("--force", action="store_true")
    sub.add_parser("status")
    b = sub.add_parser("backtest"); b.add_argument("symbol"); b.add_argument("--interval")
    r = sub.add_parser("rollback"); r.add_argument("--interval")
    dg = sub.add_parser("digest"); dg.add_argument("--dry", action="store_true", help="chỉ in ra, không gửi Telegram")
    ts = sub.add_parser("telegram-setup"); ts.add_argument("--token", help="token từ @BotFather")
    a = ap.parse_args()

    home = Path(a.home)
    cfg, con = setup(home)
    try:
        if a.cmd == "once":
            run_once(cfg, con, home, allow_learn=not a.no_learn)
        elif a.cmd == "run":
            log.info("Chạy tự động, kiểm tra mỗi %s phút. Nhấn Ctrl+C để dừng.", cfg["check_every_minutes"])
            while True:
                try:
                    run_once(cfg, con, home)
                except Exception:
                    log.exception("Lỗi trong vòng chạy, sẽ thử lại ở vòng sau")
                time.sleep(cfg["check_every_minutes"] * 60)
        elif a.cmd == "learn":
            run_once(cfg, con, home, force_learn=a.force)
        elif a.cmd == "status":
            cmd_status(cfg, con)
        elif a.cmd == "backtest":
            cmd_backtest(cfg, con, a)
        elif a.cmd == "rollback":
            cmd_rollback(cfg, con, a)
        elif a.cmd == "digest":
            cmd_digest(cfg, con, a)
        elif a.cmd == "telegram-setup":
            cmd_telegram_setup(cfg, home, a)
    except KeyboardInterrupt:
        print("\nĐã dừng.")


if __name__ == "__main__":
    main()