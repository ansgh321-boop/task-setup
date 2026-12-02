import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}

ELASTIC_WATCHLIST = {
    "NRG", "TSLA", "DLTR", "VRT", "MRNA",
    "FANG", "EL", "OXY", "INCY", "UBER",
}

WEIGHTS = (0.50, 0.25, 0.25)
ADD_BUY_2ND_DROP = 0.05
ADD_BUY_3RD_DROP = 0.10
MAX_SEED_LOSS_PCT = 0.10
MIN_PROFIT_MARGIN = 0.02


def get_sp500_info() -> pd.DataFrame:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df[["Ticker", "Security", "GICS Sector"]]


def check_macd_mode(hist_vals, i: int, mode: str) -> bool:
    h0, h1, h2 = hist_vals[i], hist_vals[i - 1], hist_vals[i - 2]
    if h0 >= 0:
        return False
    if mode == "strict":
        return h0 > h1
    if mode == "opt1_no_accel":
        # 전일 대비 음수 폭이 15% 이상 커지지 않았으면 허용 (h0, h1 모두 음수이므로 h0 >= h1 * 1.15)
        return h0 >= h1 * 1.15
    if mode == "opt2_2day":
        return (h0 > h1) or (h1 > h2)
    if mode == "opt3_neg_only":
        return True
    return False


def run_backtest_single(t_df: pd.DataFrame, threshold: float, mode: str) -> list[float]:
    if len(t_df) < 100:
        return []

    close = t_df["Close"]
    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=20).mean()
    disp20 = (close / ma20) * 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line

    opens = t_df["Open"].values
    highs = t_df["High"].values
    lows = t_df["Low"].values
    closes = close.values
    ma5_vals = ma5.values
    ma20_vals = ma20.values
    disp20_vals = disp20.values
    hist_vals = hist.values

    trades: list[float] = []
    stage = 0
    entry1 = shares = invested = avg_price = stop_loss = realized_pnl = 0.0

    for i in range(55, len(t_df)):
        if pd.isna(disp20_vals[i - 2]) or pd.isna(ma5_vals[i]):
            continue

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if stage in (1, 2):
            trig2 = entry1 * (1.0 - ADD_BUY_2ND_DROP)
            trig3 = entry1 * (1.0 - ADD_BUY_3RD_DROP)

            if stage == 1 and l <= trig2:
                entry2 = min(o, trig2)
                shares += WEIGHTS[1] / entry2
                invested += WEIGHTS[1]
                avg_price = invested / shares
                stage = 2

            if stage == 2 and l <= trig3:
                entry3 = min(o, trig3)
                shares += WEIGHTS[2] / entry3
                invested = 1.0
                avg_price = invested / shares
                stop_loss = avg_price * (1.0 - MAX_SEED_LOSS_PCT)
                stage = 3
                if l <= stop_loss:
                    exit_price = min(o, stop_loss)
                    trades.append(invested * ((exit_price - avg_price) / avg_price) * 100)
                    stage = 0
                continue

            if h >= ma20_vals[i] and max(o, ma20_vals[i]) >= avg_price * (1.0 + MIN_PROFIT_MARGIN):
                tp1_price = max(o, ma20_vals[i])
                realized_pnl = (invested * 0.5) * ((tp1_price - avg_price) / avg_price) * 100
                shares *= 0.5
                invested *= 0.5
                stage = 4
            continue

        if stage == 3:
            if l <= stop_loss:
                exit_price = min(o, stop_loss)
                trades.append(invested * ((exit_price - avg_price) / avg_price) * 100)
                stage = 0
            elif h >= ma20_vals[i] and max(o, ma20_vals[i]) >= avg_price * (1.0 + MIN_PROFIT_MARGIN):
                tp1_price = max(o, ma20_vals[i])
                realized_pnl = (invested * 0.5) * ((tp1_price - avg_price) / avg_price) * 100
                shares *= 0.5
                invested *= 0.5
                stage = 4
            continue

        if stage == 4:
            if l <= avg_price:
                exit_price = min(o, avg_price)
                trades.append(realized_pnl + invested * ((exit_price - avg_price) / avg_price) * 100)
                stage = 0
            elif c < ma5_vals[i]:
                trades.append(realized_pnl + invested * ((c - avg_price) / avg_price) * 100)
                stage = 0
            continue

        oversold_3d = (
            disp20_vals[i - 2] <= threshold
            and disp20_vals[i - 1] <= threshold
            and disp20_vals[i] <= threshold
        )
        macd_ok = check_macd_mode(hist_vals, i, mode)

        candle_range = h - l
        lower_wick = min(o, c) - l
        body = abs(c - o)
        is_long_lower_wick = candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body
        is_bullish_hold = (c > o) and (l >= lows[i - 1] * 0.995)

        if oversold_3d and macd_ok and (is_long_lower_wick or is_bullish_hold):
            stage = 1
            entry1 = c
            invested = WEIGHTS[0]
            shares = invested / entry1
            avg_price = entry1
            realized_pnl = 0.0

    return trades


def summarize(rets: list[float]) -> str:
    if not rets:
        return "거래 없음"
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    wr = len(wins) / len(rets) * 100
    avg = sum(rets) / len(rets)
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.0
    return f"총 {len(rets)}회 | 승률 {wr:.1f}% | 평균 {avg:+.2f}% | PF {pf:.2f}"


def main():
    sp500_df = get_sp500_info()
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))

    modes = {
        "strict": "기존 엄격 (오늘 > 어제)",
        "opt1_no_accel": "옵션1: 15% 이상 급락가속 제외",
        "opt2_2day": "옵션2: 2일 내 한 번이라도 축소",
        "opt3_neg_only": "옵션3: 히스토그램 음수(<0)만 확인",
    }
    all_rets = {m: [] for m in modes}
    ela_rets = {m: [] for m in modes}

    chunk_size = 100
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        data = yf.download(chunk, period="15y", interval="1d", auto_adjust=True, progress=False, threads=True)
        if data.empty:
            continue
        is_multi = isinstance(data.columns, pd.MultiIndex)
        for ticker in chunk:
            try:
                t_df = pd.DataFrame({
                    "Open": data["Open"][ticker],
                    "High": data["High"][ticker],
                    "Low": data["Low"][ticker],
                    "Close": data["Close"][ticker],
                }).dropna() if is_multi else data[["Open", "High", "Low", "Close"]].dropna()
            except KeyError:
                continue

            threshold = 85.0 if sector_map.get(ticker, "") in HIGH_VOL_SECTORS else 90.0
            for m in modes:
                rets = run_backtest_single(t_df, threshold, m)
                all_rets[m].extend(rets)
                if ticker in ELASTIC_WATCHLIST:
                    ela_rets[m].extend(rets)

    lines = ["=== MACD 조건 완화별 15년 백테스트 비교 리포트 ===", ""]
    lines.append("[1. S&P 500 전 종목 기준]")
    for m, label in modes.items():
        lines.append(f"- {label}: {summarize(all_rets[m])}")

    lines.append("")
    lines.append("[2. 핵심 TOP 10 종목군 기준]")
    for m, label in modes.items():
        lines.append(f"- {label}: {summarize(ela_rets[m])}")

    summary_text = "\n".join(lines)
    os.makedirs("data", exist_ok=True)
    with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(summary_text)


if __name__ == "__main__":
    main()
