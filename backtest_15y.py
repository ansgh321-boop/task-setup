import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 러셀 2000 고변동성 섹터 분류
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
    "Technology",
    "Health Care",
    "Biotechnology",
}

# 비대칭 3분할 비중 및 익절·손절 규칙 (S&P 500 확정본 동일)
WEIGHTS = (0.50, 0.25, 0.25)
ADD_BUY_2ND_DROP = 0.05    # 1차 매수가 대비 -5%
ADD_BUY_3RD_DROP = 0.10    # 1차 매수가 대비 -10%
MAX_SEED_LOSS_PCT = 0.10   # 총 시드머니 기준 -10% 도달 시 전량 손절
MIN_PROFIT_MARGIN = 0.02   # 20일선 익절 시 최소 +2.0% 수익 확보
MAX_TEST_STOCKS = 800      # 실행 시간 안정을 위한 유동성 상위 800개 종목 제한


def get_russell2000_info() -> pd.DataFrame:
    """iShares Russell 2000 ETF(IWM) 공식 보유 종목 CSV에서 러셀 2000 구성종목을 가져옵니다."""
    url = (
        "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
        "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()

    lines = resp.text.splitlines()
    header_idx = next(
        (i for i, line in enumerate(lines) if line.startswith("Ticker,Name,Sector")),
        None,
    )
    if header_idx is None:
        raise ValueError("IWM 보유 종목 테이블 헤더를 찾지 못했습니다.")

    csv_body = "\n".join(lines[header_idx:])
    df = pd.read_csv(StringIO(csv_body))

    if "Asset Class" in df.columns:
        df = df[df["Asset Class"] == "Equity"].copy()

    df["Ticker"] = (
        df["Ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
    )
    df = df[df["Ticker"].str.match(r"^[A-Z]{1,5}(-[A-Z])?$")].copy()

    if "Weight (%)" in df.columns:
        df["Weight"] = pd.to_numeric(df["Weight (%)"], errors="coerce").fillna(0)
        df = df.sort_values("Weight", ascending=False)

    df = df.drop_duplicates(subset=["Ticker"]).head(MAX_TEST_STOCKS).reset_index(drop=True)
    return df[["Ticker", "Name", "Sector"]]


def run_backtest_single(
    t_df: pd.DataFrame, threshold: float
) -> tuple[dict | None, list[tuple[float, str]]]:
    if len(t_df) < 100:
        return None, []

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

    trades: list[tuple[float, str]] = []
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
                    trades.append((invested * ((exit_price - avg_price) / avg_price) * 100, "stop_loss"))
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
                trades.append((invested * ((exit_price - avg_price) / avg_price) * 100, "stop_loss"))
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
                trades.append(
                    (realized_pnl + invested * ((exit_price - avg_price) / avg_price) * 100, "split_be")
                )
                stage = 0
            elif c < ma5_vals[i]:
                trades.append(
                    (realized_pnl + invested * ((c - avg_price) / avg_price) * 100, "split_ma5")
                )
                stage = 0
            continue

        # 확정된 3중 진입 조건 (이격도 3일 과매도 + MACD 음수 축소 + 하락 멈춤 캔들)
        oversold_3d = (
            disp20_vals[i - 2] <= threshold
            and disp20_vals[i - 1] <= threshold
            and disp20_vals[i] <= threshold
        )
        macd_shrinking = (hist_vals[i] < 0) and (hist_vals[i] > hist_vals[i - 1])

        candle_range = h - l
        lower_wick = min(o, c) - l
        body = abs(c - o)
        is_long_lower_wick = (
            candle_range > 0 and (lower_wick / candle_range) >= 0.35 and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= lows[i - 1] * 0.995)

        if oversold_3d and macd_shrinking and (is_long_lower_wick or is_bullish_hold):
            stage = 1
            entry1 = c
            invested = WEIGHTS[0]
            shares = invested / entry1
            avg_price = entry1
            realized_pnl = 0.0

    if not trades:
        return None, []

    rets = [r for r, _ in trades]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    win_rate = (len(wins) / len(rets)) * 100
    avg_return = sum(rets) / len(rets)
    total_loss = abs(sum(losses))
    profit_factor = (sum(wins) / total_loss) if total_loss > 0 else 99.0

    stats = {
        "Trades": len(rets),
        "Wins": len(wins),
        "Win_Rate(%)": round(win_rate, 1),
        "Avg_Return(%)": round(avg_return, 2),
        "Profit_Factor": round(profit_factor, 2),
    }
    return stats, trades


def format_summary_block(trade_list: list[tuple[float, str]]) -> str:
    if not trade_list:
        return "- 거래 기록 없음"
    rets = [r for r, _ in trade_list]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    wr = (len(wins) / len(rets)) * 100
    avg = sum(rets) / len(rets)
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.0
    split_ma5 = sum(1 for _, o in trade_list if o == "split_ma5")
    split_be = sum(1 for _, o in trade_list if o == "split_be")
    stop_cnt = sum(1 for _, o in trade_list if o == "stop_loss")
    return (
        f"- 총 매매 횟수: {len(rets)}회 (승: {len(wins)}회)\n"
        f"  · 20일선 절반 익절 + 5일선 추세
