import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 섹터별 20일 이격도 과매도 기준
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}


def get_sp500_info() -> pd.DataFrame:
    """위키피디아에서 최신 S&P 500 전 종목 티커와 섹터 정보를 가져옵니다."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df[["Ticker", "Security", "GICS Sector"]]


def run_backtest_single(t_df: pd.DataFrame, threshold: float) -> dict | None:
    if len(t_df) < 100:
        return None

    close = t_df["Close"]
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
    ma20_vals = ma20.values
    disp20_vals = disp20.values
    hist_vals = hist.values

    trades = []
    in_position = False
    entry_price = 0.0
    stop_loss = 0.0

    for i in range(55, len(t_df)):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if in_position:
            # 보수적 적용: 장중 손절선 이탈 여부를 먼저 체크
            if l <= stop_loss:
                exit_price = min(o, stop_loss)
                trades.append((exit_price - entry_price) / entry_price * 100)
                in_position = False
            elif h >= ma20_vals[i]:
                exit_price = max(o, ma20_vals[i])
                trades.append((exit_price - entry_price) / entry_price * 100)
                in_position = False
            continue

        # 조건 1: 20일 이격도 3거래일 연속 과매도
        oversold_3d = (
            disp20_vals[i - 2] <= threshold
            and disp20_vals[i - 1] <= threshold
            and disp20_vals[i] <= threshold
        )
        # 조건 2: MACD 음수 히스토그램 축소
        macd_shrinking = (hist_vals[i] < 0) and (hist_vals[i] > hist_vals[i - 1])
        # 조건 3: 하락 멈춤 캔들 (긴 아래꼬리 또는 전저점 지지 양봉)
        candle_range = h - l
        lower_wick = min(o, c) - l
        body = abs(c - o)
        is_long_lower_wick = (
            candle_range > 0
            and (lower_wick / candle_range) >= 0.35
            and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= lows[i - 1] * 0.995)

        if oversold_3d and macd_shrinking and (is_long_lower_wick or is_bullish_hold):
            in_position = True
            entry_price = c
            stop_loss = l

    if not trades:
        return None

    wins = [r for r in trades if r > 0]
    losses = [r for r in trades if r <= 0]
    win_rate = (len(wins) / len(trades)) * 100
    avg_return = sum(trades) / len(trades)
    total_loss = abs(sum(losses))
    profit_factor = (sum(wins) / total_loss) if total_loss > 0 else 99.0

    return {
        "Trades": len(trades),
        "Wins": len(wins),
        "Win_Rate(%)": round(win_rate, 1),
        "Avg_Return(%)": round(avg_return, 2),
        "Profit_Factor": round(profit_factor, 2),
    }


def main():
    sp500_df = get_sp500_info()
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    print(f"총 {len(tickers)}개 S&P 500 종목 15년 백테스트 시작...")
    results = []

    # 안정적인 수집을 위해 100종목씩 나누어 다운로드
    chunk_size = 100
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        print(f"데이터 다운로드 중: {start + 1} ~ {min(start + chunk_size, len(tickers))}번 종목")
        data = yf.download(
            chunk,
            period="15y",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for ticker in chunk:
            try:
                if is_multi:
                    t_df = pd.DataFrame({
                        "Open": data["Open"][ticker],
                        "High": data["High"][ticker],
                        "Low": data["Low"][ticker],
                        "Close": data["Close"][ticker],
                    }).dropna()
                else:
                    t_df = data[["Open", "High", "Low", "Close"]].dropna()
            except KeyError:
                continue

            sector = sector_map.get(ticker, "")
            threshold = 90.0 if sector in HIGH_VOL_SECTORS else 95.0
            stats = run_backtest_single(t_df, threshold)
            if stats:
                results.append({
                    "Ticker": ticker,
                    "Name": name_map.get(ticker, ""),
                    "Sector": sector,
                    **stats,
                })

    res_df = pd.DataFrame(results)
    os.makedirs("data", exist_ok=True)

    if res_df.empty:
        with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f:
            f.write("백테스트 조건을 충족한 거래 기록이 없습니다.\n")
        return

    # 15년간 10회 이상 매매 신호가 발생한 종목만 필터링 (표본 신뢰도 확보)
    filtered = res_df[res_df["Trades"] >= 10].copy()
    if len(filtered) < 3:
        filtered = res_df[res_df["Trades"] >= 5].copy()

    filtered = filtered.sort_values(
        by=["Win_Rate(%)", "Profit_Factor", "Avg_Return(%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    filtered.to_csv("data/backtest_15y_results.csv", index=False, encoding="utf-8-sig")

    summary_lines = [
        "=== S&P 500 전체 15년 백테스트 결과 (최소 10회 이상 매매 기준) ===",
        "",
        "[승률 TOP 3 기업]",
        filtered.head(3).to_string(index=False),
        "",
        "[참고: 상위 10개 기업]",
        filtered.head(10).to_string(index=False),
    ]
    summary_text = "\n".join(summary_lines)

    with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
