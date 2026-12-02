import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 섹터별 20일 이격도 과매도 기준 (강화: 고변동성 85, 일반 90)
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}

HARD_STOP_PCT = 0.05  # 매수가 대비 장중 5% 하락 시 즉시 손절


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


def run_backtest_single(t_df: pd.DataFrame, threshold: float) -> tuple[dict | None, list[float]]:
    if len(t_df) < 100:
        return None, []

    close = t_df["Close"]
    ma20 = close.rolling(window=20).mean()
    ma50 = close.rolling(window=50).mean()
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
    ma50_vals = ma50.values
    disp20_vals = disp20.values
    hist_vals = hist.values

    trades = []
    in_position = False
    entry_price = 0.0
    stop_loss = 0.0
    hard_stop = 0.0

    for i in range(55, len(t_df)):
        if pd.isna(ma50_vals[i - 5]) or pd.isna(disp20_vals[i - 2]):
            continue

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if in_position:
            # 1) 비상 손절: 매수가 대비 장중 -5% 도달 시 즉시 손절 (보수적 우선 체크)
            if l <= hard_stop:
                exit_price = min(o, hard_stop)
                trades.append((exit_price - entry_price) / entry_price * 100)
                in_position = False
            # 2) 목표 매도: 장중 20일선 도달 시 전량 매도
            elif h >= ma20_vals[i]:
                exit_price = max(o, ma20_vals[i])
                trades.append((exit_price - entry_price) / entry_price * 100)
                in_position = False
            # 3) 기본 손절: 종가가 기준 캔들 저가 아래로 마감할 때 손절
            elif c < stop_loss:
                trades.append((c - entry_price) / entry_price * 100)
                in_position = False
            continue

        # 조건 1: 50일 이동평균선 상승 추세 (5거래일 전 대비 상승)
        ma50_uptrend = ma50_vals[i] > ma50_vals[i - 5]

        # 조건 2: 20일 이격도 3거래일 연속 과매도 (고변동성 85 / 일반 90 이하)
        oversold_3d = (
            disp20_vals[i - 2] <= threshold
            and disp20_vals[i - 1] <= threshold
            and disp20_vals[i] <= threshold
        )

        # 조건 3: MACD 음수 히스토그램 축소
        macd_shrinking = (hist_vals[i] < 0) and (hist_vals[i] > hist_vals[i - 1])

        # 조건 4: 하락 멈춤 캔들 (긴 아래꼬리 또는 전저점 지지 양봉)
        candle_range = h - l
        lower_wick = min(o, c) - l
        body = abs(c - o)
        is_long_lower_wick = (
            candle_range > 0
            and (lower_wick / candle_range) >= 0.35
            and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= lows[i - 1] * 0.995)

        if ma50_uptrend and oversold_3d and macd_shrinking and (is_long_lower_wick or is_bullish_hold):
            in_position = True
            entry_price = c
            stop_loss = l
            hard_stop = entry_price * (1.0 - HARD_STOP_PCT)

    if not trades:
        return None, []

    wins = [r for r in trades if r > 0]
    losses = [r for r in trades if r <= 0]
    win_rate = (len(wins) / len(trades)) * 100
    avg_return = sum(trades) / len(trades)
    total_loss = abs(sum(losses))
    profit_factor = (sum(wins) / total_loss) if total_loss > 0 else 99.0

    stats = {
        "Trades": len(trades),
        "Wins": len(wins),
        "Win_Rate(%)": round(win_rate, 1),
        "Avg_Return(%)": round(avg_return, 2),
        "Profit_Factor": round(profit_factor, 2),
    }
    return stats, trades


def main():
    sp500_df = get_sp500_info()
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    print(f"총 {len(tickers)}개 S&P 500 종목 개선 조건(이중 손절) 15년 백테스트 시작...")
    results = []
    all_trades = []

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
            threshold = 85.0 if sector in HIGH_VOL_SECTORS else 90.0
            stats, trades = run_backtest_single(t_df, threshold)
            if stats:
                all_trades.extend(trades)
                results.append({
                    "Ticker": ticker,
                    "Name": name_map.get(ticker, ""),
                    "Sector": sector,
                    **stats,
                })

    res_df = pd.DataFrame(results)
    os.makedirs("data", exist_ok=True)

    if res_df.empty or not all_trades:
        with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f:
            f.write("개선된 백테스트 조건을 충족한 거래 기록이 없습니다.\n")
        return

    total_wins = [r for r in all_trades if r > 0]
    total_losses = [r for r in all_trades if r <= 0]
    overall_wr = (len(total_wins) / len(all_trades)) * 100
    overall_avg = sum(all_trades) / len(all_trades)
    overall_pf = (sum(total_wins) / abs(sum(total_losses))) if total_losses else 99.0

    filtered = res_df[res_df["Trades"] >= 5].copy()
    min_trades_label = 5
    if len(filtered) < 10:
        filtered = res_df[res_df["Trades"] >= 3].copy()
        min_trades_label = 3

    filtered = filtered.sort_values(
        by=["Win_Rate(%)", "Profit_Factor", "Avg_Return(%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    filtered.to_csv("data/backtest_15y_results.csv", index=False, encoding="utf-8-sig")

    summary_lines = [
        "=== S&P 500 개선 조건 15년 백테스트 결과 ===",
        "조건: 종가 손절 + 장중 -5% 비상 손절 / 이격도 85·90 이하 3일 / 50일선 상승 추세",
        "",
        "[S&P 500 전체 통합 성적]",
        f"- 총 매매 횟수: {len(all_trades)}회 (승: {len(total_wins)}회)",
        f"- 전체 승률: {overall_wr:.1f}%",
        f"- 1회 평균 수익률: {overall_avg:.2f}%",
        f"- 전체 손익비(PF): {overall_pf:.2f}",
        "",
        f"[승률 TOP 3 기업 (최소 {min_trades_label}회 이상 매매)]",
        filtered.head(3).to_string(index=False),
        "",
        f"[참고: 상위 10개 기업 (최소 {min_trades_label}회 이상 매매)]",
        filtered.head(10).to_string(index=False),
    ]
    summary_text = "\n".join(summary_lines)

    with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
