import os
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 섹터별 20일 이격도 과매도 기준 (고변동성 85, 일반 90)
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}

ADD_BUY_2ND_DROP = 0.05   # 1차 매수가 대비 -5% 도달 시 2차 매수 (1/3)
ADD_BUY_3RD_DROP = 0.10   # 1차 매수가 대비 -10% 도달 시 3차 매수 (1/3)
MAX_SEED_LOSS_PCT = 0.10  # 총 시드머니 기준 -10% 도달 시 전량 손절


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


def run_backtest_single(
    t_df: pd.DataFrame, threshold: float
) -> tuple[dict | None, list[tuple[float, str]]]:
    if len(t_df) < 100:
        return None, []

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

    unit = 1.0 / 3.0
    trades: list[tuple[float, str]] = []
    stage = 0  # 0: 미보유, 1: 1차(1/3), 2: 2차(2/3), 3: 3차(3/3)
    entry1 = 0.0
    shares = 0.0
    invested = 0.0
    avg_price = 0.0
    stop_loss = 0.0

    for i in range(55, len(t_df)):
        if pd.isna(disp20_vals[i - 2]):
            continue

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if stage == 1:
            trig2 = entry1 * (1.0 - ADD_BUY_2ND_DROP)
            trig3 = entry1 * (1.0 - ADD_BUY_3RD_DROP)

            if l <= trig2:
                entry2 = min(o, trig2)
                shares += unit / entry2
                invested += unit
                avg_price = invested / shares
                stage = 2

                # 같은 날 -10%까지 급락한 경우 3차 매수까지 연속 처리
                if l <= trig3:
                    entry3 = min(o, trig3)
                    shares += unit / entry3
                    invested = 1.0
                    avg_price = invested / shares
                    stop_loss = avg_price * (1.0 - MAX_SEED_LOSS_PCT)
                    stage = 3

                    if l <= stop_loss:
                        exit_price = min(o, stop_loss)
                        ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                        trades.append((ret_pct, "stop_loss"))
                        stage = 0
            elif h >= ma20_vals[i]:
                exit_price = max(o, ma20_vals[i])
                ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((ret_pct, "win_1st" if ret_pct > 0 else "loss_ma20"))
                stage = 0
            continue

        if stage == 2:
            trig3 = entry1 * (1.0 - ADD_BUY_3RD_DROP)

            if l <= trig3:
                entry3 = min(o, trig3)
                shares += unit / entry3
                invested = 1.0
                avg_price = invested / shares
                stop_loss = avg_price * (1.0 - MAX_SEED_LOSS_PCT)
                stage = 3

                if l <= stop_loss:
                    exit_price = min(o, stop_loss)
                    ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                    trades.append((ret_pct, "stop_loss"))
                    stage = 0
            elif h >= ma20_vals[i]:
                exit_price = max(o, ma20_vals[i])
                ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((ret_pct, "win_2nd" if ret_pct > 0 else "loss_ma20"))
                stage = 0
            continue

        if stage == 3:
            # 총 시드 기준 -10% 손절 (보수적 우선 체크)
            if l <= stop_loss:
                exit_price = min(o, stop_loss)
                ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((ret_pct, "stop_loss"))
                stage = 0
            elif h >= ma20_vals[i]:
                exit_price = max(o, ma20_vals[i])
                ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((ret_pct, "win_3rd" if ret_pct > 0 else "loss_ma20"))
                stage = 0
            continue

        # 진입 조건 (50일선 상승 필터 제외)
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
            candle_range > 0
            and (lower_wick / candle_range) >= 0.35
            and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= lows[i - 1] * 0.995)

        if oversold_3d and macd_shrinking and (is_long_lower_wick or is_bullish_hold):
            stage = 1
            entry1 = c
            shares = unit / entry1
            invested = unit
            avg_price = entry1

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


def main():
    sp500_df = get_sp500_info()
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    print(f"총 {len(tickers)}개 S&P 500 종목 3분할(총 시드 -10% 손절) 15년 백테스트 시작...")
    results = []
    all_trades: list[tuple[float, str]] = []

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
            f.write("백테스트 조건을 충족한 거래 기록이 없습니다.\n")
        return

    all_rets = [r for r, _ in all_trades]
    total_wins = [r for r in all_rets if r > 0]
    total_losses = [r for r in all_rets if r <= 0]
    overall_wr = (len(total_wins) / len(all_rets)) * 100
    overall_avg = sum(all_rets) / len(all_rets)
    overall_pf = (sum(total_wins) / abs(sum(total_losses))) if total_losses else 99.0

    win_1st_cnt = sum(1 for _, o in all_trades if o == "win_1st")
    win_2nd_cnt = sum(1 for _, o in all_trades if o == "win_2nd")
    win_3rd_cnt = sum(1 for _, o in all_trades if o == "win_3rd")
    loss_ma20_cnt = sum(1 for _, o in all_trades if o == "loss_ma20")
    stop_cnt = sum(1 for _, o in all_trades if o == "stop_loss")

    filtered = res_df[res_df["Trades"] >= 10].copy()
    min_trades_label = 10
    if len(filtered) < 10:
        filtered = res_df[res_df["Trades"] >= 5].copy()
        min_trades_label = 5

    filtered = filtered.sort_values(
        by=["Win_Rate(%)", "Profit_Factor", "Avg_Return(%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    filtered.to_csv("data/backtest_15y_results.csv", index=False, encoding="utf-8-sig")

    summary_lines = [
        "=== S&P 500 3분할(총 시드 -10% 손절) 15년 백테스트 결과 ===",
        "조건: 50일선 제외 / 이격도 85·90 이하 3일 / 1차(1/3) → -5% 2차(1/3) → -10% 3차(1/3) → 총 시드 -10% 손절",
        "",
        "[S&P 500 전체 통합 성적 (총 시드머니 기준)]",
        f"- 총 매매 횟수: {len(all_rets)}회 (승: {len(total_wins)}회)",
        f"  · 1차 매수 후 20일선 익절: {win_1st_cnt}회",
        f"  · 2차 매수(-5%) 후 20일선 익절: {win_2nd_cnt}회",
        f"  · 3차 매수(-10%) 후 20일선 익절: {win_3rd_cnt}회",
        f"  · 20일선 도달했으나 평단 아래 청산: {loss_ma20_cnt}회",
        f"  · 총 시드 -10% 최종 손절: {stop_cnt}회",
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
