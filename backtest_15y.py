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

# 개선 ④: 탄력성 검증 상위 10종목군 (직전 3분할 백테스트 상위권)
ELASTIC_WATCHLIST = {
    "NRG", "UBER", "ILMN", "MRNA", "VRT",
    "INCY", "PSX", "STLD", "TSLA", "FANG",
}

# 개선 ①: 비대칭 3분할 비중 (1차 50%, 2차 25%, 3차 25%)
WEIGHTS = (0.50, 0.25, 0.25)
ADD_BUY_2ND_DROP = 0.05    # 1차 매수가 대비 -5%
ADD_BUY_3RD_DROP = 0.10    # 1차 매수가 대비 -10%
MAX_SEED_LOSS_PCT = 0.10   # 총 시드머니 기준 -10% 도달 시 전량 손절
MIN_PROFIT_MARGIN = 0.02   # 개선 ③: 20일선 익절 시 최소 +2.0% 수익 확보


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
    # stage: 0=미보유, 1=1차(50%), 2=2차(75%), 3=3차(100%), 4=20일선 절반익절 후 5일선 추세홀딩
    stage = 0
    entry1 = 0.0
    shares = 0.0
    invested = 0.0
    avg_price = 0.0
    stop_loss = 0.0
    realized_pnl = 0.0

    for i in range(55, len(t_df)):
        if pd.isna(disp20_vals[i - 2]) or pd.isna(ma5_vals[i]):
            continue

        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        if stage == 1:
            trig2 = entry1 * (1.0 - ADD_BUY_2ND_DROP)
            trig3 = entry1 * (1.0 - ADD_BUY_3RD_DROP)

            if l <= trig2:
                entry2 = min(o, trig2)
                shares += WEIGHTS[1] / entry2
                invested += WEIGHTS[1]
                avg_price = invested / shares
                stage = 2

                if l <= trig3:
                    entry3 = min(o, trig3)
                    shares += WEIGHTS[2] / entry3
                    invested = 1.0
                    avg_price = invested / shares
                    stop_loss = avg_price * (1.0 - MAX_SEED_LOSS_PCT)
                    stage = 3

                    if l <= stop_loss:
                        exit_price = min(o, stop_loss)
                        ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                        trades.append((ret_pct, "stop_loss"))
                        stage = 0
            elif h >= ma20_vals[i] and max(o, ma20_vals[i]) >= avg_price * (1.0 + MIN_PROFIT_MARGIN):
                tp1_price = max(o, ma20_vals[i])
                half_inv = invested * 0.5
                realized_pnl = half_inv * ((tp1_price - avg_price) / avg_price) * 100
                shares *= 0.5
                invested *= 0.5
                stage = 4
            continue

        if stage == 2:
            trig3 = entry1 * (1.0 - ADD_BUY_3RD_DROP)

            if l <= trig3:
                entry3 = min(o, trig3)
                shares += WEIGHTS[2] / entry3
                invested = 1.0
                avg_price = invested / shares
                stop_loss = avg_price * (1.0 - MAX_SEED_LOSS_PCT)
                stage = 3

                if l <= stop_loss:
                    exit_price = min(o, stop_loss)
                    ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                    trades.append((ret_pct, "stop_loss"))
                    stage = 0
            elif h >= ma20_vals[i] and max(o, ma20_vals[i]) >= avg_price * (1.0 + MIN_PROFIT_MARGIN):
                tp1_price = max(o, ma20_vals[i])
                half_inv = invested * 0.5
                realized_pnl = half_inv * ((tp1_price - avg_price) / avg_price) * 100
                shares *= 0.5
                invested *= 0.5
                stage = 4
            continue

        if stage == 3:
            if l <= stop_loss:
                exit_price = min(o, stop_loss)
                ret_pct = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((ret_pct, "stop_loss"))
                stage = 0
            elif h >= ma20_vals[i] and max(o, ma20_vals[i]) >= avg_price * (1.0 + MIN_PROFIT_MARGIN):
                tp1_price = max(o, ma20_vals[i])
                half_inv = invested * 0.5
                realized_pnl = half_inv * ((tp1_price - avg_price) / avg_price) * 100
                shares *= 0.5
                invested *= 0.5
                stage = 4
            continue

        if stage == 4:
            # 잔여 50% 물량: 본전 이탈 시 보호 청산, 그 외엔 종가 기준 5일선 이탈 시 추세 익절
            if l <= avg_price:
                exit_price = min(o, avg_price)
                rem_pnl = invested * ((exit_price - avg_price) / avg_price) * 100
                trades.append((realized_pnl + rem_pnl, "split_be"))
                stage = 0
            elif c < ma5_vals[i]:
                rem_pnl = invested * ((c - avg_price) / avg_price) * 100
                trades.append((realized_pnl + rem_pnl, "split_ma5"))
                stage = 0
            continue

        # 진입 조건 (50일선 제외)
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


def summarize_trades(trade_list: list[tuple[float, str]]) -> dict:
    rets = [r for r, _ in trade_list]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    wr = (len(wins) / len(rets)) * 100 if rets else 0.0
    avg = (sum(rets) / len(rets)) if rets else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.0
    return {
        "total": len(rets),
        "wins": len(wins),
        "wr": wr,
        "avg": avg,
        "pf": pf,
        "split_ma5": sum(1 for _, o in trade_list if o == "split_ma5"),
        "split_be": sum(1 for _, o in trade_list if o == "split_be"),
        "stop_loss": sum(1 for _, o in trade_list if o == "stop_loss"),
    }


def main():
    sp500_df = get_sp500_info()
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    print(f"총 {len(tickers)}개 S&P 500 종목 수익률 개선(①~④) 15년 백테스트 시작...")
    results = []
    all_trades: list[tuple[float, str]] = []
    elastic_trades: list[tuple[float, str]] = []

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
                if ticker in ELASTIC_WATCHLIST:
                    elastic_trades.extend(trades)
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

    s_all = summarize_trades(all_trades)
    s_ela = summarize_trades(elastic_trades)

    filtered = res_df[res_df["Trades"] >= 10].copy()
    min_trades_label = 10
    if len(filtered) < 10:
        filtered = res_df[res_df["Trades"] >= 5].copy()
        min_trades_label = 5

    # 수익률 개선 테스트이므로 손익비(PF) → 평균수익률 → 승률 순 정렬
    filtered = filtered.sort_values(
        by=["Profit_Factor", "Avg_Return(%)", "Win_Rate(%)"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    filtered.to_csv("data/backtest_15y_results.csv", index=False, encoding="utf-8-sig")

    summary_lines = [
        "=== S&P 500 수익률 개선(①~④) 15년 백테스트 결과 ===",
        "조건: 비중 50:25:25 / 20일선(+2%↑) 절반익절 + 5일선 이탈 청산 / 총 시드 -10% 손절",
        "",
        "[1. S&P 500 전 종목 통합 성적 (개선 ①+②+③)]",
        f"- 총 매매 횟수: {s_all['total']}회 (승: {s_all['wins']}회)",
        f"  · 20일선 절반 익절 + 5일선 추세 익절: {s_all['split_ma5']}회",
        f"  · 20일선 절반 익절 + 잔여 본전 청산: {s_all['split_be']}회",
        f"  · 총 시드 -10% 최종 손절: {s_all['stop_loss']}회",
        f"- 전체 승률: {s_all['wr']:.1f}%",
        f"- 1회 평균 수익률: {s_all['avg']:.2f}%",
        f"- 전체 손익비(PF): {s_all['pf']:.2f}",
        "",
        "[2. 탄력성 검증 핵심 10종목군 압축 성적 (개선 ①+②+③+④)]",
        f"- 총 매매 횟수: {s_ela['total']}회 (승: {s_ela['wins']}회)",
        f"- 전체 승률: {s_ela['wr']:.1f}%",
        f"- 1회 평균 수익률: {s_ela['avg']:.2f}%",
        f"- 전체 손익비(PF): {s_ela['pf']:.2f}",
        "",
        f"[손익비·수익률 TOP 3 기업 (최소 {min_trades_label}회 이상 매매)]",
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
