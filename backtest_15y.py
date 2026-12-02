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
    """러셀 2000 구성종목 리스트를 다중 소스(GitHub/iShares/SEC)로 안전하게 수집합니다."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "text/csv,text/plain,*/*",
    }

    # 1순위: 공개된 러셀 2000 / 중소형주 구성종목 CSV (차단 없음)
    candidate_urls = [
        "https://raw.githubusercontent.com/ikostanov/Russell2000/master/russell_2000.csv",
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
    ]
    try:
        resp = requests.get(candidate_urls[0], headers=headers, timeout=15)
        if resp.status_code == 200 and len(resp.text) > 1000:
            df = pd.read_csv(StringIO(resp.text))
            ticker_col = next((c for c in df.columns if "symbol" in c.lower() or "ticker" in c.lower()), df.columns[0])
            name_col = next((c for c in df.columns if "name" in c.lower() or "company" in c.lower()), ticker_col)
            sec_col = next((c for c in df.columns if "sector" in c.lower()), None)

            out = pd.DataFrame()
            out["Ticker"] = df[ticker_col].astype(str).str.strip().str.replace(".", "-", regex=False)
            out["Name"] = df[name_col].astype(str).str.strip()
            out["Sector"] = df[sec_col].astype(str).str.strip() if sec_col else "Unknown"
            out = out[out["Ticker"].str.match(r"^[A-Z]{1,5}(-[A-Z])?$")].drop_duplicates("Ticker")
            if len(out) >= 500:
                print(f"GitHub 데이터셋에서 러셀 2000 {len(out)}개 종목 로드 완료")
                return out.head(MAX_TEST_STOCKS).reset_index(drop=True)
    except Exception as e:
        print(f"1순위 소스 건너뜀: {e}")

    # 2순위: iShares Russell 2000 ETF(IWM) 공식 CSV
    try:
        iwm_url = (
            "https://www.ishares.com/us/products/239710/ishares-russell-2000-etf/"
            "1467271812596.ajax?fileType=csv&fileName=IWM_holdings&dataType=fund"
        )
        resp = requests.get(iwm_url, headers=headers, timeout=20)
        if resp.status_code == 200:
            lines = resp.text.splitlines()
            header_idx = next((i for i, line in enumerate(lines) if "Ticker" in line and "Name" in line), None)
            if header_idx is not None:
                df = pd.read_csv(StringIO("\n".join(lines[header_idx:])))
                if "Asset Class" in df.columns:
                    df = df[df["Asset Class"] == "Equity"].copy()
                df["Ticker"] = df["Ticker"].astype(str).str.strip().str.replace(".", "-", regex=False)
                df = df[df["Ticker"].str.match(r"^[A-Z]{1,5}(-[A-Z])?$")].drop_duplicates("Ticker")
                if "Sector" not in df.columns:
                    df["Sector"] = "Unknown"
                if len(df) >= 500:
                    print(f"iShares IWM에서 러셀 2000 {len(df)}개 종목 로드 완료")
                    return df[["Ticker", "Name", "Sector"]].head(MAX_TEST_STOCKS).reset_index(drop=True)
    except Exception as e:
        print(f"2순위 소스 건너뜀: {e}")

    # 3순위 비상 폴백: NASDAQ Trader 전체 상장 종목 중 S&P 500 대형주 제외한 중소형주 800개 추출
    print("3순위 비상 폴백(NASDAQ 상장 중소형주 풀)으로 전환합니다...")
    sp_resp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15
    )
    sp_df = pd.read_html(StringIO(sp_resp.text))[0]
    sp500_set = set(sp_df["Symbol"].str.replace(".", "-", regex=False))

    nasdaq_resp = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt", timeout=15)
    nd_df = pd.read_csv(StringIO(nasdaq_resp.text), sep="|")
    nd_df = nd_df[(nd_df["Test Issue"] == "N") & (nd_df["ETF"] == "N")].copy()
    nd_df["Ticker"] = nd_df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    nd_df = nd_df[nd_df["Ticker"].str.match(r"^[A-Z]{1,4}$")]
    nd_df = nd_df[~nd_df["Ticker"].isin(sp500_set)].drop_duplicates("Ticker")

    out = pd.DataFrame({
        "Ticker": nd_df["Ticker"].head(MAX_TEST_STOCKS),
        "Name": nd_df["Security Name"].head(MAX_TEST_STOCKS),
        "Sector": "Unknown",
    }).reset_index(drop=True)
    return out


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
        f"  · 20일선 절반 익절 + 5일선 추세 익절: {split_ma5}회\n"
        f"  · 20일선 절반 익절 + 잔여 본전 청산: {split_be}회\n"
        f"  · 총 시드 -10% 최종 손절: {stop_cnt}회\n"
        f"- 전체 승률: {wr:.1f}%\n"
        f"- 1회 평균 수익률: {avg:+.2f}%\n"
        f"- 전체 손익비(PF): {pf:.2f}"
    )


def main():
    os.makedirs("data", exist_ok=True)
    r2k_df = get_russell2000_info()
    tickers = r2k_df["Ticker"].tolist()
    sector_map = dict(zip(r2k_df["Ticker"], r2k_df["Sector"]))
    name_map = dict(zip(r2k_df["Ticker"], r2k_df["Name"]))

    print(f"러셀 2000 {len(tickers)}개 종목 (이격도 80/85 vs 85/90 비교) 15년 백테스트 시작...")
    results_80_85 = []
    trades_80_85: list[tuple[float, str]] = []
    trades_85_90: list[tuple[float, str]] = []

    chunk_size = 100
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        print(f"데이터 다운로드 중: {start + 1} ~ {min(start + chunk_size, len(tickers))}번 종목")
        try:
            data = yf.download(
                chunk,
                period="15y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"다운로드 청크 오류 건너뜀: {e}")
            continue

        if data is None or data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for ticker in chunk:
            try:
                if is_multi:
                    if ticker not in data["Close"].columns:
                        continue
                    t_df = pd.DataFrame({
                        "Open": data["Open"][ticker],
                        "High": data["High"][ticker],
                        "Low": data["Low"][ticker],
                        "Close": data["Close"][ticker],
                    }).dropna()
                else:
                    t_df = data[["Open", "High", "Low", "Close"]].dropna()
            except Exception:
                continue

            sector = str(sector_map.get(ticker, ""))
            is_high_vol = sector in HIGH_VOL_SECTORS

            # 1) 낮춘 기준 (고변동성 80 / 일반 85)
            th_low = 80.0 if is_high_vol else 85.0
            stats_low, tr_low = run_backtest_single(t_df, th_low)
            if stats_low:
                trades_80_85.extend(tr_low)
                results_80_85.append({
                    "Ticker": ticker,
                    "Name": name_map.get(ticker, ""),
                    "Sector": sector,
                    **stats_low,
                })

            # 2) 비교용 기존 S&P 500 기준 (고변동성 85 / 일반 90)
            th_base = 85.0 if is_high_vol else 90.0
            _, tr_base = run_backtest_single(t_df, th_base)
            if tr_base:
                trades_85_90.extend(tr_base)

    res_df = pd.DataFrame(results_80_85)

    if res_df.empty or not trades_80_85:
        pd.DataFrame(columns=["Ticker", "Name", "Sector", "Trades", "Wins", "Win_Rate(%)", "Avg_Return(%)", "Profit_Factor"]).to_csv(
            "data/backtest_15y_results.csv", index=False, encoding="utf-8-sig"
        )
        with open("data/backtest_15y_summary.txt", "w", encoding="utf-8") as f
