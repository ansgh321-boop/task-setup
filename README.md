import os
from io import StringIO
from datetime import datetime
import requests
import pandas as pd
import yfinance as yf

# 섹터별 20일 이격도 과매도 기준 (변동성이 큰 섹터는 90, 그 외 대형 가치주 섹터는 95)
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}


def get_sp500_info() -> pd.DataFrame:
    """위키피디아에서 최신 S&P 500 종목 티커와 섹터 정보를 가져옵니다."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    df = tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    df["Ticker"] = df["Symbol"].str.replace(".", "-", regex=False)
    return df[["Ticker", "Security", "GICS Sector"]]


def screen_sp500(sp500_df: pd.DataFrame) -> pd.DataFrame:
    """20일/50일 이평선, 20일 이격도(3일 유지), MACD(12,26,9) 히스토그램, 캔들을 계산합니다."""
    tickers = sp500_df["Ticker"].tolist()
    sector_map = dict(zip(sp500_df["Ticker"], sp500_df["GICS Sector"]))
    name_map = dict(zip(sp500_df["Ticker"], sp500_df["Security"]))

    # 50일선과 MACD EMA 수렴을 위해 6개월치 일봉 데이터 조회
    data = yf.download(
        tickers,
        period="6mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    open_df = data["Open"]
    high_df = data["High"]
    low_df = data["Low"]
    close_df = data["Close"]

    latest_date = close_df.dropna(how="all").index[-1].strftime("%Y-%m-%d")
    results = []

    for ticker in tickers:
        if ticker not in close_df.columns:
            continue

        t_df = pd.DataFrame({
            "Open": open_df[ticker],
            "High": high_df[ticker],
            "Low": low_df[ticker],
            "Close": close_df[ticker],
        }).dropna()

        if len(t_df) < 55:
            continue

        close = t_df["Close"]
        ma20 = close.rolling(window=20).mean()
        ma50 = close.rolling(window=50).mean()
        disp20 = (close / ma20) * 100

        # MACD (12, 26, 9)
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        hist = macd_line - signal_line

        sector = sector_map.get(ticker, "")
        threshold = 90.0 if sector in HIGH_VOL_SECTORS else 95.0

        # 조건 1: 20일 이격도 과매도 3거래일 연속 유지
        oversold_3d = bool((disp20.iloc[-3:] <= threshold).all())

        # 조건 2: MACD 음수 히스토그램이 전날보다 짧아짐 (하락세 둔화)
        macd_shrinking = bool((hist.iloc[-1] < 0) and (hist.iloc[-1] > hist.iloc[-2]))

        # 조건 3: 하락 멈춤 캔들 (긴 아래꼬리 또는 전저점 지지 양봉)
        o, h, l, c = t_df.iloc[-1][["Open", "High", "Low", "Close"]]
        prev_l = float(t_df.iloc[-2]["Low"])
        candle_range = float(h - l)
        lower_wick = float(min(o, c) - l)
        body = float(abs(c - o))

        is_long_lower_wick = (
            candle_range > 0
            and (lower_wick / candle_range) >= 0.35
            and lower_wick >= body
        )
        is_bullish_hold = (c > o) and (l >= prev_l * 0.995)
        candle_ok = bool(is_long_lower_wick or is_bullish_hold)

        if oversold_3d and macd_shrinking and candle_ok:
            status = "매수 후보 (전 조건 충족)"
        elif oversold_3d and macd_shrinking:
            status = "관심 (3일 과매도 + MACD 축소)"
        elif oversold_3d:
            status = "관찰 (3일 과매도 유지)"
        else:
            status = ""

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        change_pct = ((last_close - prev_close) / prev_close) * 100

        results.append({
            "Date": latest_date,
            "Ticker": ticker,
            "Name": name_map.get(ticker, ""),
            "Sector": sector,
            "Status": status,
            "Close": round(last_close, 2),
            "Low(손절참고)": round(float(l), 2),
            "MA20(매도목표)": round(float(ma20.iloc[-1]), 2),
            "MA50": round(float(ma50.iloc[-1]), 2),
            "Change(%)": round(change_pct, 2),
            "Disp20": round(float(disp20.iloc[-1]), 2),
            "Disp20_Threshold": threshold,
            "Oversold_3D": oversold_3d,
            "MACD_Hist": round(float(hist.iloc[-1]), 4),
            "MACD_Shrinking": macd_shrinking,
            "Candle_OK": candle_ok,
        })

    df = pd.DataFrame(results)
    return df.sort_values(by="Disp20", ascending=True).reset_index(drop=True)


def main():
    print("S&P 500 종목 목록을 불러오는 중...")
    sp500_df = get_sp500_info()
    print(f"총 {len(sp500_df)}개 종목 분석 시작...")

    result_df = screen_sp500(sp500_df)

    os.makedirs("data", exist_ok=True)
    trade_date = (
        result_df["Date"].iloc[0]
        if not result_df.empty
        else datetime.now().strftime("%Y-%m-%d")
    )

    # 전체 결과 및 조건 충족 후보 별도 저장
    all_path = f"data/sp500_all_{trade_date}.csv"
    latest_all_path = "data/latest_all.csv"
    candidates_df = result_df[result_df["Status"] != ""].copy()
    candidates_path = f"data/sp500_candidates_{trade_date}.csv"
    latest_candidates_path = "data/latest_candidates.csv"

    result_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    result_df.to_csv(latest_all_path, index=False, encoding="utf-8-sig")
    candidates_df.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    candidates_df.to_csv(latest_candidates_path, index=False, encoding="utf-8-sig")

    print(f"\n저장 완료: {all_path} (전체 {len(result_df)}개 / 후보 {len(candidates_df)}개)")
    if not candidates_df.empty:
        cols = [
            "Ticker", "Sector", "Status", "Close",
            "Low(손절참고)", "MA20(매도목표)", "Disp20", "MACD_Hist"
        ]
        print("\n[조건 충족 / 관찰 종목 리스트]")
        print(candidates_df[cols].to_string(index=False))
    else:
        print("\n오늘 3일 연속 과매도 기준을 충족한 종목이 없습니다.")


if __name__ == "__main__":
    main()
