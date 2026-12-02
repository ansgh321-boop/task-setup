import os
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import requests
import pandas as pd
import yfinance as yf

# 섹터별 20일 이격도 과매도 기준 (확정본: 고변동성 85, 일반 90)
HIGH_VOL_SECTORS = {
    "Information Technology",
    "Communication Services",
    "Consumer Discretionary",
}

# 15년 백테스트 검증 핵심 우선 종목군 (TOP 10)
ELASTIC_WATCHLIST = [
    "NRG", "TSLA", "DLTR", "VRT", "MRNA",
    "FANG", "EL", "OXY", "INCY", "UBER",
]
ELASTIC_SET = set(ELASTIC_WATCHLIST)

TARGET_COUNT = 5   # 조건 충족 시 선별할 최대 종목 수
CHUNK_SIZE = 100   # 안정적 수집을 위한 다운로드 단위


def get_ranked_sp500() -> pd.DataFrame:
    """S&P 500 전 종목을 시가총액(비중) 순위 1위부터 정렬하고 섹터 정보를 매핑합니다."""
    headers = {"User-Agent": "Mozilla/5.0"}

    wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    wiki_resp = requests.get(wiki_url, headers=headers, timeout=15)
    wiki_resp.raise_for_status()
    wiki_tables = pd.read_html(StringIO(wiki_resp.text))
    wiki_df = wiki_tables[0][["Symbol", "Security", "GICS Sector"]].copy()
    wiki_df["Ticker"] = wiki_df["Symbol"].str.replace(".", "-", regex=False)
    sector_map = dict(zip(wiki_df["Ticker"], wiki_df["GICS Sector"]))
    name_map = dict(zip(wiki_df["Ticker"], wiki_df["Security"]))

    try:
        sc_url = "https://www.slickcharts.com/sp500"
        sc_resp = requests.get(sc_url, headers=headers, timeout=15)
        sc_resp.raise_for_status()
        sc_tables = pd.read_html(StringIO(sc_resp.text))
        sc_df = sc_tables[0][["#", "Company", "Symbol"]].copy()
        sc_df["Ticker"] = (
            sc_df["Symbol"].astype(str).str.replace(".", "-", regex=False).str.strip()
        )
        sc_df["Rank"] = pd.to_numeric(sc_df["#"], errors="coerce")
        sc_df = sc_df.dropna(subset=["Rank"]).sort_values("Rank").reset_index(drop=True)
        sc_df["Rank"] = sc_df["Rank"].astype(int)
        sc_df["Name"] = sc_df["Ticker"].map(name_map).fillna(sc_df["Company"])
        sc_df["Sector"] = sc_df["Ticker"].map(sector_map).fillna("Unknown")
        return sc_df[["Rank", "Ticker", "Name", "Sector"]]
    except Exception as e:
        print(f"Slickcharts 조회 실패({e}), yfinance 시가총액 정렬로 대체합니다.")

    def fetch_mcap(ticker: str) -> tuple[str, float]:
        try:
            mcap = yf.Ticker(ticker).fast_info.get("marketCap") or 0
            return ticker, float(mcap)
        except Exception:
            return ticker, 0.0

    tickers = wiki_df["Ticker"].tolist()
    with ThreadPoolExecutor(max_workers=20) as ex:
        mcap_list = list(ex.map(fetch_mcap, tickers))

    mcap_df = pd.DataFrame(mcap_list, columns=["Ticker", "MarketCap"])
    merged = wiki_df.merge(mcap_df, on="Ticker", how="left")
    merged = merged.sort_values("MarketCap", ascending=False).reset_index(drop=True)
    merged["Rank"] = merged.index + 1
    merged = merged.rename(columns={"Security": "Name", "GICS Sector": "Sector"})
    return merged[["Rank", "Ticker", "Name", "Sector"]]


def analyze_stock(row, t_df: pd.DataFrame, latest_date: str) -> dict | None:
    """개별 종목의 지표를 계산하고 매수 조건 충족 여부를 판별합니다."""
    if len(t_df) < 35:
        return None

    close = t_df["Close"]
    ma5 = close.rolling(window=5).mean()
    ma20 = close.rolling(window=20).mean()
    disp20 = (close / ma20) * 100

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal_line

    if pd.isna(disp20.iloc[-3]) or pd.isna(ma5.iloc[-1]):
        return None

    ticker = row.Ticker
    sector = row.Sector
    threshold = 85.0 if sector in HIGH_VOL_SECTORS else 90.0

    # 조건 ①: 20일 이격도 3거래일 연속 과매도
    oversold_3d = (
        disp20.iloc[-3] <= threshold
        and disp20.iloc[-2] <= threshold
        and disp20.iloc[-1] <= threshold
    )

    # 조건 ②: MACD 음수 히스토그램 축소
    hist_curr = float(hist.iloc[-1])
    hist_prev = float(hist.iloc[-2])
    macd_shrinking = (hist_curr < 0) and (hist_curr > hist_prev)

    # 조건 ③: 하락 멈춤 캔들 (긴 아래꼬리 또는 전저점 지지 양봉)
    o = float(t_df["Open"].iloc[-1])
    h = float(t_df["High"].iloc[-1])
    l = float(t_df["Low"].iloc[-1])
    c = float(close.iloc[-1])
    prev_l = float(t_df["Low"].iloc[-2])
    prev_c = float(close.iloc[-2])

    candle_range = h - l
    lower_wick = min(o, c) - l
    body = abs(c - o)
    is_long_lower_wick = (
        candle_range > 0
        and (lower_wick / candle_range) >= 0.35
        and lower_wick >= body
    )
    is_bullish_hold = (c > o) and (l >= prev_l * 0.995)
    candle_ok = is_long_lower_wick or is_bullish_hold

    all_ok = oversold_3d and macd_shrinking and candle_ok

    # 비대칭 3분할(50:25:25) 매수가·손절가·익절가 자동 계산
    buy1 = round(c, 2)
    buy2 = round(c * 0.95, 2)
    buy3 = round(c * 0.90, 2)
    full_avg = 1.0 / (0.50 / c + 0.25 / (c * 0.95) + 0.25 / (c * 0.90))
    stop_loss = round(full_avg * 0.90, 2)
    ma20_val = float(ma20.iloc[-1])
    ma5_val = float(ma5.iloc[-1])
    tp1 = round(max(ma20_val, c * 1.02), 2)
    change_pct = round(((c - prev_c) / prev_c) * 100, 2)
    disp_curr = round(float(disp20.iloc[-1]), 2)
    is_top10 = ticker in ELASTIC_SET

    if all_ok:
        status = "매수 후보 (전 조건 충족)"
    elif oversold_3d and macd_shrinking:
        status = "대기 (3일 과매도 + MACD 축소, 캔들 대기)"
    elif oversold_3d:
        status = "관찰 (3일 과매도 유지 중)"
    elif disp_curr <= threshold:
        status = f"초기 과매도 (이격도 {threshold} 이하 진입)"
    else:
        status = "정상 추세 (과매도 아님)"

    return {
        "Date": latest_date,
        "Rank": int(row.Rank),
        "Ticker": ticker,
        "Name": row.Name,
        "Sector": sector,
        "Priority": "★핵심TOP10" if is_top10 else "일반",
        "Is_Top10": is_top10,
        "All_OK": all_ok,
        "Status": status,
        "Close(1차_50%)": buy1,
        "2차매수(-5%_25%)": buy2,
        "3차매수(-10%_25%)": buy3,
        "전량손절(총시드-10%)": stop_loss,
        "1차익절(20일선/+2%↑)": tp1,
        "5일선(잔여추세)": round(ma5_val, 2),
        "Change(%)": change_pct,
        "Disp20": disp_curr,
        "Disp20_Limit": threshold,
        "Disp_Gap": round(disp_curr - threshold, 2),  # 기준선 대비 얼마나 더 눌렸는지(음수일수록 강함)
        "MACD_Hist": round(hist_curr, 4),
    }


def main():
    sp500_df = get_ranked_sp500()
    total_stocks = len(sp500_df)
    print(f"S&P 500 전 종목({total_stocks}개) 전체 스캔 시작...")

    confirmed_all = []
    top10_records = {}
    latest_date = pd.Timestamp.utcnow().strftime("%Y-%m-%d")

    for start in range(0, total_stocks, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, total_stocks)
        chunk_df = sp500_df.iloc[start:end]
        tickers = chunk_df["Ticker"].tolist()
        print(f"데이터 수집 및 분석 중: {start + 1} ~ {end}위")

        data = yf.download(
            tickers,
            period="90d",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if data.empty:
            continue

        latest_date = data.index[-1].strftime("%Y-%m-%d")
        is_multi = isinstance(data.columns, pd.MultiIndex)

        for row in chunk_df.itertuples(index=False):
            ticker = row.Ticker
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

            rec = analyze_stock(row, t_df, latest_date)
            if not rec:
                continue

            if rec["All_OK"]:
                confirmed_all.append(rec)
            if ticker in ELASTIC_SET:
                top10_records[ticker] = rec

    os.makedirs("data", exist_ok=True)
    csv_cols = [
        "Date", "Rank", "Ticker", "Name", "Sector", "Priority", "Status",
        "Close(1차_50%)", "2차매수(-5%_25%)", "3차매수(-10%_25%)",
        "전량손절(총시드-10%)", "1차익절(20일선/+2%↑)", "5일선(잔여추세)",
        "Change(%)", "Disp20", "Disp20_Limit", "MACD_Hist",
    ]

    lines = [
        f"=== [S&P 500 전체 스캔] {latest_date} 오늘의 추천 리포트 ===",
        "대상: S&P 500 전체 500개 기업 전수 조사",
        "조건: 이격도 85·90 이하 3일 + MACD 음수 축소 + 하락 멈춤 캔들 (50일선 제외)",
        "비중/손절: 비대칭 3분할(50:25:25) / 총 시드 -10% 손절 / 20일선(+2%↑) 절반익절 + 5일선 홀딩",
        "",
    ]

    if confirmed_all:
        # 정렬: ① 핵심 TOP 10 우선 → ② 기준선 대비 이격도가 더 깊게 눌린 순 → ③ 시총 상위 순
        confirmed_sorted = sorted(
            confirmed_all,
            key=lambda x: (not x["Is_Top10"], x["Disp_Gap"], x["Rank"]),
        )
        final_picks = confirmed_sorted[:TARGET_COUNT]
        out_df = pd.DataFrame(final_picks)[csv_cols]

        lines.append(
            f"[S&P 500 전체 스캔 결과: 총 {len(confirmed_all)}개 조건 충족 → 최우선 {len(final_picks)}종목 선별]"
        )
        lines.append("")
        for idx, item in enumerate(final_picks, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | 시총 {item['Rank']}위 | [{item['Priority']}] | {item['Status']}\n"
                f"   · 종가/1차(50%): ${item['Close(1차_50%)']} | 2차(-5%, 25%): ${item['2차매수(-5%_25%)']} | 3차(-10%, 25%): ${item['3차매수(-10%_25%)']}\n"
                f"   · 전량손절(총시드-10%): ${item['전량손절(총시드-10%)']} | 1차익절(20일선/+2%↑): ${item['1차익절(20일선/+2%↑)']} | 5일선: ${item['5일선(잔여추세)']}\n"
                f"   · 20일 이격도: {item['Disp20']} (기준 {item['Disp20_Limit']} 이하) | 등락률: {item['Change(%)']}%"
            )
    else:
        # 조건 충족 기업이 0개일 때: 핵심 TOP 10 종목 현황 출력 (과매도 근접 순 정렬)
        top10_list = sorted(
            top10_records.values(),
            key=lambda x: (x["Disp_Gap"], ELASTIC_WATCHLIST.index(x["Ticker"])),
        )
        out_df = pd.DataFrame(top10_list)[csv_cols] if top10_list else pd.DataFrame(columns=csv_cols)

        lines.append("[S&P 500 전체 스캔 결과: 오늘 진입 조건(①+②+③)을 모두 충족한 기업이 0개입니다]")
        lines.append("→ 대체 안내: 15년 백테스트 검증 핵심 TOP 10 종목의 현재 이격도·상태를 확인합니다.")
        lines.append("")
        for idx, item in enumerate(top10_list, 1):
            lines.append(
                f"{idx}. {item['Ticker']} ({item['Name']}) | 시총 {item['Rank']}위 | {item['Status']}\n"
                f"   · 현재가: ${item['Close(1차_50%)']} (등락률 {item['Change(%)']}%) | 20일 이격도: {item['Disp20']} (진입 기준 {item['Disp20_Limit']} 이하)\n"
                f"   · MACD 히스토그램: {item['MACD_Hist']} | 예상 20일선 목표가: ${item['1차익절(20일선/+2%↑)']}"
            )

    out_df.to_csv("data/latest_candidates.csv", index=False, encoding="utf-8-sig")

    summary_text = "\n".join(lines)
    with open("data/daily_report_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)


if __name__ == "__main__":
    main()
