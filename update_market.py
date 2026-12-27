import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

# 급변(±25% 이상)이나 주식 분할 경고를 직접 확인한 뒤 다시 포함하려면
# 아래에 "종목": "경고 날짜(YYYY-MM-DD)" 형식으로 적어주세요.
# 예: CONFIRMED = {"AAPL": "2026-12-27"}
CONFIRMED = {}

CORE_GROUPS = {
    "WMT": "defense",
    "PG": "defense",
    "AAPL": "standard",
    "MSFT": "standard",
    "JPM": "standard",
    "LIN": "standard",
    "GOOGL": "growth",
    "AMZN": "growth",
}
CORE = list(CORE_GROUPS.keys())
CANDIDATES = ["AMGN", "V", "BRK-B", "JNJ", "CAT", "XOM"]
FX_TICKER = "KRW=X"

DD_RULES = {
    "defense": [-5, -9, -14, -19, -25],
    "standard": [-7, -12, -18, -24, -30],
    "growth": [-9, -15, -22, -29, -36],
}
RSI_MAX = [45, 40, 35, None, None]  # 1~3차 제한, 4~5차 제한 없음

OUT_PATH = Path("market.json")
KST = timezone(timedelta(hours=9))
ET = ZoneInfo("America/New_York")
JUMP_LIMIT = 0.25  # 전일 대비 25% 이상 급변 차단


def drop_unfinished_us_bar(df: pd.DataFrame) -> pd.DataFrame:
    """미국 정규장 마감(동부시간 16:10) 전이라면 오늘 날짜의 미완성 봉을 제외합니다."""
    now_et = datetime.now(ET)
    today_et = now_et.date()
    is_weekday = now_et.weekday() < 5
    market_settled = (now_et.hour > 16) or (now_et.hour == 16 and now_et.minute >= 10)

    idx_dates = pd.to_datetime(df.index).date
    if is_weekday and not market_settled:
        mask = idx_dates < today_et
    else:
        mask = idx_dates <= today_et
    return df.loc[mask]


def calc_rsi(close: pd.Series, period: int = 14) -> float:
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    last_up, last_dn = float(up.iloc[-1]), float(dn.iloc[-1])
    if last_dn == 0:
        return 100.0 if last_up > 0 else 50.0
    rs = last_up / last_dn
    return round(100.0 - 100.0 / (1.0 + rs), 2)


def fetch_stock(ticker: str) -> tuple[dict | None, str | None]:
    """
    종목 시세를 수집합니다.
    - 정상: (data_dict, None)
    - 급변/분할로 제외: (None, warning_message)
    - 수집/데이터 오류: 예외 발생
    """
    df = yf.download(
        ticker,
        period="2y",
        auto_adjust=True,
        actions=True,
        progress=False,
    )
    if df is None or df.empty:
        raise RuntimeError(f"{ticker}: 시세 데이터 없음")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = drop_unfinished_us_bar(df)
    if "Close" not in df.columns:
        raise RuntimeError(f"{ticker}: Close 컬럼 없음")

    close = df["Close"].dropna().astype(float)
    if len(close) < 252:
        raise RuntimeError(f"{ticker}: 거래일 부족 ({len(close)}일 < 252일)")

    last_date = pd.to_datetime(close.index[-1]).strftime("%Y-%m-%d")
    prev_close = float(close.iloc[-2])
    last_close = float(close.iloc[-1])

    # 1) 주식 분할 확인 (최근 3거래일 이내)
    if "Stock Splits" in df.columns:
        recent_splits = df["Stock Splits"].reindex(close.index).fillna(0).tail(3)
        split_rows = recent_splits[recent_splits != 0]
        if not split_rows.empty:
            split_date = pd.to_datetime(split_rows.index[-1]).strftime("%Y-%m-%d")
            split_val = float(split_rows.iloc[-1])
            if CONFIRMED.get(ticker) != split_date:
                return (
                    None,
                    f"{ticker} 주식 분할 감지 ({split_date}, {split_val}배) — 제외됨",
                )

    # 2) 전일 대비 25% 이상 급변 확인
    if prev_close > 0:
        chg = abs(last_close / prev_close - 1.0)
        if chg >= JUMP_LIMIT and CONFIRMED.get(ticker) != last_date:
            pct = (last_close / prev_close - 1.0) * 100.0
            return (
                None,
                f"{ticker} 전일 대비 급변 ({pct:+.1f}%, {last_date}) — 제외됨",
            )

    data = {
        "price": round(last_close, 2),
        "high52": round(float(close.tail(252).max()), 2),
        "rsi": calc_rsi(close, 14),
        "priceDate": last_date,
    }
    return data, None


def fetch_fx() -> tuple[float, str]:
    df = yf.download(FX_TICKER, period="10d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError("환율(KRW=X) 데이터 없음")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = drop_unfinished_us_bar(df)
    close = df["Close"].dropna().astype(float)
    if close.empty:
        raise RuntimeError("환율(KRW=X) 종가 없음")

    return round(float(close.iloc[-1]), 2), pd.to_datetime(close.index[-1]).strftime("%Y-%m-%d")


def is_same_market_data(prev: dict, as_of: str, fx: float, fx_date: str, stocks: dict) -> bool:
    return (
        prev.get("asOf") == as_of
        and prev.get("fx") == fx
        and prev.get("fxDate") == fx_date
        and prev.get("stocks") == stocks
    )


def check_buy_signals(stocks: dict[str, dict]) -> list[str]:
    """핵심 8종목 중 매수 조건(고점 대비 하락률 + RSI)을 만족하는 가장 높은 차수 구간을 찾습니다."""
    signals = []
    for ticker in CORE:
        item = stocks.get(ticker)
        if not item:
            continue
        price = float(item["price"])
        high52 = float(item["high52"])
        rsi = float(item["rsi"])
        if high52 <= 0:
            continue

        dd_pct = (price / high52 - 1.0) * 100.0
        dd_limits = DD_RULES[CORE_GROUPS[ticker]]

        matched_stage = 0
        for stage in range(5, 0, -1):
            dd_ok = dd_pct <= dd_limits[stage - 1]
            rsi_limit = RSI_MAX[stage - 1]
            rsi_ok = True if rsi_limit is None else (rsi <= rsi_limit)
            if dd_ok and rsi_ok:
                matched_stage = stage
                break

        if matched_stage > 0:
            signals.append(f"- {ticker}: {matched_stage}차 구간 (고점 대비 {dd_pct:.1f}%, RSI {rsi:.1f})")
    return signals


def build_ntfy_message(
    as_of: str | None,
    signals: list[str],
    warnings: list[str],
    core_failed: bool,
) -> str:
    lines: list[str] = []

    if warnings:
        lines.append("[경고]")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    header = f"[분할매수 신호] {as_of}" if as_of else "[분할매수 신호]"
    lines.append(header)

    if core_failed:
        lines.append("핵심 종목 수집 실패로 기존 market.json을 유지했습니다.")
    elif signals:
        lines.extend(signals)
    else:
        lines.append("매수 신호 없음")

    lines.append("")
    lines.append("앱에서 익절 확인")
    return "\n".join(lines)


def send_ntfy(message: str, has_warning: bool) -> None:
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("[WARN] NTFY_TOPIC 환경변수가 비어 있어 알림을 건너뜁니다.")
        return

    url = f"https://ntfy.sh/{urllib.parse.quote(topic, safe='')}"
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        method="POST",
        headers={
            "Title": "Split-Buy Signal",
            "Priority": "high" if has_warning else "default",
            "Content-Type": "text/plain; charset=utf-8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            print(f"[OK] ntfy 전송 완료 (HTTP {resp.status})")
    except Exception as e:
        # 알림이 실패해도 market.json 저장은 영향받지 않도록 경고만 출력
        print(f"[WARN] ntfy 전송 실패 (market.json 저장에는 영향 없음): {e}")


def main() -> int:
    prev = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] 기존 market.json 읽기 실패: {e}")

    stocks: dict[str, dict] = {}
    warnings: list[str] = []
    core_errors: list[str] = []

    # 1) 핵심 8종목 수집
    for t in CORE:
        try:
            item, warn = fetch_stock(t)
            if warn:
                print(f"[경고] {warn}")
                warnings.append(warn)
            elif item is not None:
                stocks[t] = item
                print(f"[OK] {t}: {item}")
        except Exception as e:
            msg = f"{t} 수집 실패 ({e})"
            print(f"[ERROR] {msg}")
            core_errors.append(msg)
            warnings.append(msg)

    # 핵심 8종목 중 수집 오류가 하나라도 있으면 기존 market.json 유지
    if core_errors:
        print("\n핵심 8종목 중 수집 오류가 발생해 기존 market.json을 유지합니다.")
        msg = build_ntfy_message(prev.get("asOf"), [], warnings, core_failed=True)
        send_ntfy(msg, has_warning=True)
        return 0

    # 2) 후보 6종목 수집 (실패·급변 시 해당 종목만 제외)
    for t in CANDIDATES:
        try:
            item, warn = fetch_stock(t)
            if warn:
                print(f"[경고] {warn}")
                warnings.append(warn)
            elif item is not None:
                stocks[t] = item
                print(f"[OK] {t} (후보): {item}")
        except Exception as e:
            msg = f"후보 {t} 수집 실패 — 제외됨"
            print(f"[WARN] {msg}: {e}")
            warnings.append(msg)

    if not stocks:
        msg = "저장할 종목 데이터가 없어 기존 market.json을 유지합니다."
        print(f"[ERROR] {msg}")
        warnings.append(msg)
        send_ntfy(build_ntfy_message(prev.get("asOf"), [], warnings, core_failed=True), has_warning=True)
        return 0

    # 3) 환율 수집
    try:
        fx, fx_date = fetch_fx()
        print(f"[OK] FX ({FX_TICKER}): {fx} ({fx_date})")
    except Exception as e:
        if prev.get("fx") and prev.get("fxDate"):
            fx, fx_date = prev["fx"], prev["fxDate"]
            msg = f"환율 수집 실패 — 기존 값({fx}, {fx_date}) 유지"
            print(f"[WARN] {msg}: {e}")
            warnings.append(msg)
        else:
            msg = f"환율 수집 실패 및 기존 값 없음 ({e})"
            print(f"[ERROR] {msg}")
            warnings.append(msg)
            send_ntfy(build_ntfy_message(prev.get("asOf"), [], warnings, core_failed=True), has_warning=True)
            return 0

    latest_date = max(v["priceDate"] for v in stocks.values())

    # 4) market.json 먼저 저장 (바뀌었을 때만 갱신)
    if is_same_market_data(prev, latest_date, fx, fx_date, stocks):
        print(f"\n시세 변동 없음 (기준일 {latest_date}) — market.json 유지")
    else:
        payload = {
            "asOf": latest_date,
            "updatedAt": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
            "fx": fx,
            "fxDate": fx_date,
            "stocks": stocks,
        }
        OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n저장 완료: {OUT_PATH} (기준일 {latest_date}, 총 {len(stocks)}종목)")

    # 5) ntfy 하루 한 번, 한 메시지로 전송 (실패해도 market.json 저장에 영향 없음)
    signals = check_buy_signals(stocks)
    ntfy_msg = build_ntfy_message(latest_date, signals, warnings, core_failed=False)
    print("\n--- ntfy 메시지 미리보기 ---")
    print(ntfy_msg)
    print("----------------------------")
    send_ntfy(ntfy_msg, has_warning=bool(warnings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
