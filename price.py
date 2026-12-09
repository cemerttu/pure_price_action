import MetaTrader5 as mt5
import pandas as pd
import time
import csv
import os
from datetime import datetime, timezone, timedelta

# ==================================================
# CONFIGURATION
# ==================================================

SYMBOL = "EURUSD"
TIMEFRAME = mt5.TIMEFRAME_M1

DURATION_SECONDS = 60
POLL_SECONDS = 1

# Candles pulled from MT5. Position 1 is the last completed candle.
ANALYSIS_CANDLES = 8

# Candles used to judge the trend leading into a pattern.
PRIOR_TREND_CANDLES = 1

# How many of the most recent completed candles are scanned for
# patterns (the newest one counts as "LATEST").
PATTERN_SCAN_CANDLES = 1

# Fresher patterns count for more when bull and bear signals clash.
AGE_WEIGHTS = {0: 3, 1: 2, 2: 1}

# If the two sides are this close, the patterns are treated as a
# conflict and the trade is skipped.
CONFLICT_MARGIN = 1

# Two highs or lows closer than this count as equal (tweezers).
EQUAL_LEVEL_TOLERANCE = 0.00002

CSV_FILE = "eurusd_pattern_trades.csv"

active_trade = None
last_candle_time = None


# ==================================================
# CANDLE MEASUREMENTS
# ==================================================

def measure(candle):

    candle_open = float(candle["open"])
    candle_high = float(candle["high"])
    candle_low = float(candle["low"])
    candle_close = float(candle["close"])

    body = abs(candle_close - candle_open)
    candle_range = candle_high - candle_low

    upper_wick = candle_high - max(candle_open, candle_close)
    lower_wick = min(candle_open, candle_close) - candle_low

    return {
        "open": candle_open,
        "high": candle_high,
        "low": candle_low,
        "close": candle_close,
        "body": body,
        "range": candle_range,
        "upper": upper_wick,
        "lower": lower_wick,
        "mid": (candle_open + candle_close) / 2.0,
        "bullish": candle_close > candle_open,
        "bearish": candle_close < candle_open
    }


def prior_trend(df, pattern_length):

    frame = df.iloc[:-pattern_length]

    if len(frame) < PRIOR_TREND_CANDLES + 1:
        return "FLAT"

    start_price = float(
        frame.iloc[-(PRIOR_TREND_CANDLES + 1)]["close"]
    )

    end_price = float(frame.iloc[-1]["close"])

    if end_price < start_price:
        return "DOWN"

    if end_price > start_price:
        return "UP"

    return "FLAT"


# ==================================================
# SINGLE CANDLE SHAPES
# ==================================================

def is_doji(m):

    return m["range"] > 0 and m["body"] <= 0.10 * m["range"]


def is_hammer_shape(m):

    return (
        m["range"] > 0
        and m["body"] > 0
        and m["lower"] >= 2.0 * m["body"]
        and m["upper"] <= 0.5 * m["body"]
    )


def is_inverted_hammer_shape(m):

    return (
        m["range"] > 0
        and m["body"] > 0
        and m["upper"] >= 2.0 * m["body"]
        and m["lower"] <= 0.5 * m["body"]
    )


def is_marubozu(m):

    return (
        m["range"] > 0
        and m["body"] >= 0.90 * m["range"]
    )


# ==================================================
# PATTERN DETECTION
# ==================================================

def detect_at(df):

    found = []

    def add(name, bias):

        for existing in found:

            if existing["name"] == name:
                return

        found.append({"name": name, "bias": bias})

    if len(df) < PRIOR_TREND_CANDLES + 4:
        return found

    current = measure(df.iloc[-1])
    previous = measure(df.iloc[-2])

    if current["range"] <= 0 or previous["range"] <= 0:
        return found

    trend_for_one = prior_trend(df, 1)
    trend_for_two = prior_trend(df, 2)

    # ---------------- single candle ----------------

    if is_doji(current):

        add("DOJI", "NEUTRAL")

    elif is_hammer_shape(current):

        if trend_for_one == "DOWN":
            add("HAMMER", "BUY")

        elif trend_for_one == "UP":
            add("HANGING MAN", "SELL")

    elif is_inverted_hammer_shape(current):

        if trend_for_one == "DOWN":
            add("INVERTED HAMMER", "BUY")

        elif trend_for_one == "UP":
            add("SHOOTING STAR", "SELL")

    if is_marubozu(current):

        if current["bullish"]:
            add("BULLISH MARUBOZU", "BUY")

        elif current["bearish"]:
            add("BEARISH MARUBOZU", "SELL")

    # ---------------- two candles ----------------

    solid_previous = previous["body"] >= 0.50 * previous["range"]

    if previous["bearish"] and current["bullish"]:

        if (
            solid_previous
            and current["open"] <= previous["close"]
            and current["close"] >= previous["open"]
            and current["body"] >= 1.20 * previous["body"]
        ):
            add("BULLISH ENGULFING", "BUY")

        if (
            solid_previous
            and current["open"] >= previous["close"]
            and current["close"] <= previous["open"]
            and current["body"] <= 0.50 * previous["body"]
        ):
            add("BULLISH HARAMI", "BUY")

        if (
            current["open"] < previous["close"]
            and current["close"] > previous["mid"]
            and current["close"] < previous["open"]
        ):
            add("PIERCING LINE", "BUY")

    if previous["bullish"] and current["bearish"]:

        if (
            solid_previous
            and current["open"] >= previous["close"]
            and current["close"] <= previous["open"]
            and current["body"] >= 1.20 * previous["body"]
        ):
            add("BEARISH ENGULFING", "SELL")

        if (
            solid_previous
            and current["open"] <= previous["close"]
            and current["close"] >= previous["open"]
            and current["body"] <= 0.50 * previous["body"]
        ):
            add("BEARISH HARAMI", "SELL")

        if (
            current["open"] > previous["close"]
            and current["close"] < previous["mid"]
            and current["close"] > previous["open"]
        ):
            add("DARK CLOUD COVER", "SELL")

    # Tweezers ignore the trend, the shape is enough.

    if abs(current["low"] - previous["low"]) <= EQUAL_LEVEL_TOLERANCE:

        if (
            previous["bearish"] and current["bullish"]
            and previous["lower"] >= 0.50 * previous["body"]
            and current["lower"] >= 0.50 * current["body"]
        ):
            add("TWEEZER BOTTOM", "BUY")

    if abs(current["high"] - previous["high"]) <= EQUAL_LEVEL_TOLERANCE:

        if (
            previous["bullish"] and current["bearish"]
            and previous["upper"] >= 0.50 * previous["body"]
            and current["upper"] >= 0.50 * current["body"]
        ):
            add("TWEEZER TOP", "SELL")

    # ---------------- three candles ----------------

    if len(df) >= 3:

        first = measure(df.iloc[-3])
        middle = measure(df.iloc[-2])
        last = measure(df.iloc[-1])

        if first["range"] > 0 and last["range"] > 0:

            small_middle = (
                middle["body"] <= 0.30 * first["body"]
            )

            if (
                first["bearish"]
                and small_middle
                and last["bullish"]
                and last["close"] > first["mid"]
            ):
                add("MORNING STAR", "BUY")

            if (
                first["bullish"]
                and small_middle
                and last["bearish"]
                and last["close"] < first["mid"]
            ):
                add("EVENING STAR", "SELL")

        three = df.tail(3).reset_index(drop=True)

        solid_three = all(
            abs(float(row["close"]) - float(row["open"]))
            >= 0.50 * (float(row["high"]) - float(row["low"]))
            for _, row in three.iterrows()
        )

        if solid_three and all(float(row["close"]) > float(row["open"]) for _, row in three.iterrows()):

            closes_rising = (
                float(three.at[1, "close"]) > float(three.at[0, "close"])
                and float(three.at[2, "close"]) > float(three.at[1, "close"])
            )

            if closes_rising:
                add("THREE WHITE SOLDIERS", "BUY")

        if solid_three and all(float(row["close"]) < float(row["open"]) for _, row in three.iterrows()):

            closes_falling = (
                float(three.at[1, "close"]) < float(three.at[0, "close"])
                and float(three.at[2, "close"]) < float(three.at[1, "close"])
            )

            if closes_falling:
                add("THREE BLACK CROWS", "SELL")

    return found


# ==================================================
# SCAN THE RECENT COMPLETED CANDLES
# ==================================================

def age_label(age):

    if age == 0:
        return "LATEST"

    if age == 1:
        return "1 CANDLE BACK"

    return str(age) + " CANDLES BACK"


def detect_patterns(df):

    found = []

    seen = set()

    scan = min(PATTERN_SCAN_CANDLES, max(1, len(df) - PRIOR_TREND_CANDLES - 2))

    for age in range(scan):

        frame = df.iloc[:-age] if age > 0 else df

        for pattern in detect_at(frame):

            key = (pattern["name"], age)

            if key in seen:
                continue

            seen.add(key)

            found.append({
                "name": pattern["name"],
                "bias": pattern["bias"],
                "age": age
            })

    return found


# ==================================================
# SIGNAL AND CONFLICT CHECK
# ==================================================

def evaluate_patterns(found):

    bullish_score = 0
    bearish_score = 0

    buys = []
    sells = []

    for pattern in found:

        weight = AGE_WEIGHTS.get(pattern["age"], 1)

        label = pattern["name"] + " (" + age_label(pattern["age"]) + ")"

        if pattern["bias"] == "BUY":

            bullish_score += weight
            buys.append(label)

        elif pattern["bias"] == "SELL":

            bearish_score += weight
            sells.append(label)

    if bullish_score == 0 and bearish_score == 0:

        return "WAIT", "NO PATTERN"

    if bullish_score > 0 and bearish_score > 0:

        difference = abs(bullish_score - bearish_score)

        if difference <= CONFLICT_MARGIN:

            return (
                "WAIT",
                "CONFLICTING PATTERNS - BUY SCORE "
                + str(bullish_score) + " VS SELL SCORE "
                + str(bearish_score) + " - BUY: " + ", ".join(buys)
                + " | SELL: " + ", ".join(sells)
            )

    if bullish_score >= bearish_score:

        return "BUY", ", ".join(buys)

    return "SELL", ", ".join(sells)


# ==================================================
# CSV SETUP
# ==================================================

def setup_csv():

    if not os.path.exists(CSV_FILE):

        with open(CSV_FILE, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Entry Time",
                "Direction",
                "Patterns",
                "Entry Price",
                "Expiry Time",
                "Expiry Price",
                "Duration Seconds",
                "Result"
            ])


# ==================================================
# MT5 CONNECTION
# ==================================================

def connect_mt5():

    if not mt5.initialize():

        print("MT5 connection failed:", mt5.last_error())
        return False

    info = mt5.symbol_info(SYMBOL)

    if info is None:

        print("EURUSD not found in MT5.")
        mt5.shutdown()
        return False

    if not info.visible:

        if not mt5.symbol_select(SYMBOL, True):

            print("Could not select EURUSD.")
            mt5.shutdown()
            return False

    print("=" * 60)
    print("EURUSD CANDLESTICK PATTERN BOT")
    print("=" * 60)
    print("PAIR: EURUSD")
    print("TIMEFRAME: M1")
    print("DURATION: 60 SECONDS")
    print("SOURCE: COMPLETED CANDLES ONLY")
    print("PATTERNS: 19 RECOGNISED FORMATIONS")
    print("CONFLICTS: BLOCKED")
    print("MODE: PAPER TRADING")
    print("=" * 60)

    return True


# ==================================================
# READ COMPLETED CANDLES
# ==================================================

def get_candles():

    # Position 1 is the latest fully closed candle, so the bar
    # still forming on the chart is never used.
    rates = mt5.copy_rates_from_pos(
        SYMBOL,
        TIMEFRAME,
        1,
        ANALYSIS_CANDLES
    )

    if rates is None:
        return None

    if len(rates) < PRIOR_TREND_CANDLES + 4:
        return None

    return pd.DataFrame(rates)


# ==================================================
# PRINT THE PATTERN REPORT
# ==================================================

def print_report(found, verdict, reason, candle_datetime):

    print("\n" + "-" * 60)
    print("EURUSD | M1 | COMPLETED CANDLE", candle_datetime)
    print("-" * 60)

    if not found:

        print("PATTERNS FOUND: NONE")

    else:

        print("PATTERNS FOUND:")

        for pattern in found:

            print(
                "   - " + pattern["name"].ljust(24)
                + "[" + age_label(pattern["age"]).ljust(13) + "]"
                + "-> " + pattern["bias"]
            )

    print("-" * 60)
    print("VERDICT:", verdict, "-", reason)
    print("-" * 60)


# ==================================================
# OPEN PAPER TRADE
# ==================================================

def open_paper_trade(direction, patterns):

    global active_trade

    if direction not in ("BUY", "SELL"):
        return

    tick = mt5.symbol_info_tick(SYMBOL)

    if tick is None:
        print("Unable to get entry price.")
        return

    # Same BID price for entry and expiry.
    entry_price = tick.bid

    entry_time = datetime.now(timezone.utc)

    active_trade = {

        "direction": direction,

        "patterns": patterns,

        "entry_price": entry_price,

        "entry_time": entry_time,

        "expiry_time": (
            entry_time +
            timedelta(seconds=DURATION_SECONDS)
        )
    }

    print("\n" + "=" * 60)
    print("PREDICTION OPENED")
    print("=" * 60)
    print("DIRECTION:", direction)
    print("PATTERNS:", patterns)
    print("ENTRY PRICE:", entry_price)
    print("DURATION:", DURATION_SECONDS, "seconds")
    print("EXPIRY TIME:", active_trade["expiry_time"])
    print("=" * 60)


# ==================================================
# EXPIRY AND RESULT
# ==================================================

def close_paper_trade():

    global active_trade

    if active_trade is None:
        return

    now = datetime.now(timezone.utc)

    if now < active_trade["expiry_time"]:
        return

    tick = mt5.symbol_info_tick(SYMBOL)

    if tick is None:
        print("Waiting for expiry price...")
        return

    direction = active_trade["direction"]

    entry_price = active_trade["entry_price"]

    expiry_price = tick.bid

    if expiry_price == entry_price:

        result = "LOSS"

    elif direction == "BUY":

        result = (
            "WIN" if expiry_price > entry_price
            else "LOSS"
        )

    else:

        result = (
            "WIN" if expiry_price < entry_price
            else "LOSS"
        )

    expiry_time = datetime.now(timezone.utc)

    duration = (
        expiry_time - active_trade["entry_time"]
    ).total_seconds()

    with open(CSV_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            active_trade["entry_time"].isoformat(),
            direction,
            active_trade["patterns"],
            entry_price,
            expiry_time.isoformat(),
            expiry_price,
            round(duration, 2),
            result
        ])

    print("\n" + "=" * 60)
    print("PREDICTION EXPIRED")
    print("=" * 60)
    print("DIRECTION:", direction)
    print("PATTERNS:", active_trade["patterns"])
    print("ENTRY PRICE:", entry_price)
    print("EXPIRY PRICE:", expiry_price)
    print("RESULT:", result)
    print("DURATION:", round(duration, 2), "seconds")
    print("=" * 60)

    active_trade = None


# ==================================================
# MAIN
# ==================================================

def main():

    global last_candle_time

    setup_csv()

    if not connect_mt5():
        return

    print("\nScanning completed candlesticks...\n")

    try:

        while True:

            if active_trade is not None:

                close_paper_trade()

                time.sleep(POLL_SECONDS)

                continue

            df = get_candles()

            if df is None:

                print("Waiting for market data...")

                time.sleep(POLL_SECONDS)

                continue

            candle_time = int(df.iloc[-1]["time"])

            if candle_time == last_candle_time:

                time.sleep(POLL_SECONDS)

                continue

            last_candle_time = candle_time

            found = detect_patterns(df)

            verdict, reason = evaluate_patterns(found)

            candle_datetime = datetime.fromtimestamp(
                candle_time,
                timezone.utc
            )

            print_report(
                found,
                verdict,
                reason,
                candle_datetime
            )

            if verdict in ("BUY", "SELL"):

                open_paper_trade(verdict, reason)

            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:

        print("\nBot stopped by user.")

    finally:

        mt5.shutdown()

        print("MT5 disconnected.")


# ==================================================
# START
# ==================================================

if __name__ == "__main__":

    main()
