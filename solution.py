import math 
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import ClassVar
from scipy.stats import norm
import warnings
from scipy.optimize import newton
import pytest

@dataclass
class Quote:
    symbol: str
    strike: float
    expiry: datetime
    bid: float
    ask: float
    exchange_time: datetime
    received_at: datetime
    as_known_at: datetime

    MAX_AGE_S: ClassVar[int] = 30

quote_data = {
    "symbol": "QQQ",
    "strike": 674.76,
    "expiry": datetime(2026, 12, 31, tzinfo=timezone.utc),
    "bid": 30.36,
    "ask": 32.05,
    "exchange_time": datetime(2026, 11, 11, 12, 0, 0, tzinfo=timezone.utc),
    "received_at": datetime(2026, 11, 11, 12, 0, 1, tzinfo=timezone.utc),
    "as_known_at": datetime(2026, 11, 11, 12, 0, 2, tzinfo=timezone.utc),
}

quote_instance = Quote(**quote_data)

def __post_init__(self) -> None:
    if not isinstance(self.symbol, str) or not self.symbol.strip():
        raise ValueError("symbol must be a non-empty string")

    for field_name in ("expiry", "exchange_time", "received_at", "as_known_at"):
        if not isinstance(getattr(self, field_name), datetime):
            raise ValueError(f"{field_name} must be a datetime")

    for field_name in ("strike", "bid", "ask"):
        value = getattr(self, field_name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field_name} must be a finite positive number")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{field_name} must be a finite positive number")

    if self.bid > self.ask:
        raise ValueError("bid cannot be greater than ask")

    timestamps = (
        self.expiry,
        self.exchange_time,
        self.received_at,
        self.as_known_at,
    )
    if len({timestamp.utcoffset() is not None for timestamp in timestamps}) != 1:
        raise ValueError("all timestamps must use the same timezone awareness")

    age_s = (self.as_known_at - self.received_at).total_seconds()
    if age_s < 0:
        raise ValueError("as_known_at cannot precede received_at")
    if age_s > self.MAX_AGE_S:
        raise ValueError("quote is stale")

###### Helper functions
def price_error(log_vol):
    sigma = math.exp(log_vol)
    return bs_put(spot, strike, t, r, q, sigma) - price

def derivative(log_vol):
    sigma = math.exp(log_vol)
    d1 = (
        math.log(spot / strike) + (r - q + 0.5 * sigma**2) * t
    ) / (sigma * math.sqrt(t))
    vega = spot * math.exp(-q * t) * norm.pdf(d1) * math.sqrt(t)
    return sigma * vega

def warn_and_fallback(message):
    warnings.warn(message, RuntimeWarning, stacklevel=2)
    return vol

###### THE TASK
def mid(q: Quote) -> float:
    return math.avg(q.bid,q.ask) #Defect_Fix: math.avg preferred over integer division 

def years_to_expiry(now: datetime, expiry: datetime) -> float:
    #Defect_Fix: edge case when 31.12.2026 - 01.01.2026 > 252 -> more than a year with "252" divisor 
    #return (expiry - now).days / 252 #TODO Defect: Implement with calendar conventions
    return np.busday_count(now.strftime('%Y-%m-%d'), expiry.strftime('%Y-%m-%d'))

def bs_put(spot, strike, t, r, q, vol):
    #TODO Defect pricing with models different than BSM, which can't be used for american options, intrest rate derivatives etc.
    #Defect_Fix: use math.pow instead of **
    d1 = (math.log(spot / strike) + (r - q +  0.5*math.pow(vol, 2)) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    return strike * math.exp(-r * t) * norm.cdf(-d2) - spot * math.exp(-q * t) * norm.cdf(-d1)

#TODO Defect: Document the implemented Newton-Raphson method that replaced naive optimization
def implied_vol(price, spot, strike, t, r, q, vol=0.3):

    if not all(math.isfinite(x) for x in (price, spot, strike, t, r, q, vol)):
        return warn_and_fallback("Inputs must be finite")
    if spot <= 0 or strike <= 0 or t <= 0 or vol <= 0:
        return warn_and_fallback(
            "Spot, strike, time to expiry, and initial volatility must be positive"
        )

    lower_bound = max(strike * math.exp(-r * t) - spot * math.exp(-q * t), 0.0)
    upper_bound = strike * math.exp(-r * t)

    if price < lower_bound or price >= upper_bound:
        return warn_and_fallback(
            "Put price is outside the range for a finite implied volatility"
        )
    if price == lower_bound:
        return 0.0

    try:
        log_vol = newton(
            price_error,
            math.log(vol),
            fprime=derivative,
            tol=1e-10,
            maxiter=50,
        )
        return math.exp(log_vol)
    except (RuntimeError, OverflowError, ValueError, ZeroDivisionError) as error:
        return warn_and_fallback(str(error))
    
def pop_short_put(spot, strike, credit, t, r, q, vol):
    #Using strike - credit creates an adjusted probability metric for margin management 
    breakeven = strike - credit
    #Defect_Fix: use math.pow instead of **
    d1 = (math.log(spot / breakeven) + (r - q +  0.5*math.pow(vol, 2)) * t) / (vol * math.sqrt(t))
    #Note: for spott <= strike - credit, the logarithm is <= 0. This a mathematical inflection point
    #this property is good to model the actual position liquidation capital.
    return norm.cdf(d1) , norm.cdf(d1 + vol * math.sqrt(t))

def is_fresh(q: Quote, now: datetime, max_age_s: int = 30) -> bool:
    return (now - q.received_at).total_seconds() <= max_age_s

# ============================================================
# PYTEST UNIT TESTS
# ============================================================

AS_KNOWN_AT = datetime(2026, 11, 11, 12, 0, 0, tzinfo=timezone.utc)

def make_quote(**overrides) -> Quote:
    values = {
        "symbol": "XYZ",
        "strike": 100.0,
        "expiry": AS_KNOWN_AT + timedelta(days=30),
        "bid": 4.5,
        "ask": 4.75,
        "exchange_time": AS_KNOWN_AT - timedelta(seconds=2),
        "received_at": AS_KNOWN_AT - timedelta(seconds=1),
        "as_known_at": AS_KNOWN_AT,
    }
    values.update(overrides)
    return Quote(**values)

@pytest.mark.parametrize(
    "overrides",
    [
        {"received_at": AS_KNOWN_AT - timedelta(seconds=31)},
        {"bid": 5.0, "ask": 4.75},
        {"bid": 0.0},
        {"ask": 0.0},
        {"bid": -0.01},
        {"ask": -0.01},
        {"strike": 0.0},
        {"strike": -1.0},
    ],
)
def test_quote_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        make_quote(**overrides)

@pytest.mark.parametrize(
    "field_name",
    [
        "symbol",
        "strike",
        "expiry",
        "bid",
        "ask",
        "exchange_time",
        "received_at",
        "as_known_at",
    ],
)
def test_quote_rejects_missing_required_fields(field_name):
    values = {
        "symbol": "XYZ",
        "strike": 100.0,
        "expiry": AS_KNOWN_AT + timedelta(days=30),
        "bid": 4.5,
        "ask": 4.75,
        "exchange_time": AS_KNOWN_AT - timedelta(seconds=2),
        "received_at": AS_KNOWN_AT - timedelta(seconds=1),
        "as_known_at": AS_KNOWN_AT,
    }
    del values[field_name]

    with pytest.raises(TypeError):
        Quote(**values)

@pytest.mark.parametrize("field_name", ["bid", "ask", "received_at", "as_known_at"])
def test_quote_rejects_none_values(field_name):
    with pytest.raises(ValueError):
        make_quote(**{field_name: None})

def test_quote_accepts_valid_values():
    quote = make_quote()

    assert quote.bid == 4.5
    assert quote.ask == 4.75
    assert quote.as_known_at == AS_KNOWN_AT
