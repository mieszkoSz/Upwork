import math 
from django.utils.timezone import now
import numpy as np
from dataclasses import dataclass
from datetime import datetime
from scipy.stats import norm
import warnings
from scipy.optimize import newton

@dataclass
class Quote:
    symbol: str
    strike: float
    expiry: datetime
    bid: float
    ask: float
    exchange_time: datetime # timestamp from the exchange
    received_at: datetime # when our system received it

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
    return math.avg(q.bid,q.ask) #Fix: math.avg preferred over integer division 

def years_to_expiry(now: datetime, expiry: datetime) -> float:
    #Fix: edge case when 31.12.2026 - 01.01.2026 > 252 -> more than a year with "252" divisor 
    #return (expiry - now).days / 252 #TODO: Implement with calendar conventions
    return np.busday_count(now.strftime('%Y-%m-%d'), expiry.strftime('%Y-%m-%d'))

def bs_put(spot, strike, t, r, q, vol):
    #TODO pricing with models different than BSM, which can't be used for american options, intrest rate derivatives etc.
    #Fix: use math.pow instead of **
    d1 = (math.log(spot / strike) + (r - q +  0.5*math.pow(vol, 2)) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    return strike * math.exp(-r * t) * norm.cdf(-d2) - spot * math.exp(-q * t) * norm.cdf(-d1)

#TODO: Document the implemented Newton-Raphson method that replaced naive optimization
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
    #Fix: use math.pow instead of **
    d1 = (math.log(spot / breakeven) + (r - q +  0.5*math.pow(vol, 2)) * t) / (vol * math.sqrt(t))
    #Note: for spott <= strike - credit, the logarithm is <= 0. This a mathematical inflection point
    #this property is good to model the actual position liquidation capital.
    return norm.cdf(d1)

def is_fresh(q: Quote, now: datetime, max_age_s: int = 30) -> bool:
    return (now - q.received_at).total_seconds() <= max_age_s