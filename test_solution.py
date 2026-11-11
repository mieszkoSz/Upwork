from solution import Quote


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
