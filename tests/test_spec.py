import pathlib

import pytest
from pydantic import ValidationError

from linesim.spec import LineSpec, load_spec

EXAMPLE = pathlib.Path(__file__).parent.parent / "examples" / "three_station_line.json"


def _station(name, **extra):
    return {"name": name, "cycle_time": {"kind": "constant", "value": 1.0}, **extra}


def test_example_loads_and_finds_bottleneck():
    spec = load_spec(EXAMPLE)
    assert spec.bottleneck.name == "Weld"
    assert spec.bottleneck_rate == pytest.approx(2 / 2.2)


def test_json_roundtrip():
    spec = load_spec(EXAMPLE)
    assert LineSpec.model_validate_json(spec.model_dump_json()) == spec


def test_with_station_changes_one_station_and_keeps_the_original():
    spec = load_spec(EXAMPLE)
    more = spec.with_station("Weld", machines=3)
    assert more.stations[1].machines == 3
    assert spec.stations[1].machines == 2  # original untouched
    assert more.bottleneck.name == "Cut"  # Weld now does 3 / 2.2 = 1.36 parts/minute


def test_with_station_rejects_unknown_or_invalid_changes():
    spec = load_spec(EXAMPLE)
    with pytest.raises(ValueError):
        spec.with_station("Paint", machines=2)
    with pytest.raises(ValidationError):
        spec.with_station("Cut", buffer_capacity=4)  # first station cannot have a buffer


def test_rate_unit_is_singular():
    assert load_spec(EXAMPLE).rate_unit == "parts/minute"


def test_rejects_buffer_on_first_station():
    bad = {"name": "x", "stations": [_station("A", buffer_capacity=3)]}
    with pytest.raises(ValidationError):
        LineSpec.model_validate(bad)


def test_rejects_duplicate_station_names():
    bad = {"name": "x", "stations": [_station("A"), _station("A")]}
    with pytest.raises(ValidationError):
        LineSpec.model_validate(bad)


def test_rejects_badly_ordered_triangular():
    bad = {
        "name": "x",
        "stations": [
            {"name": "A", "cycle_time": {"kind": "triangular", "low": 2, "mode": 1, "high": 3}}
        ],
    }
    with pytest.raises(ValidationError):
        LineSpec.model_validate(bad)


def test_rejects_unknown_distribution_and_nonpositive_values():
    for ct in ({"kind": "weibull", "mean": 1}, {"kind": "exponential", "mean": 0}):
        bad = {"name": "x", "stations": [{"name": "A", "cycle_time": ct}]}
        with pytest.raises(ValidationError):
            LineSpec.model_validate(bad)
