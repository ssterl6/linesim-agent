"""Structured description (the "spec") of a serial production line.

Design rule: the LLM never writes simulation code. It only fills in this spec
as JSON, and `linesim.model` turns a *validated* spec into a SimPy model.
Think of the spec as the work order and the model builder as standard work:
the LLM decides *what* to run, the deterministic code decides *how*.

Conventions
-----------
* All times share one unit (`LineSpec.time_unit`, e.g. "minutes").
* A station's `cycle_time` is the processing time per part on ONE machine.
  With `machines = k`, the station's maximum rate is k / mean(cycle_time).
* `buffer_capacity` is the number of parts that can WAIT in front of a station
  (not counting parts being processed). `None` means unlimited.
* The first station is the entry point, so its `buffer_capacity` must be None:
    - `interarrival` given  -> parts arrive randomly and queue without limit.
    - `interarrival` None   -> "saturated" line: raw material is always
      available, so the first station is never starved. This is the usual
      setup for finding a line's maximum throughput and its bottleneck.
"""

import math
import random
from pathlib import Path
from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator


# --------------------------------------------------------------------------
# Time distributions. Each one knows its mean and how to draw a sample.
# `kind` is the discriminator: it tells pydantic (and the LLM) which one it is.
# --------------------------------------------------------------------------
class Constant(BaseModel):
    """Deterministic time, e.g. an automated machine with no variability."""

    kind: Literal["constant"]
    value: float = Field(gt=0)

    @property
    def mean(self) -> float:
        return self.value

    def sample(self, rng: random.Random) -> float:
        return self.value


class Exponential(BaseModel):
    """Memoryless times (coefficient of variation = 1). Classic queueing model."""

    kind: Literal["exponential"]
    mean: float = Field(gt=0)

    def sample(self, rng: random.Random) -> float:
        return rng.expovariate(1.0 / self.mean)


class Uniform(BaseModel):
    """Equally likely anywhere between low and high."""

    kind: Literal["uniform"]
    low: float = Field(ge=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.high <= self.low:
            raise ValueError("uniform: high must be greater than low")
        return self

    @property
    def mean(self) -> float:
        return (self.low + self.high) / 2.0

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.low, self.high)


class Triangular(BaseModel):
    """Three-point estimate (optimistic / most likely / pessimistic)."""

    kind: Literal["triangular"]
    low: float = Field(ge=0)
    mode: float = Field(gt=0)
    high: float = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if not (self.low <= self.mode <= self.high) or self.low >= self.high:
            raise ValueError("triangular: need low <= mode <= high and low < high")
        return self

    @property
    def mean(self) -> float:
        return (self.low + self.mode + self.high) / 3.0

    def sample(self, rng: random.Random) -> float:
        return rng.triangular(self.low, self.high, self.mode)


class Lognormal(BaseModel):
    """Right-skewed times (typical for manual work). Given by mean and CV."""

    kind: Literal["lognormal"]
    mean: float = Field(gt=0)
    cv: float = Field(gt=0, description="coefficient of variation = std dev / mean")

    def sample(self, rng: random.Random) -> float:
        sigma2 = math.log(1.0 + self.cv ** 2)
        mu = math.log(self.mean) - sigma2 / 2.0
        return rng.lognormvariate(mu, math.sqrt(sigma2))


Distribution = Annotated[
    Union[Constant, Exponential, Uniform, Triangular, Lognormal],
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------
# Stations and the line
# --------------------------------------------------------------------------
class Station(BaseModel):
    name: str = Field(min_length=1)
    machines: int = Field(default=1, ge=1, description="identical parallel machines")
    cycle_time: Distribution
    buffer_capacity: Optional[int] = Field(
        default=None,
        ge=1,
        description="parts that can wait in front of this station; None = unlimited",
    )

    @property
    def max_rate(self) -> float:
        """Parts per time unit if the station never waits (machines / mean cycle time)."""
        return self.machines / self.cycle_time.mean


class LineSpec(BaseModel):
    name: str = Field(min_length=1)
    time_unit: str = "minutes"
    interarrival: Optional[Distribution] = Field(
        default=None,
        description="time between part arrivals; None = saturated line (always material)",
    )
    stations: List[Station] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_line(self):
        names = [s.name for s in self.stations]
        if len(set(names)) != len(names):
            raise ValueError("station names must be unique")
        if self.stations[0].buffer_capacity is not None:
            raise ValueError(
                "the first station is the entry point: leave its buffer_capacity as None"
            )
        return self

    @property
    def bottleneck(self) -> Station:
        """Station with the lowest maximum rate (capacity bottleneck)."""
        return min(self.stations, key=lambda s: s.max_rate)

    @property
    def bottleneck_rate(self) -> float:
        return self.bottleneck.max_rate

    @property
    def rate_unit(self) -> str:
        """Unit of throughput, e.g. "parts/minute" when time_unit is "minutes"."""
        unit = self.time_unit[:-1] if self.time_unit.endswith("s") else self.time_unit
        return f"parts/{unit}"

    def with_station(self, name: str, **changes) -> "LineSpec":
        """Copy of this line with one station changed, e.g. a what-if scenario:

            spec.with_station("Weld", machines=3)
            spec.with_station("Pack", buffer_capacity=10)

        The copy is validated again, so an impossible change (say, a buffer in
        front of the first station) raises a ValidationError instead of
        producing a broken model.
        """
        data = self.model_dump()
        for station in data["stations"]:
            if station["name"] == name:
                station.update(changes)
                break
        else:
            raise ValueError(f"no station named {name!r}")
        return LineSpec.model_validate(data)


def load_spec(path: Union[str, Path]) -> LineSpec:
    """Read and validate a LineSpec from a JSON file."""
    return LineSpec.model_validate_json(Path(path).read_text())
