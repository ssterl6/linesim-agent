"""Command-line demo:  python -m linesim examples/three_station_line.json"""

import argparse

from .model import simulate
from .spec import load_spec


def main() -> None:
    p = argparse.ArgumentParser(description="Simulate a serial production line from a JSON spec.")
    p.add_argument("spec", help="path to a LineSpec JSON file")
    p.add_argument("--time", type=float, default=20000, help="run length (spec time units)")
    p.add_argument("--warmup", type=float, default=1000, help="warm-up to discard")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    spec = load_spec(args.spec)
    r = simulate(spec, run_length=args.time, warmup=args.warmup, seed=args.seed)

    unit = spec.time_unit
    print(f"{spec.name}  ({'saturated' if spec.interarrival is None else 'random arrivals'})")
    print(f"  throughput : {r.throughput:.4f} {spec.rate_unit}   (bottleneck capacity {spec.bottleneck_rate:.4f})")
    print(f"  avg WIP    : {r.avg_wip:.2f} parts")
    print(f"  flow time  : {r.avg_flow_time:.2f} {unit}")
    print()
    print(f"  {'station':<12}{'mach':>5}{'util':>8}{'blocked':>9}{'starved':>9}{'avg queue':>11}")
    for s in r.stations:
        q = "-" if s.avg_buffer is None else f"{s.avg_buffer:.2f}"
        print(f"  {s.name:<12}{s.machines:>5}{s.utilization:>8.1%}{s.blocked:>9.1%}{s.starved:>9.1%}{q:>11}")


if __name__ == "__main__":
    main()
