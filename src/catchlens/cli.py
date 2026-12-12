"""The command line: fetch, run, show."""

from __future__ import annotations

import argparse
import json

from . import report as report_module
from . import sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="catchlens", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download both image sources")
    run = sub.add_parser("run", help="run every experiment and write reports/report.json")
    run.add_argument("--quick", action="store_true", help="a short run, for checking the wiring")
    sub.add_parser("show", help="print the headline numbers from the last run")

    args = parser.parse_args(argv)
    if args.command == "fetch":
        for name, files in sources.fetch_all().items():
            size = sum(f.stat().st_size for f in files) / 1e6
            print(f"{name}: {len(files)} shards, {size:.1f} MB")
        return 0
    if args.command == "run":
        result = report_module.run(quick=args.quick)
        print(f"wrote reports/report.json in {result['seconds']}s")
        return 0
    path = report_module.REPORTS / "report.json"
    if not path.exists():
        print("no report yet; run `catchlens run`")
        return 1
    loaded = json.loads(path.read_text())
    print(json.dumps(
        {
            "counting": loaded["counting"]["summary"]["means"],
            "species": loaded["species"]["summary"]["means"],
            "edge": loaded["edge"]["summary"]["counting"]["entries"],
            "bandwidth": loaded["bandwidth"]["sweep"],
        },
        indent=1,
    ))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
