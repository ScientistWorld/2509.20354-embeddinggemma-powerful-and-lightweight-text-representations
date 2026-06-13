import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge score JSON files into the standard scoring contract.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged: dict = {"experiments": {}}
    for input_path in args.inputs:
        path = Path(input_path)
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for experiment, payload in data.get("experiments", {}).items():
            merged["experiments"].setdefault(experiment, {"results": {}})
            merged["experiments"][experiment]["results"].update(payload.get("results", {}))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(merged, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
