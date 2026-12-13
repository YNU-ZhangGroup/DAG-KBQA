import argparse
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def normalize_prompts(value):
    if isinstance(value, dict):
        return {
            key: (item.replace("Logical Form Source Nodes:", "Source Nodes:")
                  if key == "input" and isinstance(item, str) else normalize_prompts(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalize_prompts(item) for item in value]
    return value


def extract(archive, destination, normalize=False):
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            if item.is_dir():
                continue
            relative = PurePosixPath(item.filename.replace("\\", "/"))
            if relative.is_absolute() or ".." in relative.parts or ":" in str(relative):
                raise ValueError("Unsafe archive member: {}".format(item.filename))
            if normalize and relative.name == "dataset_info.json":
                continue
            target = destination.joinpath(*relative.parts)
            payload = bundle.read(item)
            if normalize and target.suffix == ".json":
                payload = (json.dumps(normalize_prompts(json.loads(payload)),
                                      ensure_ascii=False, indent=2) + "\n").encode("utf8")
            if target.exists():
                if target.read_bytes() == payload:
                    print("Already prepared: {}".format(target.relative_to(ROOT)))
                    continue
                raise FileExistsError("Refusing to overwrite different data: {}".format(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            print("Prepared: {}".format(target.relative_to(ROOT)))


def main():
    parser = argparse.ArgumentParser(description="Prepare bundled raw and instruction datasets.")
    parser.add_argument("--only", choices=("raw", "instructions", "all"), default="all")
    args = parser.parse_args()
    if args.only in ("raw", "all"):
        extract(ROOT / "data/data.zip", ROOT / "data")
    if args.only in ("instructions", "all"):
        extract(ROOT / "LLMs/data/data_for_training_and_testing.zip", ROOT / "LLMs/data", True)


if __name__ == "__main__":
    main()
