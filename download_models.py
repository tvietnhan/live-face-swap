"""Download optimized ONNX models for RTX 3050 4GB Live Face Swap."""

import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

MODELS_DIR = Path(__file__).resolve().parent / "models"

DOWNLOADS = [
    {
        "filename": "inswapper_128_fp16.onnx",
        "urls": [
            "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx",
            "https://huggingface.co/OwlMaster/AllFiles/resolve/main/inswapper_128_fp16.onnx",
        ],
        "min_bytes": 200_000_000,
    },
    {
        "filename": "buffalo_l.zip",
        "urls": [
            "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
            "https://huggingface.co/datasets/Gourieff/ReActor/resolve/main/models/buffalo_l.zip",
        ],
        "min_bytes": 200_000_000,
        "extract": ["det_10g.onnx", "w600k_r50.onnx"],
    },
]


def download_file(url: str, dest: Path, min_bytes: int) -> bool:
    try:
        with requests.get(url, stream=True, timeout=30, allow_redirects=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            if tmp.stat().st_size < min_bytes:
                print(f"Downloaded file too small ({tmp.stat().st_size} bytes): {url}")
                tmp.unlink(missing_ok=True)
                return False
            tmp.replace(dest)
            return True
    except Exception as exc:
        print(f"Failed {url}: {exc}")
        return False


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for item in DOWNLOADS:
        extract_targets = item.get("extract")
        if extract_targets and all((MODELS_DIR / name).exists() for name in extract_targets):
            print(f"Already present: {', '.join(extract_targets)}")
            continue

        dest = MODELS_DIR / item["filename"]
        if not dest.exists():
            ok = False
            for url in item["urls"]:
                print(f"Downloading {item['filename']} from {url} ...")
                if download_file(url, dest, item["min_bytes"]):
                    ok = True
                    break
            if not ok:
                raise RuntimeError(f"Could not download {item['filename']} from any mirror.")
        else:
            print(f"Already present: {dest.name}")

        if extract_targets:
            print(f"Extracting {', '.join(extract_targets)} from {dest.name} ...")
            with zipfile.ZipFile(dest, "r") as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if base in extract_targets:
                        target_path = MODELS_DIR / base
                        with zf.open(member) as src, open(target_path, "wb") as dst:
                            dst.write(src.read())
                        print(f"Extracted {base} ({target_path.stat().st_size / 1024**2:.1f} MB)")
            dest.unlink(missing_ok=True)

    required = ["inswapper_128_fp16.onnx", "det_10g.onnx", "w600k_r50.onnx"]
    for name in required:
        p = MODELS_DIR / name
        if not p.exists():
            raise FileNotFoundError(f"Missing required model: {p}")
        print(f"OK: {name} ({p.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
