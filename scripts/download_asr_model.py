#!/usr/bin/env python3
"""Download local SenseVoice-Small (sherpa-onnx) and Silero VAD models with mirror fallback."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

SENSEVOICE_ARCHIVE_URLS = [
    # GitHub official release
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
    # China mirror (gh-proxy / hf-mirror fallback)
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
]

SENSEVOICE_DIRECT_FILES = [
    (
        "model.int8.onnx",
        [
            "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
        ],
    ),
    (
        "tokens.txt",
        [
            "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
        ],
    ),
]

SENSEVOICE_FP32_DIRECT_FILES = [
    (
        "model.onnx",
        [
            "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.onnx",
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.onnx",
        ],
    ),
    SENSEVOICE_DIRECT_FILES[1],
]

SILERO_VAD_URLS = [
    "https://hf-mirror.com/csukuangfj/sherpa-onnx-silero-vad/resolve/main/silero_vad.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://huggingface.co/csukuangfj/sherpa-onnx-silero-vad/resolve/main/silero_vad.onnx",
]


def download_file(urls: list[str], dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for url in urls:
        print(f"Downloading {dest.name} from:\n  {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "oopz-mus-downloader/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                with tmp.open("wb") as fp:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        fp.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded * 100.0 / total
                            print(
                                f"\r  Progress: {downloaded / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                                end="",
                                flush=True,
                            )
                print()
            shutil.move(str(tmp), str(dest))
            return True
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"\n  Failed ({exc}), trying next mirror...")
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return False


def download_sensevoice(model_dir: Path, *, use_archive: bool = False, fp32: bool = False) -> bool:
    model_dir.mkdir(parents=True, exist_ok=True)
    target_model_name = "model.onnx" if fp32 else "model.int8.onnx"
    model_file = model_dir / target_model_name
    tokens_file = model_dir / "tokens.txt"

    if model_file.is_file() and tokens_file.is_file():
        print(f"[OK] SenseVoice model ({target_model_name}) already present in {model_dir}")
        return True

    direct_files = SENSEVOICE_FP32_DIRECT_FILES if fp32 else SENSEVOICE_DIRECT_FILES
    if not use_archive:
        all_ok = True
        for filename, urls in direct_files:
            target = model_dir / filename
            if target.is_file() and target.stat().st_size > 0:
                print(f"[OK] {target} already exists")
                continue
            if not download_file(urls, target):
                all_ok = False
                break
        if all_ok:
            return True

    # Fallback: download official tar.bz2 archive from GitHub Releases
    archive_path = model_dir / "sensevoice.tar.bz2"
    if not download_file([SENSEVOICE_ARCHIVE_URLS[0]], archive_path):
        return False

    print(f"Extracting {archive_path.name}...")
    with tarfile.open(archive_path, "r:bz2") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if name in {target_model_name, "tokens.txt"} and member.isfile():
                extracted = tar.extractfile(member)
                if extracted is not None:
                    (model_dir / name).write_bytes(extracted.read())
    archive_path.unlink(missing_ok=True)
    return model_file.is_file() and tokens_file.is_file()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download local SenseVoice + Silero VAD models")
    parser.add_argument("--models-root", default="data/models", help="Model root directory")
    parser.add_argument("--skip-vad", action="store_true", help="Skip downloading silero_vad.onnx")
    parser.add_argument("--use-archive", action="store_true", help="Prefer GitHub tar.bz2 release")
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Download full-precision model.onnx (~894MB) for highest accuracy instead of model.int8.onnx",
    )
    args = parser.parse_args(argv)

    root = Path(args.models_root)
    sv_dir = root / "sensevoice"
    vad_path = root / "silero_vad.onnx"

    ok_sv = download_sensevoice(sv_dir, use_archive=args.use_archive, fp32=args.fp32)
    if not ok_sv:
        print("[ERROR] Failed to download SenseVoice model.", file=sys.stderr)
        return 1

    if not args.skip_vad:
        if vad_path.is_file() and vad_path.stat().st_size > 0:
            print(f"[OK] Silero VAD already present at {vad_path}")
        else:
            ok_vad = download_file(SILERO_VAD_URLS, vad_path)
            if not ok_vad:
                print(
                    "[WARN] Failed to download silero_vad.onnx; bot will automatically use built-in Energy VAD."
                )

    print("\nAll requested ASR models are ready!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
