"""CLI entrypoint for Oopz Music Bot (`python -m oopz_mus` or `oopz-mus`)."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
from pathlib import Path

from oopz_mus.bot.app import OopzMusicBot
from oopz_mus.config import AppConfig


def _load_dotenv_if_present(env_path: str | None = None) -> None:
    try:
        from dotenv import load_dotenv  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        return

    if env_path:
        load_dotenv(env_path, override=False)
    elif Path(".env").is_file():
        load_dotenv(".env", override=False)


def _setup_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Keep noisy HTTP/Playwright logs quieter unless DEBUG
    if level > logging.DEBUG:
        logging.getLogger("aiohttp").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)


async def _run_bot(config: AppConfig) -> None:
    app = OopzMusicBot(config)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except NotImplementedError:
                # Windows event loop doesn't support add_signal_handler
                pass

    bot_task = asyncio.create_task(app.start(), name="oopz-music-bot-main")
    stop_task = asyncio.create_task(stop_event.wait(), name="oopz-music-bot-stop")

    try:
        done, _ = await asyncio.wait(
            {bot_task, stop_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if bot_task in done:
            # Propagate any startup/runtime exception
            bot_task.result()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stop_task.cancel()
        if not bot_task.done():
            bot_task.cancel()
        await app.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oopz-mus",
        description="Oopz 语音 + 打字双模音乐机器人",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="YAML 配置文件路径（默认读取 config.yaml）",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help=".env 环境变量文件路径（默认读取当前目录 .env）",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="覆盖日志级别（DEBUG/INFO/WARNING/ERROR）",
    )
    args = parser.parse_args(argv)

    _load_dotenv_if_present(args.env_file)
    config = AppConfig.load(args.config)
    if args.log_level:
        config.bot.log_level = args.log_level.upper()

    _setup_logging(config.bot.log_level)

    try:
        asyncio.run(_run_bot(config))
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logging.getLogger(__name__).error("Fatal error: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
