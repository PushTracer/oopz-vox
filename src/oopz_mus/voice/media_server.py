"""Local loopback HTTP server to stream cached audio files to headless Chromium."""

from __future__ import annotations

import logging
import secrets
from pathlib import Path
from typing import Any

from oopz_mus.sources.bilibili import guess_audio_mime

logger = logging.getLogger(__name__)


class LocalMediaServer:
    """Serves local audio files on 127.0.0.1 with CORS headers for Agora Web SDK.

    Using a loopback HTTP URL avoids base64-encoding multi-megabyte songs over
    Playwright's evaluate IPC channel while still keeping all network traffic
    strictly on localhost.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self.requested_port = port
        self._port: int = 0
        self._runner: Any = None
        self._site: Any = None
        self._files: dict[str, tuple[Path, str]] = {}
        self._max_entries = 64

    @property
    def base_url(self) -> str:
        if not self._port:
            raise RuntimeError("LocalMediaServer has not been started")
        return f"http://{self.host}:{self._port}"

    @property
    def is_running(self) -> bool:
        return self._runner is not None and self._port > 0

    def register_file(self, path: Path, *, mime_type: str | None = None) -> str:
        """Register a local audio file and return its localhost HTTP URL."""
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Audio file not found: {resolved}")

        token = secrets.token_urlsafe(12)
        ext = resolved.suffix.lower() or ".m4a"
        key = f"{token}{ext}"
        mime = mime_type or guess_audio_mime(resolved)

        # Keep mapping bounded
        while len(self._files) >= self._max_entries:
            oldest_key = next(iter(self._files))
            self._files.pop(oldest_key, None)

        self._files[key] = (resolved, mime)
        return f"{self.base_url}/tracks/{key}"

    async def start(self) -> None:
        if self.is_running:
            return

        from aiohttp import web

        app = web.Application()
        app.router.add_route("OPTIONS", "/tracks/{key}", self._handle_options)
        app.router.add_get("/tracks/{key}", self._handle_track)

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.requested_port)
        await site.start()

        # Resolve actual ephemeral port if requested_port == 0
        sockets = site._server.sockets if site._server else []
        if not sockets:
            await runner.cleanup()
            raise RuntimeError("LocalMediaServer failed to bind socket")
        self._port = int(sockets[0].getsockname()[1])
        self._runner = runner
        self._site = site
        logger.info("LocalMediaServer listening on %s", self.base_url)

    async def close(self) -> None:
        if self._runner is not None:
            try:
                await self._runner.cleanup()
            finally:
                self._runner = None
                self._site = None
                self._port = 0
                self._files.clear()

    async def _handle_options(self, request: Any) -> Any:
        from aiohttp import web

        return web.Response(
            status=204,
            headers={
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
                "Access-Control-Allow-Headers": "Range, Content-Type",
            },
        )

    async def _handle_track(self, request: Any) -> Any:
        from aiohttp import web

        key = request.match_info.get("key", "")
        entry = self._files.get(key)
        if not entry:
            return web.Response(status=404, text="Track not found")

        file_path, mime_type = entry
        if not file_path.is_file():
            self._files.pop(key, None)
            return web.Response(status=404, text="File removed")

        resp = web.FileResponse(path=file_path)
        resp.headers["Content-Type"] = mime_type
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Expose-Headers"] = "Content-Length, Content-Range, Accept-Ranges"
        resp.headers["Cache-Control"] = "no-store"
        return resp
