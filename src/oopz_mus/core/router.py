"""Fault-isolated priority router dispatching events across BotPlugins."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from oopz_mus.core.plugin import (
    BotActionContext,
    BotActionResult,
    BotPlugin,
    BotRuntime,
    TextMessageContext,
    VoiceTranscriptContext,
)

logger = logging.getLogger(__name__)


class PluginRouter:
    """Routes text, voice ASR, and lifecycle events to registered plugins with fault isolation.

    Guarantees:
    - Plugins execute strictly in ascending `priority` order.
    - An exception in one plugin is logged and contained; other plugins remain unaffected.
    - Long-running handlers (such as AI API requests) can run in isolated tasks without
      blocking music controls or platform heartbeats.
    """

    def __init__(self) -> None:
        self._plugins: list[BotPlugin] = []
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @property
    def plugins(self) -> list[BotPlugin]:
        return list(self._plugins)

    def register(self, plugin: BotPlugin) -> None:
        if any(p.name == plugin.name for p in self._plugins):
            raise ValueError(f"Plugin {plugin.name!r} is already registered")
        self._plugins.append(plugin)
        self._plugins.sort(key=lambda p: p.priority)

    def get(self, name: str) -> BotPlugin | None:
        for p in self._plugins:
            if p.name == name:
                return p
        return None

    async def start_all(self, runtime: BotRuntime) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                logger.info("Plugin %r is disabled, skipping start", plugin.name)
                continue
            try:
                await plugin.start(runtime)
                logger.info("Plugin %r started (priority=%d)", plugin.name, plugin.priority)
            except Exception:
                logger.exception("Plugin %r failed to start and will be disabled", plugin.name)
                plugin.enabled = False

    async def stop_all(self) -> None:
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()

        for plugin in reversed(self._plugins):
            try:
                await plugin.stop()
            except Exception:
                logger.exception("Plugin %r raised error during stop", plugin.name)

    async def dispatch_text(self, ctx: TextMessageContext) -> str | None:
        """Dispatch text message by priority. Returns name of consuming plugin or None."""
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                consumed = await plugin.on_text_message(ctx)
                if consumed:
                    return plugin.name
            except Exception:
                logger.exception(
                    "Isolated error in plugin %r while handling text %r",
                    plugin.name,
                    ctx.text[:80],
                )
        return None

    async def dispatch_voice_transcript(self, ctx: VoiceTranscriptContext) -> str | None:
        """Dispatch ASR transcript by priority. Returns name of consuming plugin or None."""
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                consumed = await plugin.on_voice_transcript(ctx)
                if consumed:
                    return plugin.name
            except Exception:
                logger.exception(
                    "Isolated error in plugin %r while handling voice transcript %r",
                    plugin.name,
                    ctx.raw_transcript[:80],
                )
        return None

    async def notify_voice_joined(self, area: str, channel: str) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                await plugin.on_voice_joined(area, channel)
            except Exception:
                logger.exception("Plugin %r error in on_voice_joined", plugin.name)

    async def notify_voice_left(self) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                await plugin.on_voice_left()
            except Exception:
                logger.exception("Plugin %r error in on_voice_left", plugin.name)

    async def notify_playback_event(self, payload: dict[str, Any]) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                await plugin.on_playback_event(payload)
            except Exception:
                logger.exception("Plugin %r error in on_playback_event", plugin.name)

    async def notify_speech_event(self, payload: dict[str, Any]) -> None:
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                await plugin.on_speech_event(payload)
            except Exception:
                logger.exception("Plugin %r error in on_speech_event", plugin.name)

    def collect_help_sections(self) -> list[str]:
        sections: list[str] = []
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                text = plugin.help_section().strip()
                if text:
                    sections.append(text)
            except Exception:
                logger.exception("Plugin %r error in help_section", plugin.name)
        return sections

    async def execute_action(
        self,
        action: str,
        params: dict[str, Any],
        ctx: BotActionContext,
    ) -> BotActionResult:
        """Dispatch a whitelisted bot system action to the owning plugin with fault isolation."""
        action_name = str(action or "").strip().lower()
        if not action_name:
            return BotActionResult(ok=False, message="未指定要执行的系统操作。")
        for plugin in self._plugins:
            if not plugin.enabled:
                continue
            try:
                res = await plugin.execute_action(action_name, params, ctx)
                if res is not None:
                    return res
            except Exception as exc:
                logger.exception(
                    "Isolated error in plugin %r while executing action %r",
                    plugin.name,
                    action_name,
                )
                return BotActionResult(ok=False, message=f"执行操作 {action_name} 时出错：{exc}")
        return BotActionResult(ok=False, message=f"当前未启用或不支持该系统操作：{action_name}")

    def spawn_isolated(self, coro: Any, *, name: str = "plugin-task") -> asyncio.Task[Any]:
        """Run a plugin coroutine in a tracked background task with fault containment."""
        async def _runner() -> Any:
            try:
                return await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in background plugin task %r", name)

        task = asyncio.create_task(_runner(), name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task
