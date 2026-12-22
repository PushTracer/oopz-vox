"""Persistent Oopz-to-Steam bindings for Deadlock."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from oopz_mus.plugins.deadlock.models import DeadlockBinding

logger = logging.getLogger(__name__)


class DeadlockBindingStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()
        self._by_uid: dict[str, DeadlockBinding] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            logger.warning("Failed to load Deadlock bindings from %s", self.path, exc_info=True)
            return
        items = raw.get("bindings") if isinstance(raw, dict) else raw
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict):
                    binding = DeadlockBinding.from_dict(entry)
                    if binding.oopz_uid and binding.account_id:
                        self._by_uid[binding.oopz_uid] = binding

    def _save(self, bindings: dict[str, DeadlockBinding]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"bindings": [binding.to_dict() for binding in bindings.values()]}
        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(payload, temporary, ensure_ascii=False, indent=2)
                temporary.write("\n")
            temporary_path.replace(self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def bind(self, binding: DeadlockBinding) -> DeadlockBinding:
        with self._lock:
            bindings = {**self._by_uid, binding.oopz_uid: binding}
            self._save(bindings)
            self._by_uid = bindings
        return binding

    def unbind(self, oopz_uid: str) -> DeadlockBinding | None:
        with self._lock:
            bindings = self._by_uid.copy()
            removed = bindings.pop(oopz_uid, None)
            if removed is not None:
                self._save(bindings)
                self._by_uid = bindings
            return removed

    def get_by_oopz_uid(self, oopz_uid: str) -> DeadlockBinding | None:
        return self._by_uid.get(oopz_uid)

    def get_by_agora_pid(self, agora_pid: str) -> DeadlockBinding | None:
        pid = str(agora_pid or "").strip()
        if not pid:
            return None
        return next((binding for binding in self._by_uid.values() if binding.agora_pid == pid), None)

    def update_agora_pid(self, oopz_uid: str, agora_pid: str) -> None:
        pid = str(agora_pid or "").strip()
        with self._lock:
            binding = self._by_uid.get(oopz_uid)
            if binding is not None and pid and binding.agora_pid != pid:
                self._save({**self._by_uid, oopz_uid: replace(binding, agora_pid=pid)})
                binding.agora_pid = pid

    def find_by_alias_or_name(self, query: str) -> DeadlockBinding | None:
        normalized = query.strip().casefold()
        if not normalized:
            return None
        bindings = self._by_uid.values()
        for binding in bindings:
            if normalized == str(binding.account_id):
                return binding
        for binding in bindings:
            if normalized in (binding.alias.strip().casefold(), binding.steam_name.strip().casefold()):
                return binding
        return None

    def all_bindings(self) -> list[DeadlockBinding]:
        return list(self._by_uid.values())
