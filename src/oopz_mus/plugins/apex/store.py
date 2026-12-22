"""Persistent JSON store for Oopz user <-> Apex EA account bindings."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from oopz_mus.plugins.apex.models import ApexBinding

logger = logging.getLogger(__name__)


class ApexBindingStore:
    """Stores Oopz UID <-> Apex EA account bindings on disk (mounted under ./data/)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._by_uid: dict[str, ApexBinding] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("bindings") if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                return
            for entry in items:
                if isinstance(entry, dict) and entry.get("oopz_uid"):
                    b = ApexBinding.from_dict(entry)
                    self._by_uid[b.oopz_uid] = b
        except Exception:
            logger.warning("Failed to load Apex bindings from %s", self.path, exc_info=True)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"bindings": [b.to_dict() for b in self._by_uid.values()]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def bind(self, binding: ApexBinding) -> ApexBinding:
        self._by_uid[binding.oopz_uid] = binding
        self._save()
        return binding

    def unbind(self, oopz_uid: str) -> ApexBinding | None:
        removed = self._by_uid.pop(oopz_uid, None)
        if removed is not None:
            self._save()
        return removed

    def get_by_oopz_uid(self, oopz_uid: str) -> ApexBinding | None:
        return self._by_uid.get(oopz_uid)

    def get_by_agora_pid(self, agora_pid: str) -> ApexBinding | None:
        pid = str(agora_pid or "").strip()
        if not pid:
            return None
        for b in self._by_uid.values():
            if b.agora_pid and b.agora_pid == pid:
                return b
        return None

    def update_agora_pid(self, oopz_uid: str, agora_pid: str) -> None:
        b = self._by_uid.get(oopz_uid)
        pid = str(agora_pid or "").strip()
        if b is not None and pid and b.agora_pid != pid:
            b.agora_pid = pid
            self._save()

    def find_by_alias_or_name(self, query: str) -> ApexBinding | None:
        q = (query or "").strip().lower()
        if not q:
            return None
        for b in self._by_uid.values():
            if b.alias and b.alias.lower() == q:
                return b
            if b.ea_name.lower() == q:
                return b
        return None

    def all_bindings(self) -> list[ApexBinding]:
        return list(self._by_uid.values())
