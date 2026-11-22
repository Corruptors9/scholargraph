"""Real Acemap HTTP requests and checksummed response replay; no synthetic fallback."""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .graph import write_json


class SearchError(RuntimeError):
    pass


def request_key(endpoint: str, params: dict) -> str:
    identity = json.dumps({"endpoint": endpoint, "params": params}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def validate_response(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise SearchError("Unexpected Acemap schema: expected an object with results[]")
    for paper in payload["results"]:
        if not isinstance(paper, dict) or not isinstance(paper.get("title") or paper.get("display_name"), str):
            raise SearchError("Malformed paper in Acemap results")
    return payload


class AcemapClient:
    def __init__(self, root: Path, config: dict, mode="replay", cache_dir: Path | None = None):
        if mode not in {"replay", "live", "auto"}:
            raise ValueError("mode must be replay, live or auto")
        self.config, self.mode = config, mode
        self.cache = cache_dir if cache_dir is not None else root / "data/acemap_cache"
        self.manifest_path = self.cache / "manifest.json"
        self.manifest = (json.loads(self.manifest_path.read_text(encoding="utf-8"))
                         if self.manifest_path.exists() else {"schema_version": 1, "requests": {}})
        self.last_request = 0.0
        self.stats = {"http_attempts": 0, "cache_hits": 0, "successful_live_requests": 0}
        self.memo = {}

    def fetch(self, keyword: str, *, page: int = 1, size: int | None = None):
        size = self.config["page_size"] if size is None else size
        if not isinstance(page, int) or page < 1 or not isinstance(size, int) or not 1 <= size <= 100:
            raise ValueError("page must be positive and size must be between 1 and 100")
        params = {"keyword": keyword, "order": "desc", "page": page, "size": size}
        key = request_key(self.config["endpoint"], params)
        if key in self.memo:
            return self.memo[key], key
        entry = self.manifest["requests"].get(key)
        if self.mode != "live" and entry is not None:
            path = self.cache / f"{key}.json"
            if not path.is_file():
                raise SearchError(f"Cached response file is missing for {keyword!r}")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["response_sha256"]:
                raise SearchError(f"Cached response checksum mismatch for {keyword!r}")
            if entry["params"] != params or entry["endpoint"] != self.config["endpoint"]:
                raise SearchError("Cached request identity mismatch")
            try:
                payload = validate_response(json.loads(raw))
            except (ValueError, UnicodeDecodeError) as exc:
                raise SearchError(f"Invalid cached JSON: {exc}") from exc
            self.stats["cache_hits"] += 1
        elif self.mode == "replay":
            raise SearchError(f"No saved real response for {keyword!r}; use --mode live or auto to collect it")
        else:
            raw, payload = self._download(params)
            self.cache.mkdir(parents=True, exist_ok=True)
            path = self.cache / f"{key}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(raw)
            temporary.replace(path)
            self.manifest["requests"][key] = {
                "endpoint": self.config["endpoint"], "params": params,
                "url": self.config["endpoint"] + "?" + urllib.parse.urlencode(params),
                "http_status": 200, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "response_sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                "result_count": len(payload["results"]),
            }
            write_json(self.manifest_path, self.manifest)
            self.stats["successful_live_requests"] += 1
        self.memo[key] = payload
        return payload, key

    def _download(self, params: dict):
        url = self.config["endpoint"] + "?" + urllib.parse.urlencode(params)
        last_error = "unknown error"
        for attempt in range(self.config["retries"] + 1):
            delay = self.config["request_interval_seconds"] - (time.monotonic() - self.last_request)
            if delay > 0:
                time.sleep(delay)
            request = urllib.request.Request(url, headers={
                "User-Agent": "ScholarGraph/1.0 (research prototype)",
                "Accept": "application/json",
            })
            self.last_request = time.monotonic()
            self.stats["http_attempts"] += 1
            try:
                with urllib.request.urlopen(request, timeout=self.config["timeout_seconds"]) as response:
                    if response.status != 200:
                        raise SearchError(f"Unexpected HTTP status {response.status}")
                    raw = response.read(5 * 1024 * 1024 + 1)
                if len(raw) > 5 * 1024 * 1024:
                    raise SearchError("Acemap response exceeds 5 MiB")
                payload = validate_response(json.loads(raw))
                return raw, payload
            except urllib.error.HTTPError as exc:
                last_error = f"HTTP {exc.code} for {params['keyword']!r}"
                if exc.code != 429 and exc.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, SearchError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.config["retries"]:
                time.sleep(0.5 * (2 ** attempt))
        raise SearchError(f"Acemap request failed: {last_error}")
