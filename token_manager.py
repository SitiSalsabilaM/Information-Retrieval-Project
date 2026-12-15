"""
Multi-token API key rotator for OpenAI-compatible and Gemini REST endpoints.
Automatically switches to the next token when a token hits rate limit (429),
quota exhaustion, or auth errors (401/402/403).
"""

import json
import re
import time
from pathlib import Path
import requests


class AllTokensExhaustedError(RuntimeError):
    """Raised when all configured API tokens for a model are exhausted."""


class ModelClient:
    def __init__(self, model_alias: str, config: dict, timeout: int = 60):
        self.alias = model_alias
        self.provider_type = config.get("provider_type", "openai_compatible")
        self.base_url = config["base_url"].rstrip("/")
        self.model = config["model"]
        self.max_tokens = config.get("max_tokens")
        self.tokens = [
            t.strip()
            for t in config.get("tokens", [])
            if t.strip() and not t.strip().startswith("ISI_TOKEN_")
        ]
        self.timeout = timeout
        self.current_idx = 0
        self.exhausted_indices: set[int] = set()
        self.cooldown_until: dict[int, float] = {}

    def has_valid_tokens(self) -> bool:
        return len(self.tokens) > len(self.exhausted_indices)

    def _pick_ready_index(self) -> tuple[int | None, float]:
        """Return (index, wait_seconds) for the best available token."""
        if not self.tokens or not self.has_valid_tokens():
            return None, 0.0

        now = time.time()
        n = len(self.tokens)
        best_idx = None
        min_wait = float("inf")

        for offset in range(1, n + 1):
            idx = (self.current_idx + offset) % n
            if idx in self.exhausted_indices:
                continue
            wait = max(0.0, self.cooldown_until.get(idx, 0.0) - now)
            if wait == 0.0:
                return idx, 0.0
            if wait < min_wait:
                min_wait = wait
                best_idx = idx

        return best_idx, min_wait

    def _rotate_token(
        self, reason: str, mark_exhausted: bool = True, cooldown_sec: float = 0.0
    ) -> None:
        old_idx = self.current_idx
        if mark_exhausted:
            self.exhausted_indices.add(old_idx)
        elif cooldown_sec > 0:
            self.cooldown_until[old_idx] = time.time() + cooldown_sec

        nxt, wait_sec = self._pick_ready_index()
        if nxt is None:
            raise AllTokensExhaustedError(
                f"[{self.alias}] Semua token ({len(self.tokens)}) sudah habis/permanen error. "
                f"Alasan terakhir: {reason}."
            )

        self.current_idx = nxt
        if nxt != old_idx:
            print(
                f"[TokenRotator] Model '{self.alias}': Token #{old_idx + 1} ({reason}) "
                f"-> pindah ke Token #{self.current_idx + 1}/{len(self.tokens)}"
            )
        if wait_sec > 0:
            print(f"[{self.alias}] Semua token sedang cooldown, tunggu {wait_sec:.1f} detik...")
            time.sleep(wait_sec)

    def _call_openai_compatible(self, token: str, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.max_tokens:
            payload["max_tokens"] = int(self.max_tokens)

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise requests.HTTPError(
                f"HTTP {resp.status_code}: {resp.text[:350]}", response=resp
            )
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _call_gemini_native(self, token: str, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent?key={token}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if resp.status_code != 200:
            raise requests.HTTPError(
                f"HTTP {resp.status_code}: {resp.text[:350]}", response=resp
            )
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    @staticmethod
    def _parse_retry_after(response, raw_body: str) -> float:
        if response is not None and response.headers.get("Retry-After"):
            try:
                return max(2.0, float(response.headers["Retry-After"]))
            except ValueError:
                pass
        m = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", raw_body, re.IGNORECASE)
        if m:
            return max(2.0, float(m.group(1)) + 1.0)
        return 10.0

    def generate(self, system_prompt: str, user_prompt: str, max_attempts: int = 12) -> str:
        if not self.tokens:
            raise AllTokensExhaustedError(
                f"[{self.alias}] Belum ada token valid di api_keys.json."
            )

        last_err = None
        for attempt in range(max_attempts):
            if not self.has_valid_tokens():
                raise AllTokensExhaustedError(
                    f"[{self.alias}] Semua token sudah habis."
                )
            token = self.tokens[self.current_idx]
            try:
                if self.provider_type == "gemini_native":
                    return self._call_gemini_native(token, system_prompt, user_prompt)
                return self._call_openai_compatible(token, system_prompt, user_prompt)

            except requests.HTTPError as e:
                last_err = e
                code = e.response.status_code if e.response is not None else 0
                raw_body = e.response.text[:350] if e.response is not None else str(e)
                body = raw_body.lower()

                is_daily_or_quota = (
                    code in (401, 402, 403)
                    or "quota" in body
                    or "insufficient" in body
                    or "tokens per day" in body
                    or "requests per day" in body
                    or "tpd" in body
                    or "rpd" in body
                )
                if is_daily_or_quota:
                    self._rotate_token(f"HTTP {code}", mark_exhausted=True)
                    continue

                if code == 429:
                    wait_s = self._parse_retry_after(e.response, raw_body)
                    print(f"[{self.alias}] Detail 429: {raw_body}")
                    self._rotate_token(
                        f"429 cooldown {wait_s:.0f}s",
                        mark_exhausted=False,
                        cooldown_sec=wait_s,
                    )
                    continue

                if code >= 500:
                    time.sleep(2 * (attempt + 1))
                    continue

                raise

            except (requests.RequestException, KeyError, IndexError) as e:
                last_err = e
                time.sleep(2)

        raise RuntimeError(f"[{self.alias}] Gagal setelah {max_attempts} percobaan: {last_err}")


def load_model_clients(keys_path: Path) -> dict[str, ModelClient]:
    with open(keys_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if "models" in cfg:
        pools = cfg.get("token_pools", {})
        models_cfg = cfg["models"]
    else:
        pools = {}
        models_cfg = cfg

    clients = {}
    for alias, mcfg in models_cfg.items():
        resolved = dict(mcfg)
        pool_name = mcfg.get("token_pool")
        if pool_name and "tokens" not in resolved:
            resolved["tokens"] = pools.get(pool_name, [])
        clients[alias] = ModelClient(alias, resolved)
    return clients
