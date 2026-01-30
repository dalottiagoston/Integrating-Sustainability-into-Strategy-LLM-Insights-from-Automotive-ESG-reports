import requests
from dataclasses import dataclass

@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str
    model: str
    base_url: str = "https://openrouter.ai/api/v1"
    referer: str = "http://localhost"

class OpenRouterClient:
    def __init__(self, cfg: OpenRouterConfig):
        self.cfg = cfg

    def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.6, max_tokens: int = 2700) -> str:
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "HTTP-Referer": self.cfg.referer,
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        r = requests.post(f"{self.cfg.base_url}/chat/completions", headers=headers, json=payload, timeout=120)
        try:
            data = r.json()
        except Exception:
            raise RuntimeError(f"OpenRouter response not JSON. status={r.status_code}, body={r.text[:2000]}")

        if r.status_code != 200:
            raise RuntimeError(f"OpenRouter error. status={r.status_code}, body={data}")

        return data["choices"][0]["message"]["content"].strip()
