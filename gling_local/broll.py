from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import httpx

from .config import PipelineConfig


@dataclass
class BrollAsset:
    query: str
    url: Optional[str]
    provider: str
    description: Optional[str] = None
    thumbnail: Optional[str] = None


class BrollSuggester:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.client = httpx.Client(timeout=20.0) if config.broll_provider != "none" else None

    def suggest(self, queries_response: str) -> List[BrollAsset]:
        queries = [line.strip("- •") for line in queries_response.splitlines() if line.strip()]
        if self.config.broll_provider == "pexels":
            return self._pexels(queries)
        assets = [BrollAsset(query=query, url=None, provider="manual") for query in queries]
        return assets

    def _pexels(self, queries: List[str]) -> List[BrollAsset]:
        if not self.client:
            raise RuntimeError("HTTP client not initialized")
        if not self.config.pexels_api_key:
            raise ValueError("PEXELS_API_KEY required for Pexels integration")
        assets: List[BrollAsset] = []
        for query in queries:
            response = self.client.get(
                "https://api.pexels.com/videos/search",
                params={"query": query, "per_page": 1},
                headers={"Authorization": self.config.pexels_api_key},
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("videos"):
                video = payload["videos"][0]
                assets.append(
                    BrollAsset(
                        query=query,
                        url=video.get("url"),
                        provider="pexels",
                        description=video.get("user", {}).get("name"),
                        thumbnail=(video.get("image")),
                    )
                )
            else:
                assets.append(BrollAsset(query=query, url=None, provider="pexels"))
        return assets


__all__ = ["BrollAsset", "BrollSuggester"]
