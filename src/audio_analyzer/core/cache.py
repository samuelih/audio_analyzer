"""Feature caching to avoid recomputation."""

import json
import hashlib
from pathlib import Path
from typing import Any, Optional
import numpy as np


class FeatureCache:
    """
    Simple file-based cache for computed features.

    Caches numpy arrays and JSON-serializable data to disk
    using file hash + feature name as key.
    """

    def __init__(self, cache_dir: Optional[str | Path] = None, enabled: bool = True):
        """
        Initialize feature cache.

        Args:
            cache_dir: Directory for cache files (default: ~/.audio_analyzer_cache)
            enabled: Whether caching is enabled
        """
        self.enabled = enabled

        if cache_dir is None:
            self.cache_dir = Path.home() / ".audio_analyzer_cache"
        else:
            self.cache_dir = Path(cache_dir)

        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, file_hash: str, feature_name: str, params: dict) -> str:
        """Generate unique cache key from file hash, feature name, and params."""
        param_str = json.dumps(params, sort_keys=True)
        combined = f"{file_hash}:{feature_name}:{param_str}"
        return hashlib.md5(combined.encode()).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        """Get file path for cache key."""
        return self.cache_dir / f"{cache_key}.npz"

    def get(
        self,
        file_hash: str,
        feature_name: str,
        params: Optional[dict] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Retrieve cached feature data.

        Args:
            file_hash: Hash of source audio file
            feature_name: Name of the feature
            params: Parameters used for extraction

        Returns:
            Cached data dict or None if not found
        """
        if not self.enabled:
            return None

        params = params or {}
        cache_key = self._get_cache_key(file_hash, feature_name, params)
        cache_path = self._get_cache_path(cache_key)

        if not cache_path.exists():
            return None

        try:
            with np.load(cache_path, allow_pickle=True) as data:
                result = {}
                for key in data.files:
                    val = data[key]
                    # Handle 0-d arrays (scalars)
                    if val.ndim == 0:
                        result[key] = val.item()
                    else:
                        result[key] = val
                return result
        except Exception:
            # Cache corrupted, delete and return None
            cache_path.unlink(missing_ok=True)
            return None

    def set(
        self,
        file_hash: str,
        feature_name: str,
        data: dict[str, Any],
        params: Optional[dict] = None,
    ) -> None:
        """
        Store feature data in cache.

        Args:
            file_hash: Hash of source audio file
            feature_name: Name of the feature
            data: Data to cache (dict of arrays/scalars)
            params: Parameters used for extraction
        """
        if not self.enabled:
            return

        params = params or {}
        cache_key = self._get_cache_key(file_hash, feature_name, params)
        cache_path = self._get_cache_path(cache_key)

        try:
            # Convert all values to numpy arrays for storage
            save_data = {}
            for key, val in data.items():
                if isinstance(val, np.ndarray):
                    save_data[key] = val
                elif isinstance(val, (list, tuple)):
                    save_data[key] = np.array(val)
                else:
                    save_data[key] = np.array(val)

            np.savez(cache_path, **save_data)
        except Exception:
            # Failed to cache, continue without caching
            pass

    def clear(self, file_hash: Optional[str] = None) -> int:
        """
        Clear cache entries.

        Args:
            file_hash: If provided, only clear entries for this file
                      If None, clear all cache entries

        Returns:
            Number of entries cleared
        """
        if not self.enabled or not self.cache_dir.exists():
            return 0

        count = 0
        for cache_file in self.cache_dir.glob("*.npz"):
            if file_hash is None:
                cache_file.unlink()
                count += 1
            # Note: We can't filter by file_hash since it's hashed into the key
            # To properly implement this, we'd need a metadata index

        return count

    def get_cache_size(self) -> int:
        """Get total cache size in bytes."""
        if not self.cache_dir.exists():
            return 0
        return sum(f.stat().st_size for f in self.cache_dir.glob("*.npz"))
