"""External provider adapters. Credentials are never persisted by this package."""

from core.v2.data.providers.sharadar import SharadarClient

__all__ = ["SharadarClient"]

