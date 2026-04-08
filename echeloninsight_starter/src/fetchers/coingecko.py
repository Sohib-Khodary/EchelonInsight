from __future__ import annotations
from typing import Optional, Dict, Any, List
import requests

def get_token_prices_by_contract(
    platform_id: str,
    contract_addresses: List[str],
    vs_currency: str = "usd",
    api_key: Optional[str] = None,
    base_url: str = "https://api.coingecko.com/api/v3",
    timeout_s: int = 20,
) -> Dict[str, Optional[float]]:
    """
    Uses CoinGecko 'simple/token_price/{platform}' endpoint to fetch prices by contract address.

    Returns mapping {lowercase_contract: price_or_None}.
    """
    if not contract_addresses:
        return {}
    url = f"{base_url.rstrip('/')}/simple/token_price/{platform_id}"
    params = {
        "contract_addresses": ",".join(contract_addresses),
        "vs_currencies": vs_currency,
    }
    headers = {}
    # CoinGecko supports demo/pro keys via headers, keep optional
    if api_key:
        # Newer docs mention 'x-cg-demo-api-key' for demo and 'x-cg-pro-api-key' for pro;
        # we'll accept either by sending both (harmless if ignored).
        headers["x-cg-demo-api-key"] = api_key
        headers["x-cg-pro-api-key"] = api_key

    r = requests.get(url, params=params, headers=headers, timeout=timeout_s)
    r.raise_for_status()
    data: Dict[str, Any] = r.json() or {}
    out: Dict[str, Optional[float]] = {}
    for addr in contract_addresses:
        key = addr.lower()
        v = data.get(key, {})
        out[key] = v.get(vs_currency)
    return out
