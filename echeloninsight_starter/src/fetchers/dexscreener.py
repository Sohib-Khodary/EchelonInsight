from __future__ import annotations

from typing import Optional, Tuple
import requests


def get_token_price_usd(contract_address: str, timeout_s: int = 20) -> Tuple[Optional[float], Optional[str]]:
    """Fetch a token's approximate USD price from DexScreener.

    Endpoint: https://api.dexscreener.com/latest/dex/tokens/{address}

    Returns (price_usd, error).
    - price_usd may be None if the token has no visible DEX liquidity/pairs.
    - error is None on success.
    """
    addr = str(contract_address).strip()
    if not addr:
        return None, "missing contract address"

    url = f"https://api.dexscreener.com/latest/dex/tokens/{addr}"
    headers = {
        "User-Agent": "EchelonInsight/1.0 (academic prototype)",
        "Accept": "application/json",
    }
    try:
        r = requests.get(url, headers=headers, timeout=timeout_s)
        r.raise_for_status()
        j = r.json() or {}
        pairs = j.get("pairs") or []
        if not pairs:
            return None, "DexScreener returned no pairs for this token"

        # Choose the most liquid-looking pair: max (liquidity.usd), then max volume.h24
        def _liq_usd(p):
            liq = (p.get("liquidity") or {}).get("usd")
            try:
                return float(liq) if liq is not None else 0.0
            except Exception:
                return 0.0

        def _vol_h24(p):
            v = (p.get("volume") or {}).get("h24")
            try:
                return float(v) if v is not None else 0.0
            except Exception:
                return 0.0

        best = sorted(pairs, key=lambda p: (_liq_usd(p), _vol_h24(p)), reverse=True)[0]
        price = best.get("priceUsd")
        if price is None:
            return None, "DexScreener pair missing priceUsd"
        return float(price), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
