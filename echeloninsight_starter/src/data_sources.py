from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from .fetchers.coingecko import get_token_prices_by_contract
from .fetchers.dexscreener import get_token_price_usd
from .fetchers.eth_rpc import (
    detect_eip1967_proxy,
    get_decimals,
    get_latest_block_number,
    get_total_supply,
    sum_mints_burns_erc20_transfer_logs,
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
EVIDENCE_DIR = DATA_DIR / "evidence"


def _get_rpc_urls(cfg: Dict[str, Any]) -> List[str]:
    live_cfg = cfg.get("live_data", {}) or {}
    env_url = (os.getenv("ETHEREUM_RPC_URL") or os.getenv("ETH_RPC_URL") or "").strip()
    env_urls = [env_url] if env_url else []
    urls = live_cfg.get("ethereum_rpc_urls")
    if isinstance(urls, list) and urls:
        return env_urls + [str(url).strip() for url in urls if str(url).strip()]
    single = live_cfg.get("ethereum_rpc_url")
    if single:
        return env_urls + [str(single).strip()]
    return env_urls + [
        "https://ethereum-rpc.publicnode.com",
        "https://rpc.ankr.com/eth",
        "https://eth.llamarpc.com",
        "https://rpc.flashbots.net",
    ]


def load_assets() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "assets.csv")


def _load_offchain_evidence(asset_id: str) -> Dict[str, Any]:
    path = EVIDENCE_DIR / f"{asset_id}.yaml"
    if not path.exists():
        return {"asset_id": asset_id}
    with path.open("r", encoding="utf-8") as file:
        evidence = yaml.safe_load(file) or {}
    return {
        "asset_id": asset_id,
        "audit_date": evidence.get("audit_date"),
        "custodian_tier": evidence.get("custodian_tier"),
        "docs_completeness": evidence.get("docs_completeness"),
        "redemption_clarity": evidence.get("redemption_clarity"),
        "underlying_price": evidence.get("underlying_price_usd"),
        "top10_holders_pct": evidence.get("top10_holders_pct"),
        "contract_verified": evidence.get("contract_verified"),
        "proxy_upgradeable": evidence.get("proxy_upgradeable"),
        "evidence_sources": evidence.get("sources"),
    }


def _fetch_onchain_live(asset_row: Dict[str, Any], cfg: Dict[str, Any], as_of: Optional[dt.datetime] = None) -> Dict[str, Any]:
    as_of = as_of or dt.datetime.utcnow()
    live_cfg = cfg.get("live_data", {}) or {}
    token = str(asset_row["contract_address"])
    rpc_urls = _get_rpc_urls(cfg)

    last_error: Optional[str] = None
    rpc_url_used: Optional[str] = None
    decimals = 18
    supply: Optional[float] = None

    for rpc_url in rpc_urls:
        try:
            decimals = get_decimals(rpc_url, token)
            supply = get_total_supply(rpc_url, token, decimals)
            rpc_url_used = rpc_url
            break
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

    if rpc_url_used is None:
        return {
            "asset_id": asset_row["asset_id"],
            "timestamp": as_of.isoformat(),
            "rpc_url": None,
            "onchain_error": f"Unable to query Ethereum RPC. Last error: {last_error}",
            "supply": None,
            "minted_24h": None,
            "burned_24h": None,
            "tx_count_24h": None,
            "tx_avg_30d": None,
            "top10_holders_pct": None,
            "contract_verified": None,
            "proxy_upgradeable": None,
        }

    minted_24h = burned_24h = tx_count_24h = None
    tx_avg_30d = None
    proxy_upgradeable: Optional[bool] = None
    proxy_impl: Optional[str] = None

    try:
        latest_block = get_latest_block_number(rpc_url_used)
        proxy_upgradeable, proxy_impl = detect_eip1967_proxy(rpc_url_used, token)

        windows = live_cfg.get("onchain_windows", {}) or {}
        hours = int(windows.get("supply_change_hours", 24))
        baseline_days = int(windows.get("baseline_days", 30))
        block_time = float(live_cfg.get("block_time_seconds", 12))

        blocks_24h = int((hours * 3600) / block_time)
        blocks_base = int((baseline_days * 86400) / block_time)
        from_24h = max(0, latest_block - blocks_24h)
        from_base = max(0, latest_block - blocks_base)

        limits = live_cfg.get("rpc_limits", {}) or {}
        minted_24h, burned_24h, tx_count_24h = sum_mints_burns_erc20_transfer_logs(
            rpc_url_used,
            token,
            from_block=from_24h,
            to_block=latest_block,
            decimals=decimals,
            max_chunks=int(limits.get("max_chunks", 40)),
            chunk_size=int(limits.get("chunk_size_blocks", 5000)),
            max_logs_total=int(limits.get("max_logs_total", 50000)),
        )

        _, _, tx_base = sum_mints_burns_erc20_transfer_logs(
            rpc_url_used,
            token,
            from_block=from_base,
            to_block=latest_block,
            decimals=decimals,
            max_chunks=int(limits.get("max_chunks", 40)),
            chunk_size=int(limits.get("chunk_size_blocks", 5000)),
            max_logs_total=int(limits.get("max_logs_total", 50000)),
        )
        if tx_base is not None and baseline_days > 0:
            tx_avg_30d = tx_base / float(baseline_days)
    except Exception as exc:
        last_error = f"{type(exc).__name__}: {exc}"

    result = {
        "asset_id": asset_row["asset_id"],
        "timestamp": as_of.isoformat(),
        "rpc_url": rpc_url_used,
        "supply": supply,
        "minted_24h": minted_24h,
        "burned_24h": burned_24h,
        "tx_count_24h": tx_count_24h,
        "tx_avg_30d": tx_avg_30d,
        "top10_holders_pct": None,
        "contract_verified": None,
        "proxy_upgradeable": proxy_upgradeable,
        "proxy_impl": proxy_impl,
    }
    if last_error and (minted_24h is None and tx_count_24h is None):
        result["onchain_error"] = f"On-chain logs were unavailable on this RPC. Error: {last_error}"
    return result


def _fetch_token_price_live(asset_row: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    live_cfg = cfg.get("live_data", {}) or {}
    providers = live_cfg.get("price_providers") or ["dexscreener", "coingecko"]
    contract = str(asset_row.get("coingecko_contract") or asset_row.get("contract_address") or "").strip()
    platform = asset_row.get("coingecko_platform") or "ethereum"
    last_error = None

    if "dexscreener" in providers:
        price, error = get_token_price_usd(contract)
        if price is not None:
            return {"token_price": price, "price_provider": "dexscreener"}
        last_error = f"DexScreener: {error}"

    if "coingecko" in providers:
        base_url = live_cfg.get("coingecko_base_url", "https://api.coingecko.com/api/v3")
        api_key = live_cfg.get("coingecko_api_key") or None
        vs_currency = live_cfg.get("token_price_vs_currency", "usd")
        try:
            prices = get_token_prices_by_contract(
                platform_id=platform,
                contract_addresses=[contract],
                vs_currency=vs_currency,
                api_key=api_key,
                base_url=base_url,
            )
            token_price = prices.get(contract.lower())
            if token_price is not None:
                return {"token_price": token_price, "price_provider": "coingecko"}
            return {
                "token_price": None,
                "price_provider": "coingecko",
                "price_error": "CoinGecko returned no price for this contract",
            }
        except Exception as exc:
            cg_error = f"CoinGecko: {type(exc).__name__}: {exc}"
            last_error = (last_error + " | " if last_error else "") + cg_error

    return {"token_price": None, "price_provider": None, "price_error": last_error or "No price providers configured"}


def load_features(asset_row: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    asset_id = asset_row["asset_id"]
    onchain = _fetch_onchain_live(asset_row, cfg)
    offchain = _load_offchain_evidence(asset_id)
    price = _fetch_token_price_live(asset_row, cfg)
    merged = {**onchain, **offchain, **price}

    path = EVIDENCE_DIR / f"{asset_id}.yaml"
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            evidence = yaml.safe_load(file) or {}
        for key in ["top10_holders_pct", "contract_verified", "proxy_upgradeable", "underlying_price_usd"]:
            if key in evidence:
                if key == "underlying_price_usd":
                    merged["underlying_price"] = evidence.get(key)
                else:
                    merged[key] = evidence.get(key)
    return merged
