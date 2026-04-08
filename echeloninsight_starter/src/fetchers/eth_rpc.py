from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import requests

TRANSFER_TOPIC0 = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
ZERO_TOPIC = "0x" + "0" * 64
EIP1967_IMPL_SLOT = "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc"


def _rpc(rpc_url: str, method: str, params: list, timeout_s: int = 25, retries: int = 2) -> Any:
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "EchelonInsight/1.0",
    }
    last_error = None
    for attempt in range(retries + 1):
        try:
            response = requests.post(rpc_url, json=payload, headers=headers, timeout=timeout_s)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            response.raise_for_status()
            body = response.json()
            if "error" in body:
                if attempt < retries and isinstance(body.get("error"), dict) and body["error"].get("code") == -32603:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                raise RuntimeError(f"RPC error {body['error']}")
            return body["result"]
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(0.6 * (attempt + 1))
                continue
            raise
    raise last_error


def _hex_to_int(value: str) -> int:
    return int(value, 16)


def call_uint256(rpc_url: str, to: str, data: str) -> int:
    result = _rpc(rpc_url, "eth_call", [{"to": to, "data": data}, "latest"])
    return _hex_to_int(result)


def get_decimals(rpc_url: str, token: str) -> int:
    try:
        return call_uint256(rpc_url, token, "0x313ce567")
    except Exception:
        return 18


def get_total_supply(rpc_url: str, token: str, decimals: int) -> float:
    raw = call_uint256(rpc_url, token, "0x18160ddd")
    return raw / (10 ** decimals)


def get_latest_block_number(rpc_url: str) -> int:
    return _hex_to_int(_rpc(rpc_url, "eth_blockNumber", []))


def get_logs(rpc_url: str, address: str, from_block: int, to_block: int, topics: List[Optional[str]]) -> List[Dict[str, Any]]:
    request = {
        "address": address,
        "fromBlock": hex(from_block),
        "toBlock": hex(to_block),
        "topics": topics,
    }
    return _rpc(rpc_url, "eth_getLogs", [request])


def get_storage_at(rpc_url: str, address: str, slot: str) -> str:
    return _rpc(rpc_url, "eth_getStorageAt", [address, slot, "latest"])


def detect_eip1967_proxy(rpc_url: str, address: str) -> Tuple[Optional[bool], Optional[str]]:
    try:
        raw = get_storage_at(rpc_url, address, EIP1967_IMPL_SLOT)
        if not isinstance(raw, str) or not raw.startswith("0x"):
            return (None, None)
        if int(raw, 16) == 0:
            return (False, None)
        implementation = "0x" + raw[-40:]
        return (True, implementation)
    except Exception:
        return (None, None)


def sum_mints_burns_erc20_transfer_logs(
    rpc_url: str,
    token: str,
    from_block: int,
    to_block: int,
    decimals: int,
    max_chunks: int = 40,
    chunk_size: int = 10_000,
    max_logs_total: int = 50_000,
) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    minted = 0.0
    burned = 0.0
    tx_count = 0

    def process_logs(logs: List[Dict[str, Any]]) -> None:
        nonlocal minted, burned, tx_count
        for log in logs:
            tx_count += 1
            topics = log.get("topics", [])
            if len(topics) < 3:
                continue
            from_topic = topics[1].lower()
            to_topic = topics[2].lower()
            amount = int(log.get("data", "0x0"), 16) / (10 ** decimals)
            if from_topic == ZERO_TOPIC:
                minted += amount
            if to_topic == ZERO_TOPIC:
                burned += amount

    start = from_block
    chunks = 0
    while start <= to_block:
        end = min(to_block, start + chunk_size)
        logs = get_logs(rpc_url, token, start, end, [TRANSFER_TOPIC0])
        if isinstance(logs, list):
            if tx_count + len(logs) > max_logs_total:
                return (None, None, None)
            process_logs(logs)
        chunks += 1
        if chunks >= max_chunks and end < to_block:
            return (None, None, None)
        start = end + 1

    return (minted, burned, tx_count)
