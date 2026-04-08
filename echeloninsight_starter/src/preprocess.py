from __future__ import annotations

from typing import Any, Dict


def coerce_types(features: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(features)
    if "audit_date" in out and out["audit_date"] not in (None, "", "nan"):
        try:
            out["audit_date"] = str(out["audit_date"])[:10]
        except Exception:
            pass
    for key in ["contract_verified", "proxy_upgradeable"]:
        if key in out and isinstance(out[key], str):
            value = out[key].strip().lower()
            if value in ["true", "1", "yes", "y"]:
                out[key] = True
            elif value in ["false", "0", "no", "n"]:
                out[key] = False
    return out
