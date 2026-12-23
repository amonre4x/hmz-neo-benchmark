# -*- coding: utf-8 -*-
"""
Logs a timestamped SHA-256 commitment from local HMZ NEO /api/sovereign_p4
into live_audit/precommit_ledger.jsonl without revealing proprietary execution code.
Run daily before 10:00 EET (EGX open), then commit & push to GitHub for immutable proof.
"""
import datetime as dt
import hashlib
import json
import os
import urllib.request

BASE = "http://127.0.0.1:8800"
LEDGER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "precommit_ledger.jsonl")


def main():
    with urllib.request.urlopen(BASE + "/api/sovereign_p4", timeout=15) as r:
        p4 = json.loads(r.read().decode("utf-8", errors="replace"))

    hy = p4.get("hysteresis") or {}
    leaders = [str(x.get("symbol") or "").upper() for x in (p4.get("top5_leaders") or [])]
    watch = [str(x.get("symbol") or "").upper() for x in (p4.get("watch_near") or [])]

    payload = {
        "utc_timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "market_date_basis": str(p4.get("market_date") or ""),
        "shield_on": bool(hy.get("shield_on", True)),
        "breadth_ema50_pct": hy.get("breadth50_pct"),
        "egx30_close": hy.get("egx30_close"),
        "top5_leaders": leaders,
        "watch_near": watch,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    entry = {
        "utc_timestamp": payload["utc_timestamp"],
        "market_date_basis": payload["market_date_basis"],
        "shield_on": payload["shield_on"],
        "breadth_ema50_pct": payload["breadth_ema50_pct"],
        "leaders_count": len(leaders),
        "commitment_sha256": digest,
        "leaders_disclosed": leaders,
    }
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print("[SHA-256 COMMITMENT LOGGED]", json.dumps(entry, ensure_ascii=False))


if __name__ == "__main__":
    main()