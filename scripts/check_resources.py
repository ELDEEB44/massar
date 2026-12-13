from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "masaar" / "data" / "resources.json"


def check(url: str) -> bool:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Masaar-Resource-Audit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as response:
            return 200 <= response.status < 400
    except Exception:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Masaar-Resource-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=12) as response:
                return 200 <= response.status < 400
        except Exception:
            return False


def main() -> None:
    data = json.loads(PATH.read_text(encoding="utf-8"))
    checked = datetime.now(timezone.utc).date().isoformat()
    ok = 0
    for resource in data:
        verified = check(resource["url"])
        resource["verified"] = verified
        resource["last_checked"] = checked if verified else None
        print(("OK " if verified else "XX ") + resource["url"])
        ok += verified
    PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {ok}/{len(data)} resource links.")


if __name__ == "__main__":
    main()
