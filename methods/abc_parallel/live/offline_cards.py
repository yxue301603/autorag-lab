"""Search the frozen cross-task literature experience catalogue."""
import hashlib
import json
from pathlib import Path
import re


def lookup(forest, query):
    forest.open()
    path = Path(__file__).resolve().parent.parent / "catalog/cards_v2.json"
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != forest.config["cards_sha256"]:
        raise RuntimeError("Frozen experience catalogue changed")
    cards = json.loads(raw)
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    ranked = sorted(cards, key=lambda card: (
        -len(words & set(re.findall(r"[a-z0-9]+", json.dumps(card).lower()))), card["id"]
    ))
    selected = ranked[:3]
    forest.event("offline_experience", {"query": query, "cards": [c["id"] for c in selected],
                                        "catalog_sha256": checksum})
    return {"cards": selected, "catalog_sha256": checksum}
