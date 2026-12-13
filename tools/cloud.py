#!/usr/bin/env python3
"""Rented graphics cards on Vast.ai, within the owner's limits in content/cloud.json.

Commands:
  balance           account credit
  offers            the cheapest machines that fit the limits (rents nothing)
  machines          every machine on the account, with its price
  destroy-all       destroys every machine labelled for Local Mind (safety stop)

Usage: python3 -I tools/cloud.py <command>
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from vast_api import VastApi, VastError  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "cloud.json"


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        return 1
    settings = json.loads(SETTINGS_PATH.read_text())
    api = VastApi(settings["api_base"], settings["api_key_file"], settings["request_timeout_seconds"])
    try:
        COMMANDS[sys.argv[1]](api, settings)
    except VastError as error:
        print(f"Vast.ai: {error}")
        return 1
    return 0


def show_balance(api: VastApi, settings: dict) -> None:
    print(f"Balance: ${api.balance_dollars():.2f}")


def show_offers(api: VastApi, settings: dict) -> None:
    offers = find_offers(api, settings)
    limit = settings["limits"]["most_dollars_per_hour"]
    if not offers:
        print(f"No offer fits the limits (at most ${limit:.2f}/hour). Nothing was rented.")
        return
    print(f"Cheapest offers at most ${limit:.2f}/hour (nothing is rented):")
    for offer in offers[:settings["offer_search"]["offers_to_show"]]:
        print(f"  offer {offer['id']}: {offer['num_gpus']}x {offer['gpu_name']}, "
              f"${offer['dph_total']:.3f}/hour, reliability {offer.get('reliability2', 0):.3f}, "
              f"{offer.get('disk_space', 0):.0f} GB disk, {offer.get('inet_down', 0):.0f} Mbit/s down, "
              f"{offer.get('geolocation') or 'unknown place'}")


def show_machines(api: VastApi, settings: dict) -> None:
    machines = api.instances()
    if not machines:
        print("No machines on the account.")
        return
    for machine in machines:
        print(f"  machine {machine['id']} ({machine.get('label') or 'no label'}): {machine.get('actual_status')}, "
              f"{machine.get('num_gpus')}x {machine.get('gpu_name')}, ${machine.get('dph_total', 0):.3f}/hour")


def destroy_all(api: VastApi, settings: dict) -> None:
    label = settings["machine"]["label"]
    destroyed = 0
    for machine in api.instances():
        if machine.get("label") != label:
            print(f"  left machine {machine['id']} alone: it is not labelled {label}")
            continue
        api.destroy(machine["id"])
        destroyed += 1
        print(f"  destroyed machine {machine['id']}")
    print(f"Destroyed {destroyed} Local Mind machine(s).")


def find_offers(api: VastApi, settings: dict) -> list:
    search = settings["offer_search"]
    query = {
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "num_gpus": {"eq": 1},
        "gpu_name": {"in": search["gpu_names"]},
        "reliability": {"gte": search["least_reliability"]},
        "disk_space": {"gte": search["least_disk_gigabytes"]},
        "inet_down": {"gte": search["least_download_megabits"]},
        "dph_total": {"lte": settings["limits"]["most_dollars_per_hour"]},
        "order": [["dph_total", "asc"]],
        "type": "ondemand",
        "limit": search["offers_to_show"],
    }
    if search["verified_only"]:
        query["verified"] = {"eq": True}
    offers = api.search_offers(query)
    # The server applies the filters; the price limit is checked again here
    # because it is the owner's spending limit.
    return [offer for offer in offers if offer["dph_total"] <= settings["limits"]["most_dollars_per_hour"]]


COMMANDS = {
    "balance": show_balance,
    "offers": show_offers,
    "machines": show_machines,
    "destroy-all": destroy_all,
}

if __name__ == "__main__":
    sys.exit(main())
