"""Small client for the Vast.ai REST API (Python standard library only).

Endpoints as documented at https://docs.vast.ai/api-reference (read
2026-12-13). The API key is read from a file the owner saved; it is never
printed or logged.
"""

import json
import pathlib
import urllib.error
import urllib.parse
import urllib.request


class VastError(RuntimeError):
    pass


class VastApi:
    def __init__(self, api_base: str, api_key_file: str, timeout_seconds: int):
        key_path = pathlib.Path(api_key_file).expanduser()
        if not key_path.is_file():
            raise VastError(f"No Vast.ai API key file at {key_path}")
        self._api_key = key_path.read_text().strip()
        if not self._api_key:
            raise VastError(f"The API key file {key_path} is empty")
        self._api_base = api_base.rstrip("/")
        self._timeout_seconds = timeout_seconds

    def balance_dollars(self) -> float:
        return float(self._request("GET", "/api/v0/users/current/")["balance"])

    def search_offers(self, query: dict) -> list:
        return self._request("POST", "/api/v0/bundles/", query)["offers"]

    def rent(self, offer_id: int, machine: dict) -> int:
        """Rents an offer and returns the new instance id."""
        answer = self._request("PUT", f"/api/v0/asks/{offer_id}/", machine)
        if not answer.get("success"):
            raise VastError(f"Renting offer {offer_id} failed: {answer}")
        return int(answer["new_contract"])

    def instance(self, instance_id: int) -> dict:
        return self._request("GET", f"/api/v0/instances/{instance_id}/")["instances"]

    def instances(self) -> list:
        found = []
        after_token = None
        while True:
            path = "/api/v1/instances/?limit=25"
            if after_token:
                path += f"&after_token={urllib.parse.quote(after_token)}"
            answer = self._request("GET", path)
            found.extend(answer["instances"])
            after_token = answer.get("next_token")
            if not after_token:
                return found

    def destroy(self, instance_id: int) -> None:
        answer = self._request("DELETE", f"/api/v0/instances/{instance_id}/")
        if not answer.get("success"):
            raise VastError(f"Destroying instance {instance_id} failed: {answer}")

    def _request(self, method: str, path: str, body: dict = None) -> dict:
        data = None
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self._api_base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise VastError(f"{method} {path} failed with HTTP {error.code}: {detail}") from error
