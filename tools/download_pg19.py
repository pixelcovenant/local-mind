#!/usr/bin/env python3
"""Downloads PG-19 from DeepMind's public bucket, checking every file's MD5.

Approved by the owner on 2026-12-12 (docs/DATA.md). Uses only the Python
standard library. Files already present with the right checksum are skipped,
so the script can be stopped and run again.

Usage: python3 tools/download_pg19.py data/datasets/pg19
"""

import base64
import concurrent.futures
import hashlib
import json
import pathlib
import sys
import urllib.parse
import urllib.request

BUCKET_LIST_URL = "https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
DOWNLOAD_URL = "https://storage.googleapis.com/deepmind-gutenberg/"
PARALLEL_DOWNLOADS = 16
LIST_PAGE_SIZE = 1000
READ_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 120


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    target_folder = pathlib.Path(sys.argv[1])
    target_folder.mkdir(parents=True, exist_ok=True)

    objects = list_bucket_objects()
    total_bytes = sum(int(item["size"]) for item in objects)
    print(f"{len(objects)} files, {total_bytes / 1e9:.2f} GB in the bucket", flush=True)

    failures = []
    done_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        futures = {pool.submit(download_if_needed, item, target_folder): item["name"] for item in objects}
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except Exception as error:  # reported and counted, never ignored
                failures.append(f"{name}: {error}")
            done_count += 1
            if done_count % 1000 == 0:
                print(f"{done_count}/{len(objects)} files", flush=True)

    if failures:
        print(f"{len(failures)} files failed:")
        for failure in failures[:50]:
            print("  " + failure)
        return 1
    print(f"All {len(objects)} files present and verified.")
    return 0


def list_bucket_objects() -> list:
    objects = []
    page_token = None
    while True:
        query = {"maxResults": str(LIST_PAGE_SIZE), "fields": "items(name,size,md5Hash),nextPageToken"}
        if page_token is not None:
            query["pageToken"] = page_token
        url = BUCKET_LIST_URL + "?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
            page = json.load(response)
        for item in page.get("items", []):
            if not item["name"].endswith("/"):
                objects.append(item)
        page_token = page.get("nextPageToken")
        if page_token is None:
            return objects


def download_if_needed(item: dict, target_folder: pathlib.Path) -> None:
    target_path = target_folder / item["name"]
    expected_md5 = base64.b64decode(item["md5Hash"]).hex()
    if target_path.exists() and file_md5(target_path) == expected_md5:
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = target_path.with_name(target_path.name + ".partial")
    url = DOWNLOAD_URL + urllib.parse.quote(item["name"])
    digest = hashlib.md5()
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, open(partial_path, "wb") as output:
        while True:
            chunk = response.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected_md5:
        partial_path.unlink()
        raise ValueError("checksum mismatch")
    partial_path.replace(target_path)


def file_md5(path: pathlib.Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
