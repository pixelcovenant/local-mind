#!/usr/bin/env python3
"""Feeds training with fresh text: downloads permissive Hugging Face datasets
one parquet file at a time, mixes them into chunks of prepared text, and
deletes every download as soon as it has been extracted.

The mix (by bytes, set in content/data_feeder.json) is modern educational web
text, permissively licensed code and maths. Chunks use the same format as
tools/prepare_english.py: plain UTF-8 bytes, documents separated by a zero
byte. Control bytes 0x00 to 0x03 are removed from the text because the
trainer uses them as the document separator and chat markers.

data/feeder/state.json records every source file used, so no file is used
twice and a restart continues where the last run stopped. A fixed validation
set is made once from files reserved for it (never trained on).

Commands (run from anywhere):
  python3 -I tools/data_feeder.py status
  python3 -I tools/data_feeder.py prepare [--chunk-megabytes N]
      makes the validation set if missing, then chunks until the number of
      ready chunks in content/data_feeder.json is reached
  python3 -I tools/data_feeder.py install [--replace-original]
      with training stopped: moves the oldest ready chunk into place as
      data/prepared/english_train.bin; a feeder chunk it replaces is deleted.
      --replace-original is needed once, to replace a file the feeder did
      not make (today's PG-19 english_train.bin)
  python3 -I tools/data_feeder.py delete <chunk name>
      deletes a ready chunk that should not be trained on
"""

import argparse
import copy
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import http.client

import pyarrow.parquet

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "content" / "data_feeder.json"
LOWEST_PRIORITY = 19
BYTES_PER_MEGABYTE = 1_000_000
BYTES_PER_GIGABYTE = 1_000_000_000
DOCUMENT_SEPARATOR = b"\x00"
# The document separator and the chat format's turn markers (mind/byte_data.h).
CONTROL_CHARACTERS = ("\x00", "\x01", "\x02", "\x03")
# GSM8K marks calculator steps as <<48/2=24>> and its final answer after "#### ".
GSM8K_CALCULATOR_NOTE = re.compile(r"<<[^>]*>>")
GSM8K_FINAL_ANSWER_MARK = "\n#### "
STATE_VERSION = 1


def main() -> int:
    arguments = parse_arguments()
    become_low_priority()
    settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    paths = FeederPaths(settings)
    state = load_state(paths.state, settings)

    if arguments.command == "status":
        print_status(settings, paths, state)
        return 0
    if arguments.command == "prepare":
        chunk_megabytes = arguments.chunk_megabytes or settings["chunk_megabytes"]
        prepare(settings, paths, state, int(chunk_megabytes * BYTES_PER_MEGABYTE))
        return 0
    if arguments.command == "install":
        install_next_chunk(settings, paths, state, arguments.replace_original)
        return 0
    if arguments.command == "delete":
        delete_ready_chunk(paths, state, arguments.chunk_name)
        return 0
    raise ValueError(f"Unknown command {arguments.command}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="show chunks, sources and disk use")
    prepare_parser = commands.add_parser("prepare", help="make the validation set and ready chunks")
    prepare_parser.add_argument("--chunk-megabytes", type=float, help="chunk size (default from settings)")
    install_parser = commands.add_parser("install", help="move the oldest ready chunk into training")
    install_parser.add_argument("--replace-original", action="store_true",
                                help="allow replacing an english_train.bin the feeder did not make")
    delete_parser = commands.add_parser("delete", help="delete a ready chunk")
    delete_parser.add_argument("chunk_name")
    return parser.parse_args()


def become_low_priority() -> None:
    # The PC is shared with training and other programs; extraction must
    # never slow them down.
    current_niceness = os.nice(0)
    if current_niceness < LOWEST_PRIORITY:
        os.nice(LOWEST_PRIORITY - current_niceness)


class FeederPaths:
    def __init__(self, settings: dict):
        self.feeder = PROJECT_ROOT / settings["feeder_folder"]
        self.state = self.feeder / "state.json"
        self.downloads = self.feeder / "downloads"
        self.chunks = self.feeder / "chunks"
        self.prepared = PROJECT_ROOT / settings["prepared_folder"]
        self.installed_training_file = self.prepared / settings["installed_training_file"]
        self.validation_file = self.prepared / settings["validation_file"]


# ---------------------------------------------------------------- commands


def prepare(settings: dict, paths: FeederPaths, state: dict, chunk_bytes: int) -> None:
    paths.chunks.mkdir(parents=True, exist_ok=True)
    paths.downloads.mkdir(parents=True, exist_ok=True)
    listings = DatasetListings(settings["download"])

    if state["validation"] is None:
        state = build_validation_set(settings, paths, state, listings)
        save_state(paths.state, state)

    while count_ready_chunks(state) < settings["ready_chunks_kept"]:
        state = build_chunk(settings, paths, state, listings, chunk_bytes)
        save_state(paths.state, state)
    print(f"{count_ready_chunks(state)} chunk(s) ready.", flush=True)


def install_next_chunk(settings: dict, paths: FeederPaths, state: dict, replace_original: bool) -> None:
    if is_training_running(settings["training_service"]):
        raise RuntimeError("Training is running. Stop it first (tools/build.sh stop); "
                           "the trainer has english_train.bin open.")
    ready_chunks = [chunk for chunk in state["chunks"] if chunk["status"] == "ready"]
    if not ready_chunks:
        raise RuntimeError("No ready chunk. Run: python3 -I tools/data_feeder.py prepare")
    next_chunk = ready_chunks[0]

    replaced_chunk = find_installed_chunk(state)
    target = paths.installed_training_file
    if target.exists() and not is_file_of_chunk(target, replaced_chunk) and not replace_original:
        raise RuntimeError(f"{target} was not made by the feeder (today it is PG-19). "
                           "Run install with --replace-original to replace it.")

    # Two renames on one file system: the trainer either sees the old file
    # or the complete new one, never a half-written file.
    temporary_path = target.with_name(target.name + ".feeder-installing")
    os.replace(paths.chunks / next_chunk["name"], temporary_path)
    os.replace(temporary_path, target)

    new_state = copy.deepcopy(state)
    for chunk in new_state["chunks"]:
        if replaced_chunk is not None and chunk["name"] == replaced_chunk["name"]:
            chunk["status"] = "used"
        if chunk["name"] == next_chunk["name"]:
            chunk["status"] = "installed"
    save_state(paths.state, new_state)
    print(f"Installed {next_chunk['name']} ({next_chunk['bytes'] / BYTES_PER_MEGABYTE:.1f} MB) as {target}.")
    if replaced_chunk is not None:
        print(f"{replaced_chunk['name']} was used and is now deleted.")


def delete_ready_chunk(paths: FeederPaths, state: dict, chunk_name: str) -> None:
    matching = [chunk for chunk in state["chunks"] if chunk["name"] == chunk_name]
    if not matching:
        raise RuntimeError(f"No chunk named {chunk_name} in {paths.state}")
    if matching[0]["status"] != "ready":
        raise RuntimeError(f"{chunk_name} is {matching[0]['status']}; only ready chunks can be deleted.")
    (paths.chunks / chunk_name).unlink()
    new_state = copy.deepcopy(state)
    for chunk in new_state["chunks"]:
        if chunk["name"] == chunk_name:
            chunk["status"] = "deleted"
    save_state(paths.state, new_state)
    print(f"Deleted {chunk_name}.")


def print_status(settings: dict, paths: FeederPaths, state: dict) -> None:
    print(f"Disk used in {paths.feeder}: {folder_bytes(paths.feeder) / BYTES_PER_GIGABYTE:.2f} GB "
          f"of {settings['disk_budget_gigabytes']} GB")
    if state["validation"] is None:
        print("Validation set: not made yet")
    else:
        print(f"Validation set: {paths.validation_file}, {state['validation']['bytes'] / BYTES_PER_MEGABYTE:.2f} MB")
    for chunk in state["chunks"]:
        print(f"  {chunk['name']}: {chunk['status']}, {chunk['bytes'] / BYTES_PER_MEGABYTE:.1f} MB, "
              f"shares {format_shares(chunk['source_bytes'])}")
    for source_name, source_state in state["sources"].items():
        current = source_state["current"]
        place = "no file open"
        if current is not None:
            place = (f"in {current['dataset']}/{current['path']}, "
                     f"row group {current['order_position']}, row {current['next_row']}")
        print(f"  {source_name}: {len(source_state['finished_files'])} file(s) finished, {place}")


# ---------------------------------------------------------------- building


def build_validation_set(settings: dict, paths: FeederPaths, state: dict, listings: "DatasetListings") -> dict:
    """Takes about validation_megabytes from each source, from files reserved
    for validation, so validation text can never also be training text."""
    print("Making the validation set.", flush=True)
    documents = []
    source_bytes = {}
    reserved_files = []
    for source in settings["sources"]:
        target_bytes = int(source["validation_megabytes"] * BYTES_PER_MEGABYTE)
        taken_bytes = 0
        for dataset in source["datasets"]:
            for file_entry in listings.validation_files(dataset):
                reserved_files.append({"dataset": dataset["name"], "path": file_entry["path"]})
                if taken_bytes >= target_bytes:
                    continue
                local_path = fetch_source_file(settings, paths, dataset, file_entry, reserve_bytes=0)
                file_documents = read_validation_documents(settings, dataset, local_path, target_bytes - taken_bytes)
                local_path.unlink()
                documents.extend(file_documents)
                taken_bytes += sum(len(document) for document in file_documents)
        if taken_bytes < target_bytes:
            raise RuntimeError(f"The validation files of {source['name']} gave only {taken_bytes} bytes.")
        source_bytes[source["name"]] = taken_bytes

    random.Random(f"{settings['shuffle_seed']}:validation").shuffle(documents)
    total_bytes = write_documents_atomically(documents, paths.validation_file)
    print(f"Validation set: {total_bytes / BYTES_PER_MEGABYTE:.2f} MB, shares {format_shares(source_bytes)} "
          f"-> {paths.validation_file}", flush=True)
    new_state = copy.deepcopy(state)
    new_state["validation"] = {"bytes": total_bytes, "source_bytes": source_bytes, "reserved_files": reserved_files}
    return new_state


def read_validation_documents(settings: dict, dataset: dict, local_path: pathlib.Path, target_bytes: int) -> list:
    parquet_file = pyarrow.parquet.ParquetFile(local_path)
    order = row_group_order(settings["shuffle_seed"], dataset["name"], local_path.name, parquet_file.num_row_groups)
    documents = []
    taken_bytes = 0
    for row_group in order:
        wait_for_memory(settings)
        for document in documents_in_row_group(dataset, parquet_file, row_group, first_row=0):
            if document is None:
                continue
            documents.append(document)
            taken_bytes += len(document)
            if taken_bytes >= target_bytes:
                return documents
    return documents


def build_chunk(settings: dict, paths: FeederPaths, state: dict, listings: "DatasetListings", chunk_bytes: int) -> dict:
    chunk_number = state["next_chunk_number"]
    chunk_name = f"chunk_{chunk_number:04d}.bin"
    print(f"Making {chunk_name} ({chunk_bytes / BYTES_PER_MEGABYTE:.0f} MB).", flush=True)
    new_state = copy.deepcopy(state)
    documents = []
    source_bytes = {}
    files_read = []
    for source in settings["sources"]:
        target_bytes = int(source["share"] * chunk_bytes)
        source_documents, source_state, source_files = take_source_documents(
            settings, paths, source, new_state, listings, target_bytes, chunk_bytes)
        documents.extend(source_documents)
        source_bytes[source["name"]] = sum(len(document) for document in source_documents)
        new_state["sources"][source["name"]] = source_state
        files_read.extend(source_files)

    random.Random(f"{settings['shuffle_seed']}:chunk:{chunk_number}").shuffle(documents)
    total_bytes = write_documents_atomically(documents, paths.chunks / chunk_name)
    print(f"{chunk_name}: {total_bytes / BYTES_PER_MEGABYTE:.1f} MB, {len(documents)} documents, "
          f"shares {format_shares(source_bytes)}", flush=True)
    new_state["chunks"].append({"name": chunk_name, "status": "ready", "bytes": total_bytes,
                                "documents": len(documents), "source_bytes": source_bytes, "files_read": files_read})
    new_state["next_chunk_number"] = chunk_number + 1
    return new_state


def take_source_documents(settings: dict, paths: FeederPaths, source: dict, state: dict,
                          listings: "DatasetListings", target_bytes: int, chunk_bytes: int) -> tuple:
    """Reads documents from one source until target_bytes are taken.

    Returns the documents, the source's new state and the files read. A
    file's row groups are read in a shuffled order (fixed per file) because
    the files are sorted, for example FineWeb-Edu by crawl date."""
    source_state = copy.deepcopy(state["sources"][source["name"]])
    datasets_by_name = {dataset["name"]: dataset for dataset in source["datasets"]}
    documents = []
    taken_bytes = 0
    files_read = []
    while taken_bytes < target_bytes:
        if source_state["current"] is None:
            source_state["current"] = choose_next_file(source, source_state, state, listings)
        current = source_state["current"]
        dataset = datasets_by_name[current["dataset"]]
        file_entry = listings.entry(dataset, current["path"])
        local_path = fetch_source_file(settings, paths, dataset, file_entry, reserve_bytes=chunk_bytes)
        files_read.append({"dataset": current["dataset"], "path": current["path"]})

        parquet_file = pyarrow.parquet.ParquetFile(local_path)
        order = row_group_order(settings["shuffle_seed"], dataset["name"], local_path.name, parquet_file.num_row_groups)
        while taken_bytes < target_bytes and current["order_position"] < len(order):
            wait_for_memory(settings)
            row_group = order[current["order_position"]]
            for document in documents_in_row_group(dataset, parquet_file, row_group, current["next_row"]):
                current["next_row"] += 1
                if document is None:
                    continue
                documents.append(document)
                taken_bytes += len(document)
                if taken_bytes >= target_bytes:
                    break
            if current["next_row"] >= parquet_file.metadata.row_group(row_group).num_rows:
                current["order_position"] += 1
                current["next_row"] = 0

        if current["order_position"] >= len(order):
            # Everything in this file is extracted: the download goes now.
            # If this run stops before the chunk is saved, the state on disk
            # still points into this file and it is downloaded again.
            local_path.unlink()
            source_state["finished_files"].append({"dataset": current["dataset"], "path": current["path"]})
            source_state["current"] = None
    return documents, source_state, files_read


def choose_next_file(source: dict, source_state: dict, state: dict, listings: "DatasetListings") -> dict:
    used = {(entry["dataset"], entry["path"]) for entry in source_state["finished_files"]}
    reserved = {(entry["dataset"], entry["path"]) for entry in state["validation"]["reserved_files"]}
    for dataset in source["datasets"]:
        for file_entry in listings.training_files(dataset):
            key = (dataset["name"], file_entry["path"])
            if key in used or key in reserved:
                continue
            return {"dataset": dataset["name"], "path": file_entry["path"], "order_position": 0, "next_row": 0}
    raise RuntimeError(f"Source {source['name']} has no unused files left. Add a dataset to content/data_feeder.json.")


def row_group_order(seed: int, dataset_name: str, file_name: str, row_group_count: int) -> list:
    order = list(range(row_group_count))
    random.Random(f"{seed}:{dataset_name}:{file_name}").shuffle(order)
    return order


def write_documents_atomically(documents: list, output_path: pathlib.Path) -> int:
    partial_path = output_path.with_name(output_path.name + ".partial")
    total_bytes = 0
    with open(partial_path, "wb") as output:
        for document in documents:
            output.write(document)
            total_bytes += len(document)
    os.replace(partial_path, output_path)
    return total_bytes


# ---------------------------------------------------------------- formats


def documents_in_row_group(dataset: dict, parquet_file, row_group: int, first_row: int) -> list:
    """One entry per row from first_row on: the document's bytes with its
    separator, or None when the row is filtered out."""
    columns = columns_for_format(dataset)
    table = parquet_file.read_row_group(row_group, columns=list(columns.values()))
    values = {role: table.column(column_name).to_pylist()[first_row:] for role, column_name in columns.items()}
    row_count = table.num_rows - first_row
    documents = []
    for row in range(row_count):
        row_values = {role: column_values[row] for role, column_values in values.items()}
        documents.append(format_document(dataset, row_values))
    return documents


def columns_for_format(dataset: dict) -> dict:
    if dataset["format"] == "text":
        return {"text": dataset["text_column"], "date": dataset["date_column"]}
    if dataset["format"] == "code":
        return {"code": "code", "repository": "repo_name", "path": "path", "language": "language", "licence": "license"}
    if dataset["format"] == "question_answer":
        return {"question": "question", "answer": "answer"}
    raise ValueError(f"Unknown format {dataset['format']} for {dataset['name']}")


def format_document(dataset: dict, row: dict):
    """The document's bytes with its separator, or None to leave the row out."""
    if dataset["format"] == "text":
        text = format_dated_text(row, dataset["latest_date_kept"])
    elif dataset["format"] == "code":
        text = format_code_file(row, dataset["licences_kept"], dataset["header_template"])
    else:
        text = format_question_answer(row, dataset["template"])
    if text is None:
        return None
    text = remove_control_characters(text).strip()
    if not text:
        return None
    return text.encode("utf-8") + DOCUMENT_SEPARATOR


def format_dated_text(row: dict, latest_date_kept: str):
    # Both date formats used ("CC-MAIN-2022-49", "2022-11-30 23:59:59") sort
    # as text in date order.
    if row["date"] is None or row["date"] > latest_date_kept:
        return None
    return row["text"]


def format_code_file(row: dict, licences_kept: list, header_template: str):
    if row["licence"] not in licences_kept:
        return None
    header = header_template.format(language=row["language"], path=row["path"], repository=row["repository"])
    return header + row["code"].replace("\r\n", "\n")


def format_question_answer(row: dict, template: str) -> str:
    working, separator, final_answer = row["answer"].rpartition(GSM8K_FINAL_ANSWER_MARK)
    if not separator:
        raise ValueError(f"GSM8K answer without a final answer mark: {row['answer'][:200]!r}")
    working = GSM8K_CALCULATOR_NOTE.sub("", working)
    return template.format(question=row["question"].strip(), working=working.strip(), final_answer=final_answer.strip())


def remove_control_characters(text: str) -> str:
    for control in CONTROL_CHARACTERS:
        text = text.replace(control, "")
    return text


# ---------------------------------------------------------------- downloads


class DatasetListings:
    """File lists of the datasets on Hugging Face, fetched once per run."""

    def __init__(self, download_settings: dict):
        self.download_settings = download_settings
        self.files_by_dataset = {}

    def training_files(self, dataset: dict) -> list:
        files = self.files(dataset)
        return files[:len(files) - dataset["validation_files"]]

    def validation_files(self, dataset: dict) -> list:
        files = self.files(dataset)
        return files[len(files) - dataset["validation_files"]:]

    def entry(self, dataset: dict, path: str) -> dict:
        for file_entry in self.files(dataset):
            if file_entry["path"] == path:
                return file_entry
        raise RuntimeError(f"{dataset['name']}/{path} is no longer listed on Hugging Face.")

    def files(self, dataset: dict) -> list:
        if dataset["name"] not in self.files_by_dataset:
            self.files_by_dataset[dataset["name"]] = self.fetch_listing(dataset)
        return self.files_by_dataset[dataset["name"]]

    def fetch_listing(self, dataset: dict) -> list:
        hub = self.download_settings["hub_address"]
        page_address = f"{hub}/api/datasets/{dataset['name']}/tree/main/{dataset['folder']}"
        files = []
        while page_address is not None:
            entries, page_address = with_retries(lambda address=page_address: fetch_listing_page(address, self.download_settings),
                                                 f"listing {dataset['name']}", self.download_settings)
            for entry in entries:
                if entry["type"] != "file" or not entry["path"].startswith(dataset["file_prefix"]):
                    continue
                if not entry["path"].endswith(".parquet"):
                    continue
                files.append({"path": entry["path"], "size": entry["size"], "sha256": entry["lfs"]["oid"]})
        if not files:
            raise RuntimeError(f"No parquet files found for {dataset['name']} in {dataset['folder']}.")
        return sorted(files, key=lambda file_entry: file_entry["path"])


def fetch_listing_page(address: str, download_settings: dict) -> tuple:
    """One page of a tree listing, and the next page's address (the Hub sends
    it in a Link header when there are more than 1,000 files)."""
    request = urllib.request.Request(address, headers={"User-Agent": download_settings["user_agent"]})
    with urllib.request.urlopen(request, timeout=download_settings["timeout_seconds"]) as response:
        entries = json.loads(response.read())
        next_address = None
        link_header = response.headers.get("Link")
        if link_header is not None:
            match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
            if match is not None:
                next_address = match.group(1)
    return entries, next_address


def fetch_source_file(settings: dict, paths: FeederPaths, dataset: dict, file_entry: dict,
                      reserve_bytes: int) -> pathlib.Path:
    """Downloads a parquet file unless it is already here, checking its size
    and SHA-256 against the listing. reserve_bytes is room kept free for the
    chunk being built."""
    folder = paths.downloads / dataset["name"].replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    local_path = folder / pathlib.PurePosixPath(file_entry["path"]).name
    if local_path.exists() and local_path.stat().st_size == file_entry["size"]:
        return local_path

    partial_path = local_path.with_name(local_path.name + ".partial")
    already_downloaded = 0
    if partial_path.exists():
        already_downloaded = partial_path.stat().st_size
    check_disk_budget(settings, paths, file_entry["size"] - already_downloaded + reserve_bytes)

    download_settings = settings["download"]
    address = f"{download_settings['hub_address']}/datasets/{dataset['name']}/resolve/main/{file_entry['path']}"
    print(f"Downloading {dataset['name']}/{file_entry['path']} ({file_entry['size'] / BYTES_PER_MEGABYTE:.0f} MB).", flush=True)
    with_retries(lambda: download_remaining(address, partial_path, file_entry["size"], download_settings),
                 f"downloading {file_entry['path']}", download_settings)

    downloaded_size = partial_path.stat().st_size
    if downloaded_size != file_entry["size"]:
        raise RuntimeError(f"{partial_path} has {downloaded_size} bytes, the listing says {file_entry['size']}.")
    if file_sha256(partial_path) != file_entry["sha256"]:
        partial_path.unlink()
        raise RuntimeError(f"{file_entry['path']} failed its SHA-256 check; the download was deleted.")
    os.replace(partial_path, local_path)
    return local_path


def download_remaining(address: str, partial_path: pathlib.Path, expected_size: int, download_settings: dict) -> None:
    """Continues a download where the partial file ends (resumable)."""
    already_downloaded = 0
    if partial_path.exists():
        already_downloaded = partial_path.stat().st_size
    if already_downloaded == expected_size:
        return
    if already_downloaded > expected_size:
        partial_path.unlink()
        already_downloaded = 0

    headers = {"User-Agent": download_settings["user_agent"]}
    if already_downloaded > 0:
        headers["Range"] = f"bytes={already_downloaded}-"
    request = urllib.request.Request(address, headers=headers)
    with urllib.request.urlopen(request, timeout=download_settings["timeout_seconds"]) as response:
        # A server that ignores the range sends the whole file again.
        append = already_downloaded > 0 and response.status == http.HTTPStatus.PARTIAL_CONTENT
        with open(partial_path, "ab" if append else "wb") as output:
            while True:
                block = response.read(download_settings["block_bytes"])
                if not block:
                    break
                output.write(block)
    if partial_path.stat().st_size != expected_size:
        raise ConnectionError(f"Download of {address} ended early at {partial_path.stat().st_size} of {expected_size} bytes.")


def with_retries(action, description: str, download_settings: dict):
    attempts = download_settings["attempts"]
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except (OSError, http.client.HTTPException) as error:
            print(f"Attempt {attempt} of {attempts} failed while {description}: {error}", flush=True)
            if attempt == attempts:
                raise RuntimeError(f"Gave up {description} after {attempts} attempts.") from error
            time.sleep(download_settings["seconds_between_attempts"])


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while True:
            block = source.read(BYTES_PER_MEGABYTE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- resources and state


def check_disk_budget(settings: dict, paths: FeederPaths, extra_bytes: int) -> None:
    budget_bytes = settings["disk_budget_gigabytes"] * BYTES_PER_GIGABYTE
    used_bytes = folder_bytes(paths.feeder)
    if used_bytes + extra_bytes > budget_bytes:
        raise RuntimeError(f"{paths.feeder} would grow to {(used_bytes + extra_bytes) / BYTES_PER_GIGABYTE:.2f} GB, "
                           f"over its budget of {settings['disk_budget_gigabytes']} GB. Install or delete a chunk first.")


def folder_bytes(folder: pathlib.Path) -> int:
    total_bytes = 0
    for file_path in folder.rglob("*"):
        if file_path.is_file():
            total_bytes += file_path.stat().st_size
    return total_bytes


def wait_for_memory(settings: dict) -> None:
    minimum_bytes = settings["minimum_available_memory_gigabytes"] * BYTES_PER_GIGABYTE
    while available_memory_bytes() < minimum_bytes:
        print(f"Under {settings['minimum_available_memory_gigabytes']} GB of memory available; "
              f"waiting {settings['memory_wait_seconds']} s.", flush=True)
        time.sleep(settings["memory_wait_seconds"])


def available_memory_bytes() -> int:
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            kibibytes = int(line.split()[1])
            return kibibytes * 1024
    raise RuntimeError("MemAvailable is missing from /proc/meminfo.")


def is_training_running(service_name: str) -> bool:
    result = subprocess.run(["systemctl", "--user", "is-active", "--quiet", service_name], check=False)
    return result.returncode == 0


def find_installed_chunk(state: dict):
    for chunk in state["chunks"]:
        if chunk["status"] == "installed":
            return chunk
    return None


def is_file_of_chunk(path: pathlib.Path, chunk) -> bool:
    if chunk is None:
        return False
    return path.stat().st_size == chunk["bytes"]


def count_ready_chunks(state: dict) -> int:
    return sum(1 for chunk in state["chunks"] if chunk["status"] == "ready")


def format_shares(source_bytes: dict) -> str:
    total_bytes = sum(source_bytes.values())
    if total_bytes == 0:
        return "none"
    return ", ".join(f"{name} {100 * count / total_bytes:.1f}%" for name, count in source_bytes.items())


def empty_state() -> dict:
    return {"version": STATE_VERSION, "validation": None, "next_chunk_number": 1, "chunks": [], "sources": {}}


def load_state(state_path: pathlib.Path, settings: dict) -> dict:
    if not state_path.exists():
        state = empty_state()
    else:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["version"] != STATE_VERSION:
        raise RuntimeError(f"{state_path} has version {state['version']}; this tool reads version {STATE_VERSION}.")
    for source in settings["sources"]:
        if source["name"] not in state["sources"]:
            state["sources"][source["name"]] = {"finished_files": [], "current": None}
    return state


def save_state(state_path: pathlib.Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = state_path.with_name(state_path.name + ".partial")
    partial_path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    os.replace(partial_path, state_path)


if __name__ == "__main__":
    sys.exit(main())
