"""Resumable binary extraction through the DeepInfra Chat Completions API."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, ExitStack
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
from threading import Event, Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from binary_protocol import compile_topics, normalize_answer

ROOT = Path(__file__).resolve().parent
ENDPOINT = "https://api.deepinfra.com/v1/openai/chat/completions"
SETTINGS = {"model": "openai/gpt-oss-120b", "reasoning_effort": "medium",
            "temperature": 0, "max_tokens": 1024, "stream": False}
SIZES = {"full": 5728, "validation": 100}
DEFAULT_OUTPUTS = {"full": "results-full", "validation": "results-groundtruth"}
CSV_NAME = "reirradiation_extraction_binary.csv"
# The first runner's hash identifies this checkpoint and inference protocol.
# Update it when that protocol changes. Operational repairs keep existing runs
# resumable, while checksums.json still verifies the installed runner bytes.
CHECKPOINT_PROTOCOL_ID = "25fdb20e084e4c54fdd4f2722b250c76fe420fdccf1a262abdc06a96ff17b132"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replace_file(source, destination):
    for attempt in range(12):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 11:
                raise
            time.sleep(min(0.05 * 2 ** attempt, 1.0))


def atomic_json(path, value):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    replace_file(temporary, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def load_bundle(root, scope):
    checksums = read_json(root / "checksums.json")
    for name, expected in checksums.items():
        if Path(name).name != name or sha256((root / name).read_bytes()) != expected:
            raise ValueError(f"Bundle checksum mismatch for {name}")
    topics = read_json(root / "topics.json")
    headers = read_json(root / "manuscript_columns.json")
    if len(topics) != 61 or headers[0] != "text_for_extraction" or (
        [header.splitlines()[-1] for header in headers[1:]] != [topic["id"] for topic in topics]
    ):
        raise ValueError("The manuscript headers and topic UUIDs do not match")
    identities = read_json(root / "rows.json")
    validation = read_json(root / "validation_rows.json")
    selected = set(validation)
    if len(selected) != len(validation) or len(selected) != SIZES["validation"]:
        raise ValueError("Expected 100 distinct validation records")
    records = []
    seen = set()
    with (root / "input.csv").open(encoding="utf-8", newline="") as stream:
        for i, (row, identity) in enumerate(zip(csv.DictReader(stream), identities, strict=True), 1):
            pmid = identity["recordKey"]
            if (not pmid.isascii() or not pmid.isdigit() or pmid in seen or row["recordKey"] != pmid
                    or row["rowId"] != "PMID:" + pmid or row["rowId"] != identity["rowId"]
                    or int(row["rowIndex"]) != i or identity["rowIndex"] != i or not row["sourceText"].strip()):
                raise ValueError(f"Invalid input identity at row {i}")
            seen.add(pmid)
            if scope == "full" or pmid in selected:
                records.append((identity, row["sourceText"]))
    if len(seen) != SIZES["full"] or not selected <= seen or len(records) != SIZES[scope]:
        raise ValueError("The input scope does not match the frozen study cohort")
    protocol_checksums = {**checksums, "deepinfra_runner.py": CHECKPOINT_PROTOCOL_ID}
    signature = sha256(json.dumps([scope, ENDPOINT, SETTINGS, protocol_checksums], sort_keys=True).encode())
    return records, compile_topics(topics), headers, signature


class RequestCooldown:
    """Pause all workers on a 429, then stagger their request starts."""

    def __init__(self):
        self.lock = Lock()
        self.next_request = 0.0
        self.spacing = 0.0

    def wait(self, stopped):
        while not stopped.is_set():
            with self.lock:
                current = time.monotonic()
                delay = self.next_request - current
                if delay <= 0:
                    self.next_request = current + self.spacing
                    return
            stopped.wait(delay)
        raise InterruptedError("Run stopped")

    def pause(self, seconds):
        with self.lock:
            resume = time.monotonic() + seconds
            if resume > self.next_request:
                self.next_request = resume
                print(f"DeepInfra rate limit (HTTP 429). All workers waiting {math.ceil(seconds)} seconds.", flush=True)
            self.spacing = 1.0


def retry_after_seconds(value):
    if not value:
        return None
    value = value.strip()
    if value.isascii() and value.isdigit():
        return int(value)
    try:
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0.0, (deadline - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def deepinfra_answer(key, prompt, stopped, cooldown):
    body = json.dumps({**SETTINGS, "messages": [{"role": "user", "content": prompt}]}).encode()
    request = Request(ENDPOINT, data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
    })
    attempt = 0
    rate_limits = 0
    transient_failures = 0
    while True:
        cooldown.wait(stopped)
        attempt += 1
        retry_after = None
        try:
            with urlopen(request, timeout=120) as response:
                payload = json.load(response)
            choice = payload["choices"][0]
            content = choice["message"].get("content") or ""
            usage = payload.get("usage") or {}
            if not isinstance(content, str) or not isinstance(usage, dict):
                raise ValueError("Unexpected Chat Completions response")
            details = usage.get("completion_tokens_details") or {}
            return content.strip(), {
                "responseId": payload.get("id"), "model": payload.get("model"),
                "systemFingerprint": payload.get("system_fingerprint"),
                "finishReason": choice.get("finish_reason"), "attempts": attempt,
                "promptTokens": usage.get("prompt_tokens"),
                "completionTokens": usage.get("completion_tokens"),
                "reasoningTokens": details.get("reasoning_tokens"),
                "estimatedCostUsd": usage.get("estimated_cost"),
            }
        except HTTPError as error:
            code = error.code
            retry_after = retry_after_seconds(error.headers.get("Retry-After") if error.headers else None)
            error.close()
            if code == 429:
                rate_limits += 1
                if rate_limits == 10:
                    raise RuntimeError("DeepInfra returned 10 rate-limit responses for one request. Resume once capacity is available.") from None
                delay = max(retry_after or 0, min(5 * 2 ** (rate_limits - 1), 120) + random.random())
                if delay > 900:
                    raise RuntimeError(f"DeepInfra asked for a retry in {math.ceil(delay)} seconds. Resume after that delay.") from None
                cooldown.pause(delay)
                continue
            transient_failures += 1
            if code not in {408, 500, 502, 503, 504} or transient_failures == 4:
                raise RuntimeError(f"DeepInfra returned HTTP {code} after {attempt} attempt(s).") from None
        except (URLError, TimeoutError, ConnectionError):
            transient_failures += 1
            if transient_failures == 4:
                raise RuntimeError(f"DeepInfra connection failed after {attempt} attempt(s).") from None
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            raise RuntimeError("DeepInfra returned an unexpected response format.") from None
        delay = min(60, retry_after) if retry_after is not None else 2 ** transient_failures + random.random()
        if stopped.wait(delay):
            raise InterruptedError("Run stopped")


def checkpoint_matches(saved, identity, source_hash, signature, cde_ids):
    if not isinstance(saved, dict):
        return False
    answers = saved.get("answers")
    return (
        saved.get("bundleSignature") == signature
        and saved.get("input") == identity
        and saved.get("sourceTextSha256") == source_hash
        and isinstance(answers, list)
        and all(isinstance(answer, dict) for answer in answers)
        and [answer.get("cdeId") for answer in answers] == cde_ids[:len(answers)]
    )


class Checkpoints:
    """Serialize short SQLite transactions while API calls run concurrently."""

    def __init__(self, connection):
        self.connection = connection
        self.lock = Lock()
        mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if mode != "wal":
            raise RuntimeError("Checkpoint storage requires a local filesystem with SQLite WAL support.")
        connection.execute("PRAGMA synchronous=FULL")

    def initialize(self, output, records, topics, signature):
        connection = self.connection
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS run_identity (signature TEXT PRIMARY KEY)")
            connection.execute("CREATE TABLE IF NOT EXISTS checkpoints (row_index INTEGER PRIMARY KEY, data TEXT NOT NULL)")
            previous = connection.execute("SELECT signature FROM run_identity").fetchone()
            if previous:
                if previous[0] != signature:
                    raise ValueError("The checkpoint database belongs to a different run.")
                return
            cde_ids = [topic["id"] for topic, _, _ in topics]
            legacy = output / "rows"
            filenames = {path.name for path in legacy.iterdir()} if legacy.is_dir() else set()
            migrated = 0
            for identity, source in records:
                stem = f"{identity['rowIndex']:08d}"
                saved_name, pending_name = stem + ".json", stem + ".pending"
                if saved_name not in filenames and pending_name not in filenames:
                    continue
                source_hash = sha256(source.encode())
                saved = read_json(legacy / saved_name) if saved_name in filenames else None
                if saved_name in filenames and not checkpoint_matches(saved, identity, source_hash, signature, cde_ids):
                    raise ValueError(f"Legacy checkpoint mismatch for PMID {identity['recordKey']}")
                if pending_name in filenames:
                    try:
                        candidate = read_json(legacy / pending_name)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        candidate = None
                    if checkpoint_matches(candidate, identity, source_hash, signature, cde_ids):
                        old_answers = saved["answers"] if saved else []
                        if len(candidate["answers"]) > len(old_answers) and candidate["answers"][:len(old_answers)] == old_answers:
                            saved = candidate
                if saved:
                    self.write(saved)
                    migrated += 1
            connection.execute("INSERT INTO run_identity VALUES (?)", (signature,))
        if migrated:
            print(f"Imported {migrated} existing checkpoints into SQLite.", flush=True)

    def load(self, identity):
        with self.lock:
            row = self.connection.execute("SELECT data FROM checkpoints WHERE row_index = ?", (identity["rowIndex"],)).fetchone()
        return json.loads(row[0]) if row else None

    def write(self, saved):
        self.connection.execute(
            "INSERT OR REPLACE INTO checkpoints VALUES (?, ?)",
            (saved["input"]["rowIndex"], json.dumps(saved, ensure_ascii=False, allow_nan=False)),
        )

    def save(self, saved):
        with self.lock, self.connection:
            self.write(saved)


def extract_record(checkpoints, record, topics, signature, ask, stopped):
    identity, source = record
    source_hash = sha256(source.encode())
    saved = checkpoints.load(identity) or {
        "input": identity, "sourceTextSha256": source_hash, "bundleSignature": signature, "answers": [],
    }
    cde_ids = [topic["id"] for topic, _, _ in topics]
    if not checkpoint_matches(saved, identity, source_hash, signature, cde_ids):
        raise ValueError(f"Checkpoint mismatch for PMID {identity['recordKey']}")
    answers = saved["answers"]
    if len(answers) == len(topics):
        return
    previous = {answer["cdeId"]: answer["value"] for answer in answers}
    for topic, rule, template in topics[len(answers):]:
        if stopped.is_set():
            raise InterruptedError("Run stopped")
        value, raw, status, usage = "", "", "condition-skipped", None
        if rule is None or eval(rule, {"__builtins__": {}}, {"answers": previous}):
            raw, usage = ask(template.replace("[TEXT]", source), stopped)
            value, status = normalize_answer(topic, raw)
        cde_id = topic["id"]
        answers.append({"cdeId": cde_id, "cdeVersion": topic.get("cdeVersion"), "value": value,
                        "rawOutput": raw, "status": status, "usage": usage})
        previous[cde_id] = value
        # Save each paid answer before issuing the next request for this abstract.
        if usage is not None:
            checkpoints.save(saved)
    if answers[-1]["usage"] is None:
        checkpoints.save(saved)


def export_results(output, checkpoints, records, topics, headers, signature, scope):
    names = (CSV_NAME, "record_map.csv", "review_flags.csv", "results.jsonl")
    pending = [output / (name + ".pending") for name in names]
    counts = {topic[0]["id"]: Counter() for topic in topics}
    usage = Counter()
    costs = []
    with ExitStack() as stack:
        writers = [csv.writer(stack.enter_context(path.open("w", encoding="utf-8-sig", newline="")),
                              delimiter=";") for path in pending[:3]]
        wide, record_map, flags = writers
        stream = stack.enter_context(pending[3].open("w", encoding="utf-8", newline="\n"))
        wide.writerow(headers)
        record_map.writerow(["csv_row", "PMID", "source_text_sha256", "duplicate_source_text", "historical_extraction_row"])
        flags.writerow(["PMID", "csv_row", "CDE_ID", "status"])
        for csv_row, (identity, source) in enumerate(records, 2):
            saved = checkpoints.load(identity)
            if saved is None or len(saved["answers"]) != len(topics):
                raise ValueError(f"Incomplete checkpoint for PMID {identity['recordKey']}")
            pmid = identity["recordKey"]
            record_map.writerow([csv_row, pmid, saved["sourceTextSha256"], identity["duplicateSourceText"],
                                 identity["rowIndex"] + 1])
            wide.writerow([source, *[answer["value"] for answer in saved["answers"]]])
            stream.write(json.dumps(saved, ensure_ascii=False, allow_nan=False) + "\n")
            for answer in saved["answers"]:
                cde_id, status = answer["cdeId"], answer["status"]
                counts[cde_id][status] += 1
                if status not in {"answered", "condition-skipped"}:
                    flags.writerow([pmid, csv_row, cde_id, status])
                if answer["usage"] is None:
                    continue
                usage["apiResponses"] += 1
                for name in ("attempts", "promptTokens", "completionTokens", "reasoningTokens"):
                    reported = answer["usage"].get(name)
                    if type(reported) is int:
                        usage[name] += reported
                cost = answer["usage"].get("estimatedCostUsd")
                if type(cost) in (int, float) and math.isfinite(cost):
                    costs.append(cost)
    for name, path in zip(names, pending):
        replace_file(path, output / name)
    manifest = {"rows": len(records), "bundleSignature": signature, "scope": scope, "provider": "DeepInfra"}
    atomic_json(output / "completion.json", {**manifest, "status": "completed", "completedAt": now()})
    atomic_json(output / "manuscript_export.json", {
        **manifest, "fields": len(topics), "fieldStatusCounts": counts,
        "files": {name: sha256((output / name).read_bytes()) for name in names},
        "usage": {**usage, "estimatedCostUsd": math.fsum(costs) if costs else None,
                  "responsesWithReportedCost": len(costs)},
    })


def run(output, records, topics, headers, signature, scope, workers, ask):
    output.mkdir(parents=True, exist_ok=True)
    # Hold a cross-platform OS-backed lock until the run and export finish.
    with closing(sqlite3.connect(output / ".lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError:
            raise RuntimeError("Cannot lock results directory. Check for another running process.") from None
        manifest = output / "run.json"
        if manifest.exists():
            if read_json(manifest)["bundleSignature"] != signature:
                raise ValueError("The results directory belongs to different inputs, scope or settings.")
        else:
            atomic_json(manifest, {"bundleSignature": signature, "scope": scope, "provider": "DeepInfra",
                                  "settings": SETTINGS, "endpoint": ENDPOINT, "startedAt": now()})
        with closing(sqlite3.connect(output / "checkpoints.sqlite3", check_same_thread=False)) as connection:
            checkpoints = Checkpoints(connection)
            checkpoints.initialize(output, records, topics, signature)
            stopped = Event()
            executor = ThreadPoolExecutor(max_workers=workers)
            try:
                tasks = [executor.submit(extract_record, checkpoints, record, topics, signature, ask, stopped) for record in records]
                for i, task in enumerate(as_completed(tasks), 1):
                    task.result()
                    if i == 1 or i % 25 == 0 or i == len(records):
                        print(f"Complete records: {i}/{len(records)}", flush=True)
            finally:
                stopped.set()
                executor.shutdown(wait=True, cancel_futures=True)
            export_results(output, checkpoints, records, topics, headers, signature, scope)


def main(scope):
    parser = argparse.ArgumentParser(description=f"Run GPT-OSS-120B binary extraction for the {scope} cohort.")
    parser.add_argument("--check", action="store_true", help="Verify frozen inputs without sending requests.")
    default_workers = 2 if scope == "full" else 6
    parser.add_argument("--workers", type=int, default=default_workers, help=f"Concurrent abstracts (default {default_workers}).")
    parser.add_argument("--output", type=Path, default=ROOT / DEFAULT_OUTPUTS[scope])
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    key = None
    cooldown = RequestCooldown()

    def ask(prompt, stopped):
        nonlocal key
        return deepinfra_answer(key, prompt, stopped, cooldown)

    try:
        records, topics, headers, signature = load_bundle(ROOT, scope)
        print(f"Verified {len(records)} records and {len(topics)} fields for {scope}.", flush=True)
        if args.check:
            return 0
        key = os.environ.get("DEEPINFRA_API_KEY", "").strip() or os.environ.get("DEEPINFRA_TOKEN", "").strip()
        if not key and sys.stdin.isatty():
            key = getpass.getpass("DeepInfra API token: ").strip()
        if not key:
            raise ValueError("Set DEEPINFRA_API_KEY or enter the token at the interactive prompt.")
        run(args.output.resolve(), records, topics, headers, signature, scope, args.workers, ask)
    except KeyboardInterrupt:
        print("Interrupted. Run the same command to resume.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        print(f"Run stopped: {error}", file=sys.stderr)
        return 1
    print(f"Manuscript CSV and audit files saved in {args.output.resolve()}.")
    return 0
