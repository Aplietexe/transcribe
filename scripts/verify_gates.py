#!/usr/bin/env python3
"""Offline verification gates shared by CI and verify.sh (stdlib-only)."""

from __future__ import annotations

import argparse
import base64
import csv
import errno
import hashlib
import io
import socket
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

DISALLOWED_WHEEL_PREFIXES = ("tests/", "probes/", ".audit/", "workers/", "skill/")


def check_wheel() -> None:
    wheels = sorted(Path("dist").glob("transcribe_filter-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected 1 wheel, got {wheels}")
    wheel = wheels[0]

    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        bad_zip = [n for n in names if n.startswith(DISALLOWED_WHEEL_PREFIXES)]
        if bad_zip:
            raise SystemExit(f"unexpected files in wheel archive: {bad_zip}")

        records = [n for n in names if n.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise SystemExit(f"expected 1 RECORD entry, got {records}")
        record_name = records[0]

        rows = [
            row
            for row in csv.reader(io.StringIO(zf.read(record_name).decode("utf-8")))
            if row
        ]
        for row in rows:
            if len(row) != 3:
                raise SystemExit(f"malformed RECORD row: {row}")

        recorded = [row[0] for row in rows]
        recorded_set = set(recorded)
        if len(recorded) != len(recorded_set):
            raise SystemExit("duplicate entries in wheel RECORD")

        file_names = [n for n in names if not n.endswith("/")]
        files = set(file_names)
        if len(file_names) != len(files):
            raise SystemExit("duplicate file entries in wheel archive")

        if recorded_set != files:
            raise SystemExit(
                "wheel RECORD/archive mismatch: "
                f"extra_zip={sorted(files - recorded_set)}, "
                f"extra_rec={sorted(recorded_set - files)}"
            )

        for path, digest, size in rows:
            if path == record_name:
                if digest != "" or size != "":
                    raise SystemExit(
                        f"unexpected RECORD self-entry: {(path, digest, size)}"
                    )
                continue
            data = zf.read(path)
            expected = "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(data).digest()
            ).rstrip(b"=").decode("ascii")
            if digest != expected:
                raise SystemExit(
                    f"RECORD hash mismatch for {path}: {digest} != {expected}"
                )
            if size != str(len(data)):
                raise SystemExit(
                    f"RECORD size mismatch for {path}: {size} != {len(data)}"
                )

    wheel_digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(f"{wheel_digest}  {wheel}")


def check_junit(xml_path: Path) -> None:
    root = ET.parse(xml_path).getroot()
    suites = list(root.iter("testsuite"))
    tests = sum(int(suite.attrib["tests"]) for suite in suites)
    skipped = sum(int(suite.attrib["skipped"]) for suite in suites)
    failures = sum(int(suite.attrib["failures"]) for suite in suites)
    errors = sum(int(suite.attrib["errors"]) for suite in suites)
    print(
        f"junit {xml_path}: tests={tests} skipped={skipped} "
        f"failures={failures} errors={errors}"
    )
    bad_cases = any(node.tag in {"failure", "error", "skipped"} for node in root.iter())
    if tests <= 0 or skipped or failures or errors or bad_cases:
        raise SystemExit(f"junit gate failed for {xml_path}")
    if len(root.findall(".//testcase")) != tests:
        raise SystemExit(f"test count mismatch in {xml_path}")


def check_offline() -> None:
    with socket.socket() as sock:
        sock.settimeout(1.0)
        rc = sock.connect_ex(("1.1.1.1", 443))
    if rc != errno.ENETUNREACH:
        raise SystemExit(f"expected no outbound route, got rc={rc}")
    print(f"OUTBOUND_BLOCKED_OK (rc={rc})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wheel", help="Audit the wheel and its RECORD.")
    commands.add_parser("offline", help="Check outbound isolation.")
    junit = commands.add_parser("junit", help="Require tests to pass without skips.")
    junit.add_argument("xml_path", type=Path)
    args = parser.parse_args()
    if args.command == "wheel":
        check_wheel()
    elif args.command == "junit":
        check_junit(args.xml_path)
    else:
        check_offline()


if __name__ == "__main__":
    main()
