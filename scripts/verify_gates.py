#!/usr/bin/env python3
"""Offline verification gates shared by CI and verify.sh (stdlib-only)."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import socket
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

DISALLOWED_WHEEL_PREFIXES = ("tests/", "probes/", ".audit/", "workers/", "skill/")


def check_wheel() -> int:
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
    return 0


def check_junit(xml_path: Path) -> int:
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise SystemExit(f"missing testsuite in {xml_path}")
    tests = sum(int(suite.attrib["tests"]) for suite in suites)
    skipped = sum(int(suite.attrib["skipped"]) for suite in suites)
    failures = sum(int(suite.attrib["failures"]) for suite in suites)
    errors = sum(int(suite.attrib["errors"]) for suite in suites)
    print(
        f"junit {xml_path}: tests={tests} skipped={skipped} "
        f"failures={failures} errors={errors}"
    )
    if not (tests > 0 and skipped == 0 and failures == 0 and errors == 0):
        raise SystemExit(
            f"junit gate failed for {xml_path}: "
            f"tests={tests} skipped={skipped} failures={failures} errors={errors}"
        )
    return 0


def check_offline() -> int:
    with socket.socket() as sock:
        sock.settimeout(1.0)
        rc = sock.connect_ex(("1.1.1.1", 443))
    if rc == 0:
        raise SystemExit(f"expected outbound network to be blocked, got rc={rc}")
    print(f"OUTBOUND_BLOCKED_OK (rc={rc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline verification gates.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("wheel", help="Audit built wheel archive and RECORD.")
    junit_parser = subparsers.add_parser(
        "junit",
        help="Require non-empty JUnit XML with zero skips, failures, or errors.",
    )
    junit_parser.add_argument("xml_path", type=Path)
    subparsers.add_parser("offline", help="Verify outbound network access is blocked.")

    args = parser.parse_args(argv)
    if args.command == "wheel":
        return check_wheel()
    if args.command == "junit":
        return check_junit(args.xml_path)
    if args.command == "offline":
        return check_offline()
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
