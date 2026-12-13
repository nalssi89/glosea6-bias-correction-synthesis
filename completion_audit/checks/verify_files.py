"""Verify the audit package and, when available, its recorded project inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys


AUDIT = Path(__file__).resolve().parents[1]


def records(folder_only):
    with (AUDIT / "SHA256SUMS").open(encoding="utf-8") as stream:
        for line in stream:
            digest, name = line.rstrip("\n").split("  ", 1)
            yield "점검 자료", AUDIT, name, digest
    if folder_only:
        return
    for csv_name, group in (("manifest", "원본"), ("gpt_hashes", "GPT 운영 결과")):
        with (AUDIT / "evidence" / f"{csv_name}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                yield group, AUDIT.parent, row["path"], row["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="점검 폴더만 확인")
    args = parser.parse_args()
    verified = {}
    failures = 0
    for group, base, name, expected in records(args.audit_only):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"잘못된 상대 경로 {name}")
        try:
            with (base / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as error:
            print(f"읽기 실패 — {error}", file=sys.stderr)
            failures += 1
            continue
        if actual != expected:
            print(f"해시 불일치 — {name}", file=sys.stderr)
            failures += 1
        else:
            verified[group] = verified.get(group, 0) + 1
    for group, count in verified.items():
        print(f"{group} {count:,}개 일치")
    if failures:
        sys.exit(f"총 {failures:,}개 파일 확인 필요")


if __name__ == "__main__":
    main()
