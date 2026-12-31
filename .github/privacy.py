"""Check Git metadata and new blobs without printing personal values or filenames."""
import gzip
import io
import os
import re
import subprocess
import sys
import zipfile

EMAIL = re.compile(rb"[\w.+-]{1,64}@([\w.-]{1,253}\.[a-z]{2,})\b", re.I)
HOME = re.compile(rb"(?:/(?:Users|home)/(?!app/|runner/)[\w.-]+/|[A-Z]:[\\/]+Users[\\/]+[\w.-]+[\\/])", re.I)
PERSONAL = {b"gmail.com", b"outlook.com", b"hotmail.com", b"proton.me", b"yahoo.com", b"icloud.com"}
LIMIT = 128 * 1024 * 1024


def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def private(text, metadata=False):
    if HOME.search(text):
        return True
    if b"@" not in text:
        return False
    for domain in EMAIL.findall(text.lower().replace(b"noreply@anthropic.com", b"")):
        # A file extension can follow the address, as in name@domain.txt.
        if any((domain + b".").startswith(known + b".") for known in PERSONAL) or (metadata and domain not in {
            b"users.noreply.github.com", b"github.com", b"example.com", b"example.org", b"example.invalid"
        }):
            return True
    return False


def inspect(data, budget, depth=0):
    budget[0] -= len(data)
    if depth > 4 or budget[0] < 0:
        raise ValueError("archive limit")
    if private(data):
        return True
    if data.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                if entry.file_size > budget[0]:
                    raise ValueError("archive limit")
                if private(entry.filename.encode()) or inspect(archive.read(entry), budget, depth + 1):
                    return True
    elif data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            return inspect(stream.read(budget[0] + 1), budget, depth + 1)
    return False


def scan(revs):
    issues = 0
    for oid in git("rev-list", *revs).splitlines():
        raw = git("cat-file", "commit", oid)
        header, message = raw.split(b"\n\n", 1)
        for field in (b"author", b"committer"):
            line = next(x for x in header.splitlines() if x.startswith(field + b" "))
            email = line.rsplit(b"<", 1)[-1].split(b">", 1)[0].lower()
            if not (email.endswith(b"@users.noreply.github.com") or email == b"noreply@github.com"):
                print(oid[:10].decode(), field.decode(), "must use a GitHub no-reply address")
                issues += 1
        if private(message, metadata=True):
            print(oid[:10].decode(), "review commit message")
            issues += 1
        # The object list below names each file content only once and skips content from before the range.
        # Check every path a commit adds or changes, against each parent. A root commit lists all its files.
        paths = git("diff-tree", "--root", "-m", "-r", "-z", "--no-commit-id", "--name-only",
                    "--no-renames", "--diff-filter=d", oid)
        if any(private(path) for path in paths.split(b"\0")):
            print(oid[:10].decode(), "review path in commit")
            issues += 1
    objects = git("rev-list", "--objects", *revs)
    names = {}
    for row in objects.splitlines():
        oid, _, path = row.partition(b" ")
        names[oid] = path
        if private(path):
            print(oid[:10].decode(), "review path")
            issues += 1
    # Feed IDs only. Git paths may contain whitespace and arbitrary bytes.
    ids = b"".join(oid + b"\n" for oid in names)
    info = subprocess.check_output(["git", "cat-file", "--batch-check"], input=ids)
    for row in info.splitlines():
        oid, kind, size = row.split()
        if kind != b"blob":
            continue
        if int(size) > LIMIT:
            raise ValueError("blob limit")
        if inspect(git("cat-file", "blob", oid), [LIMIT]):
            print(oid[:10].decode(), "review file or archive content")
            issues += 1
    print("Privacy findings:", issues)
    return int(bool(issues))


if __name__ == "__main__":
    try:
        base = os.getenv("BASE_SHA", "")
        if base and not re.fullmatch("[0-9a-f]{40}", base):
            raise ValueError("invalid base")
        sys.exit(scan(["HEAD", "^" + base] if base and base != "0"*40 else ["--all"]))
    except Exception:
        sys.exit("Privacy scan incomplete. Check Git range and archive limits locally.")
