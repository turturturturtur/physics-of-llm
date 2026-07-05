import os
import sys

old_prefix, new_prefix, root = sys.argv[1], sys.argv[2], sys.argv[3]
old_b, new_b = old_prefix.encode(), new_prefix.encode()

SKIP_EXT = (".pyc", ".pyo")

changed = 0
skipped_binary = 0
for dirpath, dirnames, filenames in os.walk(root):
    for fn in filenames:
        if fn.endswith(SKIP_EXT):
            continue
        p = os.path.join(dirpath, fn)
        if os.path.islink(p) or not os.path.isfile(p):
            continue
        try:
            with open(p, "rb") as f:
                data = f.read()
        except OSError:
            continue
        if old_b not in data:
            continue
        # ELF binaries / shared objects: string length changes would corrupt offsets, skip.
        if data[:4] == b"\x7fELF":
            skipped_binary += 1
            continue
        with open(p, "wb") as f:
            f.write(data.replace(old_b, new_b))
        changed += 1

print(f"[_fix_conda_env_path] rewrote {changed} files, skipped {skipped_binary} ELF binaries containing the old path")
