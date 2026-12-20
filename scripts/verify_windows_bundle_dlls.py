"""Check normal and delay-load imports of staged x64 Windows binaries offline."""
import argparse
import mmap
import os
from pathlib import Path
import re
import struct
import sys

# Never consult the runner's PATH, registry or System32 contents.
SYSTEM = set("""
advapi32.dll bcrypt.dll crypt32.dll kernel32.dll kernelbase.dll ntdll.dll
ole32.dll oleaut32.dll psapi.dll rpcrt4.dll shell32.dll shlwapi.dll
user32.dll version.dll winmm.dll ws2_32.dll ucrtbase.dll msvcrt.dll
msvcp140.dll msvcp140_1.dll msvcp140_2.dll msvcp140_atomic_wait.dll
msvcp140_codecvt_ids.dll vcruntime140.dll vcruntime140_1.dll vcomp140.dll
""".split())
# Exact Windows API-set contracts observed in the release and CUDA 12.8 CRT.
for family, names in {
    "crt": "convert environment filesystem heap locale math runtime stdio string time utility",
    "core": ("console debug errorhandling file handle heap interlocked processenvironment "
             "processthreads profile rtlsupport string synch sysinfo"),
    "security": "systemfunctions",
}.items():
    SYSTEM.update(f"api-ms-win-{family}-{name}-l1-1-0.dll" for name in names.split())
SYSTEM.update({"api-ms-win-core-libraryloader-l1-2-0.dll", "api-ms-win-core-localization-l1-2-0.dll",
               "api-ms-win-core-processthreads-l1-1-1.dll"})
DRIVERS = {"cuda": "nvcuda.dll", "vulkan": "vulkan-1.dll"}


def imports(data):
    """Read a PE image without loading or executing it."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def read(fmt, offset):
        return struct.unpack_from("<" + fmt, data, offset)

    require(data[:2] == b"MZ", "missing MZ")
    pe, = read("I", 60)
    signature, machine, count, size = read("4sHH12xH", pe)
    require(pe >= 64 and signature == b"PE\0\0", "invalid PE signature")
    opt = pe + 24
    magic, = read("H", opt)
    require(machine == 0x8664 and magic == 0x20B, "expected x64 PE32+")
    directory = 112
    require(size >= directory, "short optional header")
    image_size, headers = read("II", opt + 56)
    dirs, = read("I", opt + directory - 4)
    require(2 <= dirs <= 16 and directory + dirs * 8 <= size, "invalid directory count")
    require(0 < count <= 96 and opt + size + count * 40 <= headers <= len(data),
            "invalid section table")
    regions = [(0, headers, 0)]
    previous_end = headers
    for i in range(count):
        virtual, rva, length, raw = read("IIII", opt + size + i * 40 + 8)
        require(rva >= previous_end and rva + max(length, virtual) <= image_size,
                "invalid section RVA")
        require(not length or headers <= raw <= len(data) - length, "invalid raw section")
        previous_end = rva + max(length, virtual)
        regions.append((rva, rva + length, raw))

    def locate(rva, length):
        for start, end, raw in regions:
            if start <= rva and rva + length <= end:
                return raw + rva - start, raw + end - start
        raise ValueError(f"unmapped RVA {rva:#x}")

    names = set()
    for index, width in ((1, 20), (13, 32)):
        if index >= dirs:
            continue
        rva, length = read("II", opt + directory + 8 * index)
        if not rva and not length:
            continue
        require(rva and length >= width, "invalid import directory")
        first, _ = locate(rva, length)
        for pos in range(first, first + length - width + 1, width):
            fields = read(f"{width // 4}I", pos)
            if not any(fields):
                break
            if index == 13:
                require(fields[0] == 1, "unsupported delay descriptor")
                name = fields[1]
            else:
                name = fields[3]
            require(name, "null import name")
            offset, end = locate(name, 1)
            nul = data.find(b"\0", offset, min(end, offset + 261))
            require(nul > offset, "unterminated or empty import name")
            dll = data[offset:nul].decode("ascii").lower()
            require(re.fullmatch(r"[a-z0-9_+.-]+\.dll", dll), f"invalid DLL name {dll!r}")
            names.add(dll)
        else:
            raise ValueError("unterminated import table")
    return names


def scan(root, backend):
    def fail(error):
        raise error

    errors = []
    checked = 0
    allowed = SYSTEM | {DRIVERS[backend]}
    for directory, subdirs, files in os.walk(root, onerror=fail):
        parent = Path(directory)
        for name in subdirs + files:
            path = parent / name
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                raise ValueError(f"unexpected link: {path}")
        shipped = {f.lower() for f in files if f.lower().endswith(".dll")}
        for name in sorted(files):
            if not name.lower().endswith((".exe", ".dll")):
                continue
            path = parent / name
            try:
                with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    deps = imports(data)
                forbidden = {dll for dll in deps if dll.startswith(("libssl", "libcrypto"))}
                if forbidden:
                    errors.append(f"{path}: forbidden {', '.join(sorted(forbidden))} (use -DLLAMA_OPENSSL=OFF)")
                missing = deps - forbidden - shipped - allowed
                if missing:
                    errors.append(f"{path}: missing {', '.join(sorted(missing))}")
                checked += 1
            except (ValueError, OSError, struct.error) as exc:
                errors.append(f"{path}: {exc}")
    if not checked:
        errors.append(f"{root}: no valid Windows binaries")
    if errors:
        raise ValueError("\n".join(errors))
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--backend", choices=DRIVERS, default="cuda")
    args = parser.parse_args()
    try:
        print(f"Verified imports of {scan(args.root, args.backend)} Windows binaries")
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
