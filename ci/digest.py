"""Prints the digest that the signature of each unsigned app file is made over (APK Signature Scheme v2), so the signing
can happen on the laptop, where the key stays, without the large files having to travel there first. A wrong digest only
gives a signature that apksigner refuses.

    python digest.py <aligned, unsigned .apk> ...
"""
import hashlib
import struct
import sys
from pathlib import Path


def digest(apk):
    end = apk.rfind(b"PK\x05\x06")
    size, start = struct.unpack_from("<II", apk, end + 12)
    if end < 0 or start + size != end:
        raise SystemExit("this is not a whole, unsigned .apk")
    pieces = []
    for section in (apk[:start], apk[start:end], apk[end:]):
        for at in range(0, len(section), 1 << 20):
            piece = section[at : at + (1 << 20)]
            pieces.append(hashlib.sha256(b"\xa5" + struct.pack("<I", len(piece)) + piece).digest())
    return hashlib.sha256(b"\x5a" + struct.pack("<I", len(pieces)) + b"".join(pieces)).hexdigest()


for name in sys.argv[1:]:
    data = Path(name).read_bytes()
    print(f"digest {Path(name).name} {digest(data)} {len(data)} {hashlib.sha256(data).hexdigest()}")
