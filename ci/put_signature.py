"""Puts a signature made on the laptop into the unsigned app file it was made for: the file is too large to keep here,
its signature is not. The signing key never leaves the laptop.

    python put_signature.py <aligned, unsigned .apk> <signature block, base64> <signed .apk to write>

The same layout as tools/sign_apk.py writes (APK Signature Scheme v2): the packed files, the signature, their
directory, and the closing note with the new place of the directory. apksigner checks the result afterwards.
"""
import base64
import hashlib
import struct
import sys
from pathlib import Path

apk, block = Path(sys.argv[1]).read_bytes(), base64.b64decode(Path(sys.argv[2]).read_text())
at = apk.rfind(b"PK\x05\x06")
size, start = struct.unpack_from("<II", apk, at + 12)
if at < 0 or start + size != at:
    raise SystemExit("this is not a whole, unsigned .apk")
end = apk[at:]
signed = apk[:start] + block + apk[start:at] + end[:16] + struct.pack("<I", start + len(block)) + end[20:]
Path(sys.argv[3]).write_bytes(signed)
print(f"{sys.argv[3]}: {len(signed)} bytes, sha256 {hashlib.sha256(signed).hexdigest()}")
