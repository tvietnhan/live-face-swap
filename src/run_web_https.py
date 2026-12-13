"""Generate self-signed LAN SSL certificate and launch Web UI over HTTPS."""

from __future__ import annotations

import datetime
import ipaddress
import socket
import sys
from pathlib import Path
from typing import List

import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
CERTS_DIR = ROOT_DIR / "certs"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def get_lan_ips() -> List[str]:
    ips = {"127.0.0.1"}
    try:
        # Primary outbound interface IP
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("169.254."):
                ips.add(ip)
    except Exception:
        pass
    return sorted(ips)


def ensure_self_signed_cert(ips: List[str]) -> tuple[Path, Path]:
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERTS_DIR / "cert.pem"
    key_path = CERTS_DIR / "key.pem"

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "Live Face Swap Local"),
        ]
    )

    san_entries: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for ip in ips:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(ip)))

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert_path, key_path


def main() -> None:
    ips = get_lan_ips()
    cert_path, key_path = ensure_self_signed_cert(ips)

    print("\n============================================================")
    print("  LIVE FACE SWAP WEB (HTTPS - Ho tro Camera Dien Thoai)")
    print("============================================================")
    print("  Tren may tinh : https://127.0.0.1:8000")
    for ip in ips:
        if ip != "127.0.0.1":
            print(f"  Tren dien thoai (cung Wi-Fi): https://{ip}:8000")
    print("  Luu y: Tren dien thoai bam 'Advanced' -> 'Proceed' 1 lan.")
    print("============================================================\n")

    uvicorn.run(
        "src.web_server:app",
        host="0.0.0.0",
        port=8000,
        ssl_keyfile=str(key_path),
        ssl_certfile=str(cert_path),
    )


if __name__ == "__main__":
    main()
