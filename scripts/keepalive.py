"""Penjaga lokal (cadangan) agar aplikasi Streamlit yang sudah di-deploy tidak tidur.

Contoh pemakaian:
    python scripts/keepalive.py --url https://nama-app.streamlit.app
    python scripts/keepalive.py --url https://nama-app.streamlit.app --interval 1800
    python scripts/keepalive.py --url https://nama-app.streamlit.app --once

Skrip ini hanya melakukan HTTP GET berkala ke endpoint health dan halaman utama. Jalankan di komputer
yang menyala (misalnya lewat Task Scheduler / cron) sebagai cadangan bila workflow GitHub Actions
(.github/workflows/keepalive.yml) tidak berjalan. Streamlit Community Cloud menidurkan aplikasi
setelah 12 jam tanpa kunjungan; interval bawaan 30 menit jauh di bawah batas itu.

URL juga bisa diberikan lewat variabel lingkungan STREAMLIT_APP_URL.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

USER_AGENT = "lentera-keepalive/1.0"
LOG = logging.getLogger("keepalive")


def ping(url: str, timeout: float = 45.0) -> bool:
    """Kembalikan True bila endpoint health dan halaman utama merespons HTTP 200."""
    base = url.rstrip("/")
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    ok = True
    for label, target in (("health", f"{base}/_stcore/health"), ("halaman", base)):
        req = urllib.request.Request(target, headers={"User-Agent": USER_AGENT})
        status = None
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = resp.status
                resp.read(1024)
        except urllib.error.HTTPError as exc:
            status = exc.code
        except Exception as exc:  # jaringan putus, DNS gagal, timeout, dan sebagainya
            LOG.warning("%s: %s gagal (%s)", datetime.now().isoformat(timespec="seconds"), label, exc)
            ok = False
            continue
        LOG.info("%s: %s -> HTTP %s", datetime.now().isoformat(timespec="seconds"), label, status)
        if status != 200:
            ok = False
    return ok


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ping berkala agar aplikasi Streamlit tidak tidur.")
    parser.add_argument("--url", default=os.environ.get("STREAMLIT_APP_URL"),
                        help="URL aplikasi Streamlit (atau set STREAMLIT_APP_URL).")
    parser.add_argument("--interval", type=int, default=1800,
                        help="Jeda antar ping dalam detik (bawaan 1800 = 30 menit).")
    parser.add_argument("--timeout", type=float, default=45.0, help="Batas waktu tiap permintaan (detik).")
    parser.add_argument("--once", action="store_true", help="Lakukan satu kali ping lalu keluar.")
    args = parser.parse_args(argv)

    if not args.url:
        parser.error("URL aplikasi belum diberikan. Pakai --url atau variabel lingkungan STREAMLIT_APP_URL.")
    if args.interval < 60:
        parser.error("--interval minimal 60 detik agar tidak membanjiri aplikasi.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.once:
        return 0 if ping(args.url, args.timeout) else 1

    LOG.info("Menjaga %s tetap bangun setiap %d detik. Tekan Ctrl+C untuk berhenti.", args.url, args.interval)
    try:
        while True:
            ping(args.url, args.timeout)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        LOG.info("Dihentikan oleh pengguna.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
