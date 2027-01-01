"""Keep the host awake while a campaign runs (run it on the host, not in Docker).

    python scripts/keep_awake.py                 # campaign of experiments/campaign.yaml
    python scripts/keep_awake.py --campaign tesis-v1

If the host sleeps, the Docker VM sleeps too and the running FL run is lost (the
campaign marks it invalid). This script asks the OS not to sleep while the campaign
program runs (results/<campaign>/runner.pid exists) and ends by itself after it.

It changes NO power setting: it is a temporary request that the OS drops when this
script ends (like a video player does). Only the Python standard library.
- Windows: SetThreadExecutionState. The screen stays on by default, because on laptops
  with Modern Standby the system can sleep when the screen turns off
  (check with `powercfg /a`). Closing the lid can still put the laptop to sleep.
- macOS: caffeinate. Linux: systemd-inhibit (if present; servers usually never sleep).
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK_S = 30                 # check the campaign every 30 s
START_WAIT_S = 600           # wait up to 10 min for the campaign to start
GONE_GRACE_S = 120           # runner.pid missing this long = campaign finished
LOG_SILENT_MAX_S = 3 * 3600  # campaign.log untouched this long = runner dead (stale pid)

# Windows SetThreadExecutionState flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [keep-awake] {msg}", flush=True)


def campaign_name(config: Path) -> str:
    m = re.search(r"^name:\s*['\"]?([\w.-]+)", config.read_text(encoding="utf-8"), re.MULTILINE)
    if not m:
        raise SystemExit(f"no encuentro 'name:' en {config}")
    return m.group(1)


class Awake:
    """Holds the 'do not sleep' request of the OS until release()."""

    def __init__(self, screen: bool):
        self.proc = None
        self.kind = "ninguno"
        if sys.platform == "win32":
            import ctypes
            self.kernel32 = ctypes.windll.kernel32
            self.flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | (ES_DISPLAY_REQUIRED if screen else 0)
            self.kind = "Windows SetThreadExecutionState" + (" (pantalla encendida)" if screen else "")
        elif sys.platform == "darwin" and shutil.which("caffeinate"):
            self.cmd = ["caffeinate", "-ims"] + (["-d"] if screen else [])
            self.kind = "caffeinate"
        elif shutil.which("systemd-inhibit"):
            self.cmd = ["systemd-inhibit", "--what=idle:sleep", "--who=fedsbc",
                        "--why=campaña de aprendizaje federado", "sleep", "infinity"]
            self.kind = "systemd-inhibit"

    def hold(self) -> None:
        if sys.platform == "win32":
            # Refresh every check: the request belongs to this thread
            if not self.kernel32.SetThreadExecutionState(self.flags):
                log("SetThreadExecutionState falló")
        elif self.kind != "ninguno" and self.proc is None:
            self.proc = subprocess.Popen(self.cmd)

    def release(self) -> None:
        if sys.platform == "win32":
            self.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        elif self.proc is not None:
            self.proc.terminate()
            self.proc = None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evita la suspensión del servidor mientras corre la campaña")
    p.add_argument("config", nargs="?", default="experiments/campaign.yaml")
    p.add_argument("--campaign", help="nombre de la campaña (por defecto, el 'name' del yaml)")
    p.add_argument("--screen-off-ok", action="store_true",
                   help="Windows: deja que la pantalla se apague (solo sin Modern Standby)")
    args = p.parse_args(argv)

    name = args.campaign or campaign_name(ROOT / args.config)
    folder = ROOT / "results" / name
    pid_file, log_file = folder / "runner.pid", folder / "campaign.log"
    awake = Awake(screen=not args.screen_off_ok)
    log(f"campaña '{name}' | método: {awake.kind} | Ctrl+C para terminar")
    if awake.kind == "ninguno":
        log("este sistema no ofrece cómo evitar la suspensión; no hace falta en un servidor")

    started = time.time()
    gone_since = None
    seen = False
    try:
        while True:
            if pid_file.exists():
                seen, gone_since = True, None
                silent = time.time() - log_file.stat().st_mtime if log_file.exists() else 0
                if silent > LOG_SILENT_MAX_S:
                    log(f"campaign.log sin cambios hace {silent / 3600:.1f} h: el programa de la "
                        f"campaña no parece estar vivo (runner.pid viejo); termino")
                    return 1
                awake.hold()
            else:
                if not seen and time.time() - started > START_WAIT_S:
                    log(f"no aparece {pid_file.relative_to(ROOT)}: ¿se lanzó la campaña? termino")
                    return 1
                if seen:
                    gone_since = gone_since or time.time()
                    if time.time() - gone_since > GONE_GRACE_S:
                        log("la campaña terminó; el sistema vuelve a su configuración de energía")
                        return 0
                if seen:
                    awake.hold()
            time.sleep(CHECK_S)
    except KeyboardInterrupt:
        log("interrumpido")
        return 0
    finally:
        awake.release()


if __name__ == "__main__":
    sys.exit(main())
