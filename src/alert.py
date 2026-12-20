

import sys


def beep() -> None:
    try:
        if sys.platform == "darwin":
            import os
            os.system("afplay /System/Library/Sounds/Ping.aiff")
        elif sys.platform.startswith("win"):
            import winsound
            winsound.Beep(880, 300)
        else:
            print("\a", end="", flush=True)
    except Exception:
        print("\a", end="", flush=True)
