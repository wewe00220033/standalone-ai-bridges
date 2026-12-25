import sys
from pathlib import Path

GATEWAY_DIR = Path(__file__).resolve().parent
REPO_ROOT = GATEWAY_DIR.parent
for _p in (str(REPO_ROOT), str(GATEWAY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import proxywhirl_gateway  # noqa: E402

if __name__ == "__main__":
    proxywhirl_gateway.main(sys.argv[1:])
