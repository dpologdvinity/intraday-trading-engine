"""Run cross-sectional ranking (wave 2 method B); thin wrapper of `hft.ml.rank_train`.

.venv/bin/python scripts/rank_train.py --root data/ml --universe ml --out artifacts/wave2/rank
.venv/bin/python scripts/rank_train.py --out artifacts/wave2/rank --summarize --expected 8
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hft.ml.rank_train import main

if __name__ == "__main__":
    sys.exit(main())
