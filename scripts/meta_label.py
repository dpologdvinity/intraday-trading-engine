"""Run meta-labelled momentum (wave 2 method A); thin wrapper of `hft.ml.meta_label`.

.venv/bin/python scripts/meta_label.py --root data/ml --universe ml --out artifacts/wave2/meta
.venv/bin/python scripts/meta_label.py --out artifacts/wave2/meta --summarize --expected 6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hft.ml.meta_label import main

if __name__ == "__main__":
    sys.exit(main())
