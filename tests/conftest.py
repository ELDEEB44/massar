import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MASAAR_EMBEDDINGS", "local")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def toolkit():
    from masaar.engine.toolkit import load_toolkit

    return load_toolkit()
