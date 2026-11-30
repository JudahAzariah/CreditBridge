"""Every test runs in mock mode with TF-IDF and a throwaway data folder: no API key, no downloads."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CREDITBRIDGE_MOCK_LLM"] = "1"
os.environ["CREDITBRIDGE_EMBEDDER"] = "tfidf"
os.environ["CREDITBRIDGE_DATA_DIR"] = tempfile.mkdtemp(prefix="cb_test_")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def demo_schools():
    from creditbridge import catalog_ingest, index

    for fname, school, stype in [("demo_valley_college.txt", "Demo Valley College", "community_college"),
                                 ("demo_state_university.txt", "Demo State University", "uc")]:
        rep = catalog_ingest.ingest((FIX / fname).read_text(), school=school, school_type=stype)
        catalog_ingest.save(rep.courses, school)
        index.build(school)
    return "Demo Valley College", "Demo State University"
