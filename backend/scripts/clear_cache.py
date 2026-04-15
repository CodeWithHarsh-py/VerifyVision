"""Delete OCR/result cache JSON files (same as POST /api/verify/cache/clear)."""
import sys
from pathlib import Path

# Run from repo root: python backend/scripts/clear_cache.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.result_cache import clear_all_cache  # noqa: E402

if __name__ == "__main__":
    n = clear_all_cache()
    print(f"Cleared {n} cache file(s).")
