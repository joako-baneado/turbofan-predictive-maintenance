"""Root Launcher for Streamlit Dashboard.

Allows running either:
    streamlit run streamlit_app.py
or
    streamlit run app/app.py
from the project root directory.
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Heal sys.modules['app'] if a hot-reload shadowed the package with app/app.py
if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    del sys.modules["app"]

from app.app import main

if __name__ == "__main__":
    main()
