"""Open the interactive lab in your web browser. No GPU needed.

Run:  python3 main.py
"""

import webbrowser
from pathlib import Path


def main() -> None:
    page = Path(__file__).resolve().parent / "index.html"
    print(f"Opening {page}")
    if not webbrowser.open(page.as_uri()):
        print("Couldn't open a browser. Open that file yourself to start.")


if __name__ == "__main__":
    main()
