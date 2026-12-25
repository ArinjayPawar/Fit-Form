"""FitForm launcher — starts the integrated Python FastAPI backend & web UI."""

import uvicorn


def main() -> None:
    print("\n============================================================")
    print("  FITFORM :: Dual-View Anthropometry & Fitness Assessment")
    print("  Web Interface : http://127.0.0.1:8000")
    print("  API Docs      : http://127.0.0.1:8000/docs")
    print("============================================================\n")
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
