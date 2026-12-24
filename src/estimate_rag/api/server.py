"""Uruchamia lokalny serwer API (Uvicorn)."""

import argparse

import uvicorn


def main(argv: list[str] | None = None) -> None:
    """Startuje serwer; domyślnie tylko na własnym komputerze (127.0.0.1)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="adres (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (8000)")
    args = parser.parse_args(argv)
    uvicorn.run(
        "estimate_rag.api.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
