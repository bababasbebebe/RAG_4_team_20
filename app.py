"""Точка входа для python -m app."""
from task4.app import create_app, main
from task4.builder import Settings

__all__ = ["Settings", "create_app"]

if __name__ == "__main__":
    main()
