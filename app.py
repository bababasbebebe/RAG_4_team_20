"""Точка входа для команды python -m app."""

from task3.agent import Settings
from task4.app import create_app, main

__all__ = ["Settings", "create_app"]

if __name__ == "__main__":
    main()
