"""Проверка состава входных данных и контрольных сумм модулей участников."""
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    manifest = root / "scoring" / "checksums.sha256"
    files = {}
    problems = []
    for line in manifest.read_text("utf8").splitlines():
        expected, name = line.split("  ", 1)
        if name in files:
            problems.append(f"Повтор файла {name}")
        files[name] = expected
        path = root / name
        if not path.is_file():
            problems.append(f"Отсутствует {name}")
        else:
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() == expected:
                    continue
            # При добавлении .gitattributes поверх старого checkout файлы могут
            # оставаться в формате CRLF. Учитываем только эту разницу в тексте.
            if name.startswith(("task1/", "task2/")) and path.suffix.lower() != ".docx":
                from hashlib import sha256
                raw = path.read_bytes()
                lf = raw.replace(b"\r\n", b"\n")
                if b"\x00" not in raw and any(sha256(data).hexdigest() == expected
                        for data in (lf, lf.replace(b"\n", b"\r\n"))):
                    continue
            problems.append(f"Изменён {name}")
    if not files:
        problems.append("Пустая карта контрольных сумм")
    return len(files), problems


if __name__ == "__main__":
    count, errors = verify()
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Проверено файлов: {count}. Расхождений нет.")
