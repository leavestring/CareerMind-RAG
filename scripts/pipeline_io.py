import tempfile
from pathlib import Path


def write_output(path, lines):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                     delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.writelines(lines)
        except BaseException:
            file.close()
            temporary_path.unlink()
            raise
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
