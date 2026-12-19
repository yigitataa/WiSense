"""Bundle reproducible source and a ready-to-run release without local environments."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

source = ["README.md", "requirements.txt", "start.command", ".gitignore", "backend", "ml",
          "notebooks", "scripts", "tests", "docs", "frontend/src", "frontend/package.json",
          "frontend/package-lock.json", "frontend/tsconfig.json", "frontend/vite.config.ts",
          "frontend/index.html"]


def bundle(name, paths):
    with ZipFile(name, "w", ZIP_DEFLATED) as archive:
        for name_in in paths:
            root = Path(name_in)
            if not root.exists():
                raise FileNotFoundError(root)
            for p in ([root] if root.is_file() else sorted(root.rglob("*"))):
                if p.is_file() and "__pycache__" not in p.parts and p.name not in (".DS_Store", ".gitkeep"):
                    archive.write(p, Path("wisense") / p)
    with ZipFile(name) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt release")
        print(name, len(archive.namelist()), Path(name).stat().st_size)


if __name__ == "__main__":
    bundle("WiSense_source.zip", source + ["artifacts/figures", "artifacts/metrics"])
    bundle("WiSense_final.zip", source + ["artifacts", "frontend/dist"])
