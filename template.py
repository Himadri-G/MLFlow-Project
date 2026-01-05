from pathlib import Path  # Path utilities.

STRUCTURE = [  # Minimal folder structure creator.
    "config",
    "logs",
    "src/components",
    "src/config",
    "src/entity",
    "src/pipeline",
]

INIT_FILES = [  # __init__.py files to make packages importable.
    "src/__init__.py",
    "src/components/__init__.py",
    "src/config/__init__.py",
    "src/entity/__init__.py",
    "src/pipeline/__init__.py",
]

def main() -> None:
    for p in STRUCTURE:  # Create each folder.
        Path(p).mkdir(parents=True, exist_ok=True)  # Ensure it exists.

    for f in INIT_FILES:  # Create each init file if missing.
        path = Path(f)  # Convert to Path.
        path.parent.mkdir(parents=True, exist_ok=True)  # Ensure parent exists.
        path.touch(exist_ok=True)  # Create empty file if absent.

    Path("logs/.gitkeep").parent.mkdir(parents=True, exist_ok=True)  # Ensure logs exists.
    Path("logs/.gitkeep").touch(exist_ok=True)  # Keep logs/ in git.

if __name__ == "__main__":
    main()
