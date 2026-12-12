import os
import zipfile
from pathlib import Path

def create_colab_archive():
    root_dir = Path(__file__).resolve().parent
    ml_dir = root_dir / 'ml'
    zip_path = root_dir / 'ml_colab.zip'

    print("=" * 60)
    print("Preparing clean 'ml_colab.zip' archive for Google Colab...")
    print("=" * 60)

    if not ml_dir.exists():
        print(f"Error: Directory '{ml_dir}' not found.")
        return

    excluded_extensions = {'.pyc', '.git', '.DS_Store'}
    excluded_dirs = {'__pycache__', '.pytest_cache'}

    total_files = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
        for file_path in ml_dir.rglob('*'):
            if file_path.is_file():
                # Skip cache and temporary files
                if any(part in excluded_dirs for part in file_path.parts):
                    continue
                if file_path.suffix in excluded_extensions:
                    continue

                rel_path = file_path.relative_to(root_dir)
                zipf.write(file_path, arcname=str(rel_path))
                total_files += 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nSuccessfully created '{zip_path.name}'!")
    print(f"  * Total Files Archived: {total_files}")
    print(f"  * Archive File Size:    {size_mb:.2f} MB")
    print(f"  * Destination Path:     {zip_path}")
    print("\nNext step: Upload this file into the Google Colab notebook.")
    print("=" * 60)

if __name__ == '__main__':
    create_colab_archive()
