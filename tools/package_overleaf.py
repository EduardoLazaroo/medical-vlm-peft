"""
Utility to package the LaTeX proposal into a clean zip file ready for Overleaf upload.
"""

import os
import zipfile


def package_overleaf():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    overleaf_dir = os.path.join(project_root, "proposta_overleaf")
    zip_path = os.path.join(project_root, "proposta_overleaf.zip")

    if not os.path.exists(overleaf_dir):
        print(f"Directory {overleaf_dir} does not exist.")
        return

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(overleaf_dir):
            for file in files:
                abs_file_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_file_path, overleaf_dir)
                zipf.write(abs_file_path, rel_path)
                print(f"Added to zip: {rel_path}")

    print(f"\n[OK] Pacote Overleaf gerado com sucesso em: {zip_path}")
    print(f"Tamanho do arquivo: {os.path.getsize(zip_path) / 1024:.2f} KB")


if __name__ == "__main__":
    package_overleaf()

