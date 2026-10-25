"""Выполнить notebook текущим Python и экспортировать HTML, сохраняя ошибки для диагностики."""
import os
from pathlib import Path
import subprocess
import sys
import asyncio
import argparse

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter


def export_html(nb, root):
    # При --system-site-packages шаблоны nbconvert могут лежать в базовом Python.
    paths = [str(Path(sys.prefix) / 'share' / 'jupyter'),
             str(Path(sys.base_prefix) / 'share' / 'jupyter')]
    paths.extend(p for p in os.environ.get('JUPYTER_PATH', '').split(os.pathsep) if p)
    os.environ['JUPYTER_PATH'] = os.pathsep.join(dict.fromkeys(paths))
    html, _ = HTMLExporter().from_notebook_node(nb)
    html = '\n'.join(line.rstrip() for line in html.splitlines()) + '\n'
    (root / 'experiments.html').write_text(html, encoding='utf-8')


def execute():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    prefix = root / ".venv" if (root / ".venv").exists() else Path(sys.prefix)
    subprocess.run([sys.executable, "-m", "ipykernel", "install", "--prefix", str(prefix),
                    "--name", "steam-recsys", "--display-name", "Python (Steam)"], check=True)
    os.environ["JUPYTER_PATH"] = str(prefix / "share" / "jupyter") + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    from build_notebook import build
    build()
    path = root / "experiments.ipynb"
    nb = nbformat.read(path, as_version=4)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    def after_cell(cell, cell_index, **kwargs):
        nbformat.write(nb, path)
        print(f"Выполнена ячейка {cell_index + 1}/{len(nb.cells)}", flush=True)
    client = NotebookClient(nb, timeout=14400, kernel_name="steam-recsys",
                            resources={"metadata": {"path": str(root)}}, on_cell_executed=after_cell)
    try:
        client.execute()
    finally:
        nbformat.write(nb, path)
    export_html(nb, root)
    print("Готовы experiments.ipynb и experiments.html", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export-only', action='store_true', help='Экспорт уже выполненного notebook без переобучения')
    args = parser.parse_args()
    if args.export_only:
        root = Path(__file__).resolve().parent
        export_html(nbformat.read(root / 'experiments.ipynb', as_version=4), root)
        print('Готов experiments.html', flush=True)
    else:
        execute()
