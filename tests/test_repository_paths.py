"""Check relocated resources without running simulations or requiring their backends."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cnt_paths

EXCLUDED = {'.git', '.venv', 'venv', '__pycache__', '.ipynb_checkpoints', 'outputs'}


def source_files(suffix):
    return sorted(path for path in ROOT.rglob('*' + suffix)
                  if not any(part in EXCLUDED for part in path.relative_to(ROOT).parts))


def local_destinations(markdown):
    # Code samples may show filenames for outputs that are not created yet.
    markdown = re.sub(r'^\s*(```|~~~).*?^\s*\1\s*$', '', markdown,
                      flags=re.MULTILINE | re.DOTALL)
    inline = re.findall(r'\]\((<[^>]+>|[^)\n]+)\)', markdown)
    definitions = re.findall(r'^\s*\[[^\]]+\]:\s*(<[^>]+>|\S+)', markdown, flags=re.MULTILINE)
    html = re.findall(r'(?:src|href)=[\"\']([^\"\']+)[\"\']', markdown, flags=re.IGNORECASE)
    for raw in inline + definitions + html:
        value = raw.strip()
        if value.startswith('<'):
            value = value[1:value.index('>')]
        else:
            # Optional Markdown link titles follow a quoted space separator.
            value = re.split(r'\s+[\"\']', value, maxsplit=1)[0]
        parsed = urlsplit(value)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        yield unquote(parsed.path)


@contextmanager
def working_directory(directory):
    import os
    previous = Path.cwd()
    previous_path = sys.path.copy()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(previous)
        sys.path[:] = previous_path


class RepositoryPaths(unittest.TestCase):
    def test_root_discovery_from_every_notebook_folder(self):
        folders = {ROOT, *(p.parent for p in source_files('.ipynb'))}
        for folder in folders:
            with self.subTest(folder=folder.relative_to(ROOT)):
                self.assertEqual(cnt_paths.find_repo_root(folder), ROOT)
        self.assertEqual(cnt_paths.find_repo_root(__file__), ROOT)
        with tempfile.TemporaryDirectory() as unrelated:
            with self.assertRaises(FileNotFoundError):
                cnt_paths.find_repo_root(unrelated)

    def test_shared_locations_exist(self):
        for directory in (cnt_paths.NOTEBOOKS_DIR, cnt_paths.INTRO_DIR,
                          cnt_paths.INTRO_UTILS_DIR, cnt_paths.NUMERICAL_DIR,
                          cnt_paths.EXTRA_DIR):
            with self.subTest(directory=directory):
                self.assertTrue(directory.is_dir())
        self.assertTrue((cnt_paths.INTRO_UTILS_DIR / 'python_utils.py').is_file())
        self.assertTrue((cnt_paths.INTRO_UTILS_DIR / 'VA' / 'VAbenchmarks.py').is_file())

    def test_output_names_preserve_the_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(
                cnt_paths, 'OUTPUTS_DIR', Path(temporary) / 'outputs'):
            prefix = cnt_paths.output_prefix('cell:model', 'IF/cond\\exp?')
            self.assertEqual(prefix.parent, cnt_paths.OUTPUTS_DIR)
            self.assertTrue(prefix.parent.is_dir())
            self.assertNotRegex(prefix.name, r'[<>:"/\\|?*]')
            self.assertNotEqual(cnt_paths.output_prefix('CON').name.upper(), 'CON')
            self.assertEqual(cnt_paths.output_dir('example', 'figures').parent.name, 'example')
            with self.assertRaises(ValueError):
                cnt_paths.output_dir('..', 'outside')

    def test_local_markdown_and_notebook_links(self):
        sources = [(p, p.read_text(encoding='utf-8-sig')) for p in source_files('.md')]
        for notebook in source_files('.ipynb'):
            document = json.loads(notebook.read_text(encoding='utf-8-sig'))
            for cell in document['cells']:
                if cell['cell_type'] == 'markdown':
                    sources.append((notebook, ''.join(cell['source'])))
        broken = []
        for source, markdown in sources:
            for relative in local_destinations(markdown):
                destination = source.parent / relative
                if not destination.exists():
                    broken.append(f'{source.relative_to(ROOT)} -> {relative}')
        self.assertEqual(broken, [], '\n'.join(broken))

    def test_notebook_path_setup_from_root_and_notebook_folder(self):
        setups = 0
        for notebook in source_files('.ipynb'):
            document = json.loads(notebook.read_text(encoding='utf-8-sig'))
            for cell in document['cells']:
                if 'cnt-path-setup' not in cell.get('metadata', {}).get('tags', []):
                    continue
                setups += 1
                source = ''.join(cell['source'])
                for directory in {ROOT, notebook.parent}:
                    with self.subTest(notebook=notebook.relative_to(ROOT), cwd=directory):
                        with working_directory(directory), redirect_stdout(StringIO()):
                            namespace = {'__name__': '__path_validation__'}
                            exec(compile(source, str(notebook), 'exec'), namespace)
                        self.assertEqual(Path(namespace['REPO_ROOT']), ROOT)
        self.assertGreater(setups, 0, 'No tagged notebook path setups were checked.')


if __name__ == '__main__':
    unittest.main()
