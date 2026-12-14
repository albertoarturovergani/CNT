"""Small independent integrity and portability checks for the Colab helper.

Artificial reference files exercise packaging, not scientific simulation.
Everything is isolated in a temporary directory; no large pilot is copied.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cnt_colab

MODULES = Path('notebooks/intro/utils/va2005')
REFERENCE = MODULES / 'reference_results/stdp_pathway_learning'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class ReferenceArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cnt_colab_validation_')
        self.base = Path(self.temp.name)
        self.root = self.base / 'runtime'
        self.root.mkdir()
        self.core = b'# unchanged core fixture\n'
        self.engine = b'# unchanged STDP fixture\n'
        write(self.root / MODULES / 'va2005_core.py', self.core)
        write(self.root / MODULES / 'va2005_stdp.py', self.engine)
        self.data = b'artificial numerical archive fixture'
        self.manifest = {'core_sha256': sha(self.core),
                         'engine_sha256': sha(self.engine),
                         'files': {'one_fake.npz': sha(self.data)}}
        self.members = {
            (REFERENCE / 'one_fake.npz').as_posix(): self.data,
            (REFERENCE / 'experiment_manifest.json').as_posix():
                json.dumps(self.manifest).encode('utf-8'),
        }

    def tearDown(self):
        self.temp.cleanup()

    def archive(self, members=None, name='reference.zip', symlink=None):
        path = self.base / name
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for member, data in (self.members if members is None else members).items():
                z.writestr(member, data)
            if symlink is not None:
                info = zipfile.ZipInfo(symlink)
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(info, '../../outside.txt')
        return path

    def install(self, path, digest=None):
        return cnt_colab.install_reference_archive(
            path, self.root, sha(path.read_bytes()) if digest is None else digest)

    def test_correct_archive_installs_verifies_and_reinstalls_identically(self):
        path = self.archive()
        self.install(path)
        cnt_colab.verify_reference(self.root)
        before = {p.relative_to(self.root).as_posix(): p.read_bytes()
                  for p in self.root.rglob('*') if p.is_file()}
        self.install(path)
        after = {p.relative_to(self.root).as_posix(): p.read_bytes()
                 for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual((self.root / REFERENCE / 'one_fake.npz').read_bytes(), self.data)

    def test_wrong_archive_checksum_is_rejected_before_extraction(self):
        path = self.archive()
        with self.assertRaises((ValueError, RuntimeError)):
            self.install(path, '0' * 64)
        self.assertFalse((self.root / REFERENCE).exists())

    def test_path_traversal_and_absolute_members_are_rejected(self):
        outside = self.base / 'outside.txt'
        for bad_name in ('../outside.txt', '..\\outside.txt', outside.as_posix()):
            with self.subTest(member=bad_name):
                members = dict(self.members)
                members[bad_name] = b'must not be extracted'
                path = self.archive(members)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.install(path)
                self.assertFalse(outside.exists())

    def test_symlink_member_is_rejected(self):
        path = self.archive(symlink=(REFERENCE / 'evil_link').as_posix())
        with self.assertRaises((ValueError, RuntimeError)):
            self.install(path)
        self.assertFalse((self.root / REFERENCE / 'evil_link').exists())

    def test_existing_different_file_is_never_overwritten(self):
        old = b'local data that must be preserved'
        target = self.root / REFERENCE / 'one_fake.npz'
        write(target, old)
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            self.install(self.archive())
        self.assertEqual(target.read_bytes(), old)

    def test_reference_verification_detects_modified_data_and_module(self):
        self.install(self.archive())
        target = self.root / REFERENCE / 'one_fake.npz'
        write(target, b'corrupted numerical data')
        with self.assertRaises((ValueError, RuntimeError)):
            cnt_colab.verify_reference(self.root)
        write(target, self.data)
        write(self.root / MODULES / 'va2005_core.py', b'# different source\n')
        with self.assertRaises((ValueError, RuntimeError)):
            cnt_colab.verify_reference(self.root)


class ResultExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cnt_colab_export_validation_')
        self.base = Path(self.temp.name)
        self.root = self.base / 'runtime'
        self.lesson = 'vogels_abbott_2005'
        self.outputs = self.root / 'notebooks/outputs' / self.lesson
        self.fixtures = {
            'figure.png': b'figure bytes', 'figure.svg': b'<svg/>',
            'summary.json': b'{}', 'table.csv': b'a,b\n1,2\n',
            'raw.npz': b'numerical archive', 'raw.npy': b'numerical array',
            'cache/trial.pkl': b'pickle must not export',
            'trial.pkl': b'pickle outside cache must not export',
        }
        for name, data in self.fixtures.items():
            write(self.outputs / name, data)
        write(self.root / MODULES / 'va2005_core.py', b'private runtime source')
        write(self.root / 'notebooks/outputs/another_lesson/other.csv', b'not this lesson')

    def tearDown(self):
        self.temp.cleanup()

    def export_names(self, include_arrays):
        destination = self.base / ('full.zip' if include_arrays else 'figures.zip')
        cnt_colab.export_results(self.root, self.lesson, destination,
                                 include_arrays=include_arrays)
        with zipfile.ZipFile(destination) as archive:
            return archive.namelist()

    def test_default_export_contains_results_but_no_arrays_runtime_or_pickle(self):
        names = self.export_names(False)
        leaves = {Path(name).name for name in names}
        self.assertTrue({'figure.png', 'figure.svg', 'summary.json', 'table.csv'} <= leaves)
        self.assertTrue({'raw.npz', 'raw.npy', 'trial.pkl', 'va2005_core.py', 'other.csv'}.isdisjoint(leaves))
        self.assertFalse(any('cache/' in name.replace('\\', '/') for name in names))
        self.assertTrue(all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in names))

    def test_arrays_require_explicit_inclusion_and_pickle_stays_excluded(self):
        names = self.export_names(True)
        leaves = {Path(name).name for name in names}
        self.assertIn('raw.npz', leaves)
        self.assertTrue({'raw.npy', 'trial.pkl', 'va2005_core.py', 'other.csv'}.isdisjoint(leaves))


if __name__ == '__main__':
    unittest.main(verbosity=2)
