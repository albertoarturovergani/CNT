"""Build portable Colab copies and their optional STDP reference archive.

Run from the course checkout, or pass --repo-root and --output-root to stage
the files elsewhere. The original course notebooks and model sources are read
without modification.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import textwrap
from urllib.parse import unquote
import zipfile

import nbformat
from cnt_colab import build_reference_archive, file_sha256


NOTEBOOK_DIR = Path('notebooks/intro/Balance Network Theory')
MODULE_DIR = Path('notebooks/intro/utils/va2005')


def markdown(text, cell_id):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip(), id=cell_id)


def code(text, cell_id, form=False):
    cell=nbformat.v4.new_code_cell(textwrap.dedent(text).strip(), id=cell_id)
    if form:
        cell.metadata.update(cellView='form', jupyter={'source_hidden': True})
    return cell


def _support_payload(repo):
    files={
        'README.md': b'# CNT Colab support snapshot\n\nEmbedded runtime files for the two CNT Colab lessons.\n',
        'dashboard/.keep': b'',
        'notebooks/intro/Balance Network Theory/.keep': b'',
        'cnt_paths.py': (repo/'cnt_paths.py').read_bytes(),
        (MODULE_DIR/'cnt_colab.py').as_posix(): Path(__file__).with_name('cnt_colab.py').read_bytes(),
    }
    if (repo/'LICENSE').is_file():
        files['LICENSE']=(repo/'LICENSE').read_bytes()
    for path in sorted((repo/MODULE_DIR).glob('va2005_*.py')):
        files[path.relative_to(repo).as_posix()]=path.read_bytes()
    for name in ['validate_stdp.py','validate_conductance_balance.py']:
        files[(MODULE_DIR/name).as_posix()]=(repo/MODULE_DIR/name).read_bytes()
    # The 441-point Figure 1 map is small. Its exact bytes and source hashes
    # remain unchanged; the large STDP pilot is supplied separately.
    for path in sorted((repo/MODULE_DIR/'reference_results').iterdir()):
        if path.is_file() and (path.suffix=='.json' or path.name=='figure1_scan.npz'):
            files[path.relative_to(repo).as_posix()]=path.read_bytes()
    for name in ['vogels-abbott-2005.md','stdp-pathway-learning.md']:
        files['docs/'+name]=(repo/'docs'/name).read_bytes()
    manifest={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    files['cnt_support_manifest.json']=json.dumps(manifest,sort_keys=True,indent=2).encode()
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644 << 16
            archive.writestr(info,data)
    raw=buffer.getvalue()
    return raw,manifest


DEPENDENCIES = '''
    #@title 1. Install the notebook dependencies
    import importlib.util
    import importlib.metadata
    import os
    import subprocess
    import sys

    try:
        IN_COLAB = importlib.util.find_spec('google.colab') is not None
    except ModuleNotFoundError:
        IN_COLAB = False
    if sys.version_info < (3, 12):
        raise RuntimeError('This snapshot uses Brian2 2.10.1 and needs Python 3.12 or newer.')
    REQUIREMENTS = ['brian2==2.10.1', 'numpy>=2.0,<3', 'scipy>=1.13,<2',
                    'matplotlib>=3.8,<4', 'nbformat>=5.10,<6']
    loaded_versions = {
        name: getattr(sys.modules[name], '__version__', None)
        for name in ('numpy', 'scipy', 'matplotlib', 'brian2') if name in sys.modules
    }
    if IN_COLAB:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *REQUIREMENTS])
        changed = [name for name, old in loaded_versions.items()
                   if old is not None and old != importlib.metadata.version(name)]
        if changed:
            raise RuntimeError('Restart the session, then run from the top: already-loaded packages changed: '
                               + ', '.join(changed))
    else:
        from packaging.requirements import Requirement
        for spec in REQUIREMENTS:
            requirement = Requirement(spec)
            if importlib.metadata.version(requirement.name) not in requirement.specifier:
                raise RuntimeError('Install the notebook requirements in this local environment: ' + spec)
    print('Runtime:', 'Google Colab' if IN_COLAB else 'local Jupyter', sys.version.split()[0])
    print({name: importlib.metadata.version(name) for name in ('brian2','numpy','scipy','matplotlib')})
'''


def _bootstrap(raw):
    digest=hashlib.sha256(raw).hexdigest()
    encoded=base64.b64encode(raw).decode('ascii')
    return f'''#@title 2. Unpack the embedded course support
from pathlib import Path, PurePosixPath
import base64, hashlib, io, json, os, stat, sys, zipfile

SUPPORT_SHA256 = {digest!r}
_encoded_support = {encoded!r}
_support_bytes = base64.b64decode(_encoded_support, validate=True)
if hashlib.sha256(_support_bytes).hexdigest() != SUPPORT_SHA256:
    raise ValueError('The embedded support snapshot failed its checksum.')
_start_dir = globals().setdefault('_CNT_COLAB_START_DIR', Path.cwd())
_default_root = (Path('/content') if IN_COLAB else _start_dir) / ('CNT_colab_' + SUPPORT_SHA256[:10])
COLAB_ROOT = Path(os.environ.get('CNT_COLAB_ROOT', str(_default_root))).expanduser().resolve()
_module_names = ['cnt_paths', 'cnt_colab', 'va2005_core', 'va2005_analysis',
                 'va2005_experiments', 'va2005_fig1', 'va2005_logic', 'va2005_balance',
                 'va2005_stdp', 'va2005_stdp_analysis', 'va2005_stdp_experiment']
for _name in _module_names:
    _loaded = sys.modules.get(_name)
    if _loaded is not None and getattr(_loaded, '__file__', None):
        if not Path(_loaded.__file__).resolve().is_relative_to(COLAB_ROOT):
            raise RuntimeError('Restart the session before loading another CNT snapshot: ' + _name)
with zipfile.ZipFile(io.BytesIO(_support_bytes)) as _archive:
    _prepared = []
    for _info in _archive.infolist():
        _relative = PurePosixPath(_info.filename)
        _target = (COLAB_ROOT / _info.filename).resolve()
        if (_relative.is_absolute() or '..' in _relative.parts or '\\\\' in _info.filename
                or not _target.is_relative_to(COLAB_ROOT)
                or stat.S_ISLNK(_info.external_attr >> 16)):
            raise ValueError('Unsafe embedded archive member: ' + _info.filename)
        _data = _archive.read(_info)
        if _target.exists() and (not _target.is_file() or _target.read_bytes() != _data):
            raise RuntimeError('A support file has been edited. Preserve your changes and choose a fresh '
                               'CNT_COLAB_ROOT before rerunning setup: ' + str(_target))
        _prepared.append((_target, _data))
    for _target, _data in _prepared:
        _target.parent.mkdir(parents=True, exist_ok=True)
        if not _target.exists():
            _target.write_bytes(_data)
_manifest = json.loads((COLAB_ROOT / 'cnt_support_manifest.json').read_text())
for _relative, _expected in _manifest.items():
    if hashlib.sha256((COLAB_ROOT / _relative).read_bytes()).hexdigest() != _expected:
        raise ValueError('A support source or reference file changed: ' + _relative)
os.chdir(COLAB_ROOT)
for _location in (COLAB_ROOT, COLAB_ROOT / 'notebooks/intro/utils/va2005'):
    if str(_location) not in sys.path:
        sys.path.insert(0, str(_location))
del _encoded_support, _support_bytes, _prepared, _data
print('Course files:', COLAB_ROOT)
print('Output folder:', COLAB_ROOT / 'notebooks/outputs')
'''


def _reference_setup(reference_sha):
    return f'''#@title 3. Choose STDP reference data or a new simulation
COLAB_STDP_MODE = "reference" #@param ["reference", "recompute"]
REFERENCE_ZIP = "" #@param {{type:"string"}}
MOUNT_DRIVE_FOR_REFERENCE = False #@param {{type:"boolean"}}

from cnt_colab import install_reference_archive, verify_reference
COLAB_STDP_MODE = os.environ.get('CNT_STDP_MODE', COLAB_STDP_MODE)
if COLAB_STDP_MODE not in ('reference', 'recompute'):
    raise ValueError('Choose reference or recompute.')
REFERENCE_SHA256 = {reference_sha!r}
if COLAB_STDP_MODE == 'reference':
    _reference_dir = COLAB_ROOT / 'notebooks/intro/utils/va2005/reference_results/stdp_pathway_learning'
    if (_reference_dir / 'experiment_manifest.json').is_file():
        verify_reference(COLAB_ROOT)
    else:
        if MOUNT_DRIVE_FOR_REFERENCE:
            if not IN_COLAB:
                raise RuntimeError('Google Drive mounting requires a Google Colab runtime.')
            from google.colab import drive
            drive.mount('/content/drive')
        _archive_setting = REFERENCE_ZIP.strip() or os.environ.get('CNT_STDP_REFERENCE_ZIP', '')
        if _archive_setting:
            _reference_zip = Path(_archive_setting).expanduser().resolve()
            if not _reference_zip.is_file():
                raise FileNotFoundError('Reference archive does not exist: ' + str(_reference_zip))
        else:
            _candidates = [COLAB_ROOT / 'CNT_STDP_reference.zip',
                           COLAB_ROOT.parent / 'CNT_STDP_reference.zip']
            _reference_zip = next((p for p in _candidates if p.is_file()), None)
            if _reference_zip is None:
                if not IN_COLAB:
                    raise FileNotFoundError('Set REFERENCE_ZIP to CNT_STDP_reference.zip, '
                                            'or select recompute.')
                from google.colab import files
                print('Choose the supplied CNT_STDP_reference.zip (about 204 MiB).')
                _uploaded = files.upload()
                _uploaded_names = list(_uploaded)
                del _uploaded
                if len(_uploaded_names) != 1:
                    raise ValueError('Upload exactly the supplied reference ZIP.')
                _reference_zip = (Path.cwd() / _uploaded_names[0]).resolve()
        install_reference_archive(_reference_zip, COLAB_ROOT, REFERENCE_SHA256)
        verify_reference(COLAB_ROOT)
    print('Verified the original 24-sequence reference pilot. No retraining is requested.')
else:
    print('Recomputing the full experiment with 10,000 neurons. No reference ZIP is required.')
'''


def _export_code(lesson, label):
    return f'''#@title Save results from this runtime
DOWNLOAD_RESULTS = True #@param {{type:"boolean"}}
SAVE_TO_DRIVE = False #@param {{type:"boolean"}}
INCLUDE_NUMERICAL_ARRAYS = False #@param {{type:"boolean"}}
DRIVE_RESULTS_FOLDER = "/content/drive/MyDrive/CNT-results" #@param {{type:"string"}}

from datetime import datetime, timezone
import shutil
from cnt_colab import export_results
_stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
_export_path = COLAB_ROOT.parent / ({label!r} + '_results_' + _stamp + '.zip')
export_results(COLAB_ROOT, {lesson!r}, _export_path,
               include_arrays=INCLUDE_NUMERICAL_ARRAYS)
print('Results archive:', _export_path)
if SAVE_TO_DRIVE:
    if not IN_COLAB:
        raise RuntimeError('Google Drive mounting requires a Google Colab runtime.')
    from google.colab import drive
    drive.mount('/content/drive')
    _drive_folder = Path(DRIVE_RESULTS_FOLDER).expanduser().resolve()
    _drive_folder.mkdir(parents=True, exist_ok=True)
    _drive_destination = _drive_folder / _export_path.name
    if _drive_destination.exists():
        raise FileExistsError('Refusing to overwrite an existing export: ' + str(_drive_destination))
    shutil.copyfile(_export_path, _drive_destination)
    print('Copied to Drive:', _drive_destination)
if DOWNLOAD_RESULTS and IN_COLAB:
    from google.colab import files
    files.download(str(_export_path))
'''


def _portable_markdown(source):
    def replace(match):
        label,target=match.group(1),match.group(2).strip('<>')
        if re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:',target) or target.startswith('#'):
            return match.group(0)
        return f'{label} (course file: `{unquote(target)}`)'
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',replace,source)


def build(repo, output_root):
    repo=Path(repo).resolve(); output_root=Path(output_root).resolve()
    archive_path=output_root/NOTEBOOK_DIR/'CNT_STDP_reference.zip'
    archive_path.parent.mkdir(parents=True,exist_ok=True)
    build_reference_archive(repo,archive_path)
    reference_sha=file_sha256(archive_path)
    payload,payload_files=_support_payload(repo)
    specifications=[('Vogels_Abbott_2005_Brian2.ipynb','Vogels_Abbott_2005_Brian2_Colab.ipynb',False),
                    ('STDP_Pathway_Learning_Brian2.ipynb','STDP_Pathway_Learning_Brian2_Colab.ipynb',True)]
    built=[]
    for source_name,target_name,is_stdp in specifications:
        source_path=repo/NOTEBOOK_DIR/source_name
        notebook=nbformat.read(source_path,as_version=4)
        for cell in notebook.cells:
            if cell.cell_type=='code':
                cell.outputs=[]; cell.execution_count=None
                cell.metadata.pop('execution',None)
                cell.source=cell.source.replace(
                    '# If dependencies are missing, install the root requirements, then restart:\n'
                    '# %pip install -r "{REPO_ROOT / \'requirements.txt\'}"',
                    '# Dependencies are installed by Colab setup step 1 above.')
                cell.source=cell.source.replace(
                    'Launch Jupyter from the CNT checkout or one of its notebook folders.',
                    'Run the Colab setup cells before this section.')
                cell.source=cell.source.replace(
                    'FIGURE1_WORKERS = 4', 'FIGURE1_WORKERS = max(1, min(2, os.cpu_count() or 1))')
            elif cell.cell_type=='markdown':
                if cell.source.startswith('## 0. Installation and execution'):
                    cell.source='''## 0. Execution in the extracted Colab workspace

The setup cells above install the notebook dependencies and unpack the supporting
modules. Run the scientific cells in order. All explanatory Markdown is in English.
The model files are available in the Files panel under
`notebooks/intro/utils/va2005/` inside the printed course-files directory.

Measurements, caches and PNG/SVG plots go to
`notebooks/outputs/vogels_abbott_2005/`. The completed Figure 1 grid is embedded
under `notebooks/intro/utils/va2005/reference_results/`; displaying it does not
rerun the 441 simulations. The optional scan uses at most two workers in this
Colab copy. Scientific parameters and the walkthrough defaults are unchanged.

The example guide and numerical preparation records are also extracted into
the workspace. Use the export section at the end to retain your new results.'''
                else:
                    cell.source=_portable_markdown(cell.source)
        first_line,*rest=notebook.cells[0].source.splitlines()
        notebook.cells[0].source='\n'.join([first_line+' · Google Colab',*rest])
        intro='''
            ## Start in Google Colab

            Upload this notebook through **File → Upload notebook** and run the setup
            cells below before the scientific sections. Use a **Python 3 CPU runtime**
            (Python 3.12 or newer). These models use the NumPy backend; a GPU is not used.
            The network remains at 10,000 neurons and dt = 0.1 ms.

            The small support scripts and completed Figure 1 grid are embedded in this
            notebook, so setup does not depend on a GitHub branch or your computer's
            folder structure. Only the required notebook libraries are installed.
            If setup detects that an already-loaded package changed, restart the
            session and run again from the top.

            Open the **Files** panel to inspect the extracted Python files, data and
            outputs. Repository-relative links in the lesson are shown as course-file
            paths; they are not browser download links. The original local notebooks
            remain available separately in the course repository.

            Colab runtime files are temporary: use **Save results from this runtime**
            near the end to download an archive or explicitly copy it to Google Drive.
            See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).
            The saved reference pilot was generated locally; a new Colab simulation
            records its own runtime versions and measurements.
        '''
        if is_stdp:
            intro+='''

            **Default: inspect the completed STDP pilot.** In setup step 3 choose
            `reference` and upload the supplied `CNT_STDP_reference.zip` (about
            204 MiB). Alternatively set `REFERENCE_ZIP` to its runtime path, or
            enable Drive mounting and enter its full Drive path. The archive is
            verified before loading. For a new experiment choose `recompute`;
            the ZIP is then unnecessary, and the full training/test protocol runs.
            Select a fresh `RUN_ID` when changing the learning settings.
            '''
        else:
            intro+='''

            **Default: run the walkthrough.** The 441-point Figure 1 map is loaded
            from its embedded numerical data; background, propagation, logic and
            the all-neuron conductance diagnostic execute normally. No extra data
            upload is required. The all-cell recording temporarily needs hundreds
            of MB plus simulator overhead. The optional `paper` profile and full
            sweeps take substantially longer and require more memory; they are
            not enabled automatically.
            '''
        setup=[markdown(intro,'colab-start'),code(DEPENDENCIES,'colab-dependencies',True),
               code(_bootstrap(payload),'colab-support-snapshot',True)]
        if is_stdp:
            setup.append(code(_reference_setup(reference_sha),'colab-stdp-mode',True))
            for cell in notebook.cells:
                if cell.cell_type=='code' and 'RECOMPUTE = False' in cell.source:
                    cell.source=cell.source.replace('RECOMPUTE = False','RECOMPUTE = COLAB_STDP_MODE == \'recompute\'',1)
                    cell.source=cell.source.replace("RUN_ID = 'pilot24'","RUN_ID = 'colab_pilot24'",1)
                if cell.cell_type=='markdown' and 'Set `RECOMPUTE = True`' in cell.source:
                    cell.source=cell.source.replace('Set `RECOMPUTE = True`',
                        'Select `recompute` in Colab setup step 3 (which sets `RECOMPUTE = True`)')
        notebook.cells[1:1]=setup
        export_intro=markdown('''
            ## Save results from this runtime

            The export contains figures, CSV tables and JSON summaries. Enable
            `INCLUDE_NUMERICAL_ARRAYS` to include NPZ records from new simulations;
            runtime internals and pickle caches are excluded. The supplied reference
            ZIP remains a separate input archive. Enable `SAVE_TO_DRIVE` only if you
            want to mount Drive and copy this export there. Download the notebook
            itself separately through Colab's **File → Download → Download .ipynb**.
            ''','colab-export-instructions')
        exports=[export_intro,code(_export_code(
            'stdp_pathway_learning' if is_stdp else 'vogels_abbott_2005',
            'CNT_STDP' if is_stdp else 'CNT'),'colab-export-results',True)]
        # Preserve the instructor's open student question at the very end.
        at=len(notebook.cells)-1 if is_stdp and notebook.cells[-1].id=='stdp-student-open-question' else len(notebook.cells)
        notebook.cells[at:at]=exports
        notebook.metadata['colab']={'name':target_name,'provenance':[],'toc_visible':True}
        notebook.metadata['kernelspec']={'display_name':'Python 3','language':'python','name':'python3'}
        notebook.metadata['cnt_colab']={
            'source_notebook':source_name,'source_notebook_sha256':file_sha256(source_path),
            'embedded_support_sha256':hashlib.sha256(payload).hexdigest(),
            'reference_archive_sha256':reference_sha if is_stdp else None,
            'markdown_language':'English','validation_scope':'Prepared for Google Colab; runtime validation is reported separately.',
        }
        for index,cell in enumerate(notebook.cells):
            if cell.cell_type=='code':
                compile(cell.source,f'{target_name}:cell{index}','exec')
        nbformat.validate(notebook)
        destination=output_root/NOTEBOOK_DIR/target_name
        destination.parent.mkdir(parents=True,exist_ok=True)
        nbformat.write(notebook,destination)
        built.append({'name':target_name,'path':str(destination),'cells':len(notebook.cells),
                      'code_cells':sum(c.cell_type=='code' for c in notebook.cells),'bytes':destination.stat().st_size})
    report={'notebooks':built,'reference_archive':str(archive_path),
            'reference_sha256':reference_sha,'reference_bytes':archive_path.stat().st_size,
            'embedded_support_bytes':len(payload),'embedded_files':payload_files}
    manifest_dir=output_root/'notebooks/outputs/colab'
    manifest_dir.mkdir(parents=True,exist_ok=True)
    (manifest_dir/'colab_build_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root',type=Path)
    parser.add_argument('--output-root',type=Path)
    args=parser.parse_args()
    repo=args.repo_root
    if repo is None:
        repo=next((p for p in Path(__file__).resolve().parents if (p/'cnt_paths.py').is_file() and (p/'notebooks').is_dir()),None)
        if repo is None:
            parser.error('Pass --repo-root to the CNT checkout.')
    report=build(repo,args.output_root or repo)
    print(json.dumps({key:value for key,value in report.items() if key!='embedded_files'},indent=2))


if __name__=='__main__':
    main()
