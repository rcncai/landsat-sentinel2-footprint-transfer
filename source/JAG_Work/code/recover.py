from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
OLD = ROOT / 'RS_HLS_SENTINEL2_20261202' / '六作者版'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unpack(path, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zipped:
        assert zipped.testzip() is None
        for entry in zipped.infolist():
            assert (dest / entry.filename).resolve().is_relative_to(dest.resolve())
        zipped.extractall(dest)


if __name__ == '__main__':
    store = WORK / 'baseline'
    upload = OLD / 'RS_HLS_SuSy_Upload_Files.zip'
    copy = store / upload.name
    if not copy.exists():
        shutil.copyfile(upload, copy)
    assert digest(copy) == digest(upload)
    unpack(copy, store / 'uploaded')
    for name, dest in [('Manuscript_LaTeX.zip','tex'), ('Figures.zip','figures')]:
        unpack(store / 'uploaded' / name, store / dest)
    archive = OLD / 'Reproducibility_for_Review.zip'
    unpack(archive, store / 'repro')
    files = [upload, archive, OLD / '投稿回执.md', *sorted(p for p in store.rglob('*') if p.is_file())]
    locked = ROOT / 'results/hls_v6/landsat8_c1_external/SCORING_INPUT_LOCK.json'
    source_lock = json.loads(locked.read_bytes())
    paths = dict(source_lock['files_sha256'])
    for group in source_lock['input_sha256_by_time_and_region'].values():
        paths.update(group)
    for name, expected in paths.items():
        assert digest(ROOT / name) == expected, name
    files.extend([locked, *(ROOT / name for name in paths)])
    with (WORK / 'FILE_HASH_MANIFEST.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer = csv.writer(stream); writer.writerow(['project_path','bytes','sha256'])
        for file in dict.fromkeys(files):
            writer.writerow([file.relative_to(ROOT).as_posix(),file.stat().st_size,digest(file)])
    print('Recovered documents and archive. Locked inputs verified:',len(paths), 'package SHA-256',digest(copy))
