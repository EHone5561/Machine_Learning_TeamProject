"""Lossless named-column conversion into the full second-dataset schema."""
import csv, io, math, os, tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from hashlib import sha256
from collections import Counter
ARM = ('sh_p','sh_r','sh_y','el_p','wr_y','wr_p','wr_r')
HAND = ('thumb','thumb_aux','index','middle','ring','pinky')
META = ('timestamp','frame_index','episode_index','index','task_index')
MAPPING = {}
for native, target in [('state.', 'observation.state.'), ('action.', 'action.')]:
    for s, side in [('l','left'),('r','right')]:
        for joint in ARM:
            MAPPING[target+s+'_'+joint] = native+s+'_'+joint
        for finger in HAND:
            old = {'thumb':'thumb_p','thumb_aux':'thumb_y'}.get(finger,finger)
            MAPPING[target+side+'_'+finger] = native+s+'_hand_'+old
TARGET = tuple(MAPPING) + META
assert len(TARGET) == len(set(TARGET)) == 57

def convert_bytes(payload):
    source = csv.reader(io.StringIO(payload.decode('utf-8-sig'), newline=''), strict=True)
    header = next(source, [])
    if len(header) != len(set(header)):
        raise ValueError('Duplicate column names')
    names = set(header)
    chosen = []
    for col in TARGET:
        options = {col, MAPPING.get(col,col)} & names
        if len(options) != 1:
            raise ValueError(f'Expected exactly one named column for {col}; found {sorted(options)}')
        chosen.append(header.index(options.pop()))
    output = io.StringIO(newline=''); writer = csv.writer(output,lineterminator='\n'); writer.writerow(TARGET)
    n = 0; prev = None
    for row in source:
        if len(row) != len(header): raise ValueError(f'Invalid width at row {n+2}')
        values = [row[i] for i in chosen]
        if not all(math.isfinite(float(v)) for v in values): raise ValueError(f'Nonfinite at row {n+2}')
        t = float(values[TARGET.index('timestamp')])
        if prev is not None and t <= prev: raise ValueError('Non-increasing timestamp')
        prev = t; writer.writerow(values); n += 1
    if n < 12: raise ValueError('At least 12 samples required')
    return output.getvalue().encode('utf-8'), n, 'native' if any(c.startswith('state.') for c in header) else 'second'

def iter_csv(path):
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.is_file() and p.suffix.lower()=='.csv' and not p.name.startswith('._'):
                yield p.relative_to(path).as_posix(),p.read_bytes()
    elif path.suffix.lower()=='.csv': yield path.name,path.read_bytes()
    elif path.suffix.lower()=='.zip':
        with ZipFile(path) as z:
            files=[i for i in z.infolist() if not i.is_dir() and i.filename.lower().endswith('.csv') and '__MACOSX' not in i.filename.split('/') and not Path(i.filename).name.startswith('._')]
            if any(n>1 for n in Counter(i.filename for i in files).values()): raise ValueError('Duplicate ZIP members')
            for i in sorted(files,key=lambda i:i.filename): yield i.filename,z.read(i)
    else: raise ValueError(f'Unsupported source: {path}')

def convert_dataset(sources, output_zip, manifest_path):
    """Source archives stay untouched. Output IDs are neutral; manifest is for audit only."""
    sources = [Path(p).resolve() for p in sources]
    output_zip, manifest_path = Path(output_zip).resolve(), Path(manifest_path).resolve()
    if len(set(sources))!=len(sources) or output_zip==manifest_path: raise ValueError('Duplicate source/output paths')
    for target in (output_zip,manifest_path):
        if any(target==p or (p.is_dir() and target.is_relative_to(p)) for p in sources): raise ValueError('Output must not overwrite or be inside an input')
        target.parent.mkdir(parents=True,exist_ok=True)
    if output_zip.suffix.lower()!='.zip' or manifest_path.suffix.lower()!='.csv': raise ValueError('Expected ZIP and CSV outputs')
    rows=[]
    with tempfile.TemporaryDirectory(dir=output_zip.parent) as tmp:
        staged=Path(tmp)/'converted.zip'
        with ZipFile(staged,'w',ZIP_DEFLATED) as z:
            for path in sources:
                for name,payload in iter_csv(path):
                    try: converted,n,schema=convert_bytes(payload)
                    except Exception as e: raise ValueError(f'{path.name} / {name}: {e}') from e
                    neutral=f'sample_{len(rows)+1:04d}.csv'; z.writestr(neutral,converted)
                    rows.append(dict(episode_id=neutral,source_archive=str(path),source_member=name,source_schema=schema,rows=n,columns=len(TARGET),source_sha256=sha256(payload).hexdigest(),converted_sha256=sha256(converted).hexdigest()))
        if not rows: raise ValueError('No episode CSV files')
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=manifest_path.parent,delete=False) as f:
            tempmanifest=Path(f.name)
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
        try:
            os.replace(staged,output_zip); os.replace(tempmanifest,manifest_path)
        finally: tempmanifest.unlink(missing_ok=True)
    return rows
