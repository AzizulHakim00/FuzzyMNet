# FuzzyMENet universal baseline | native Colab or Kaggle; run this single cell.
CFG = {
    'root': '/content/drive/MyDrive/FuzzyMENet',
    'folder_id': 'YOUR_PRIVATE_PROJECT_FOLDER_ID',
    'custom_oauth_client': True,
    'dataset': 'CASME2',
    'dataset_dir': '',        # optional full path to CASME_II folder
    'search_mydrive': False,  # optional search of entire Drive (normally unnecessary)
    # Expected: MyDrive/FuzzyMENet/02_datasets/CASME_II (or MyDrive/CASME_II)
    'protocol': 'five_class',  # five_class or megc3 (CASME II subset only)
    'mode': 'all',             # all, audit, features, baselines
    'bundle': '',             # optional exact path for baselines mode; blank = one matching bundle
    'export_bundle': True,    # also save portable private features for optional local research
    'show_figures': True,     # show aggregate plot in the same output area
    'cpu_threads': 4,         # lightweight classifiers use CPU even in GPU runtime
    'raw_zip': '',            # optional exact path if automatic discovery is ambiguous
    'coding_file': '',        # optional exact path to primary coding spreadsheet
    'frames': 16,
    'sampling': 'apex_aware', # apex_aware or uniform
    'models': ['Majority', 'R3D_LogReg', 'R3D_SVM', 'R3D_Linear', 'R3D_MLP', 'R3D_Fuzzy', 'R3D_Fuzzy_Fixed', 'R3D_Fuzzy_NoRules'],
    'fuzzy_dim': 16, 'fuzzy_rules': 12, 'fuzzy_lr': 0.001,
    'checkpoint_every': 5, 'figure_dpi': 600, 'resume': True,
    'run_tag': 'main',  # change to start independent run; never overwrite a prior run
    'require_two_gpus_on_kaggle': True,
    'seeds': [42],
    'epochs': 50,             # fixed in advance; no selection on test folds
    'lr': 0.001,
    'weight_decay': 0.01,
    'svm_C': 1.0,
    'logreg_C': 1.0,
    'batch_features': 4,
    'bootstrap_reps': 1000,
    'strict_integrity': True, # stop after reporting included samples with invalid frames
    'require_gpu': True,
    'force_audit': False,
    'allow_cloud_processing': None, # None: ask once and record confirmation; True: confirmed; False: refuse cloud use
}

import os, sys, re, io, json, hashlib, zipfile, time, random, shutil, tempfile, traceback
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
from datetime import datetime, timezone
import importlib.metadata as md
import subprocess

# Install only missing annotation readers; do not replace Colab's torch stack.
for _pkg in ['xlrd', 'openpyxl']:
    try: md.version(_pkg)
    except md.PackageNotFoundError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', _pkg])

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, matthews_corrcoef
import joblib
from IPython.display import display, Markdown, clear_output

VERSION = 'FMENET_D01_v1.1.0'  # unchanged scientific identity
INTAKE_VERSION = 'FMENET_D01_colab_master_v1.4.0'
INTAKE_TABLE = None
CLOUD_OK = False
# Same scientific algorithm as V1; use distinct versioned runs for this release.
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
SUPPORTED_MODELS = {'Majority', 'R3D_LogReg', 'R3D_SVM', 'R3D_Linear', 'R3D_MLP', 'R3D_Fuzzy', 'R3D_Fuzzy_Fixed', 'R3D_Fuzzy_NoRules'}
ENGINE_VERSION = 'FMENET_research_v2.0.0'
START_TIME = time.monotonic()
STATUS = {}
LOG = []

# Kaggle uses a private temporary directory, outside /kaggle/working (saved outputs).
# Add an attached Kaggle Secret named FMENET_DRIVE_TOKEN containing the OAuth token
# JSON from an rclone Google Drive remote authorized as the research Drive owner.
# For a custom OAuth client, also attach FMENET_DRIVE_CLIENT_ID and
# FMENET_DRIVE_CLIENT_SECRET. Use one writer per project. Never paste tokens here.
class DriveMirror:
    def __init__(self, root):
        from kaggle_secrets import UserSecretsClient
        from configparser import RawConfigParser
        self.root = root
        self.pending = set()
        if not shutil.which('rclone'):
            subprocess.run(['apt-get', '-qq', 'update'], check=True)
            subprocess.run(['apt-get', '-qq', 'install', '-y', 'rclone'], check=True)
        private = Path(tempfile.mkdtemp(prefix='fmenet-auth-'))
        self.config = private / 'rclone.conf'
        import atexit
        atexit.register(shutil.rmtree, private, ignore_errors=True)
        secrets = UserSecretsClient()
        token = json.loads(secrets.get_secret('FMENET_DRIVE_TOKEN'))
        if not token.get('refresh_token'):
            raise ValueError('Drive authorization requires a renewable OAuth token.')
        cfg = RawConfigParser()
        cfg['research'] = {'type': 'drive', 'scope':'drive', 'token':json.dumps(token),
                           'root_folder_id':CFG['folder_id']}
        if CFG['custom_oauth_client']:
            for key in ('client_id', 'client_secret'):
                cfg['research'][key] = secrets.get_secret('FMENET_DRIVE_' + key.upper())
        with self.config.open('x') as f:
            os.chmod(self.config, 0o600)
            cfg.write(f)
        # Verify the authenticated principal before any new research files are written.
        import requests
        r=requests.post('https://oauth2.googleapis.com/token',data={'client_id':cfg['research']['client_id'],'client_secret':cfg['research']['client_secret'],'refresh_token':token['refresh_token'],'grant_type':'refresh_token'},timeout=60)
        if r.status_code != 200: raise RuntimeError(f'OAuth refresh failed: HTTP {r.status_code}')
        a=requests.get('https://www.googleapis.com/drive/v3/about',headers={'Authorization':'Bearer '+r.json()['access_token']},params={'fields':'user(emailAddress)'},timeout=60)
        if a.status_code != 200 or a.json().get('user',{}).get('emailAddress') != 'YOUR_AUTHORIZED_DRIVE_OWNER_EMAIL': raise RuntimeError('Drive owner authorization mismatch')
        # Keep the temporary bearer token in memory only. Inspect original source metadata and sharing.
        self.source_metadata={}
        for key,fid in [('project',CFG['folder_id']),('archive','YOUR_LICENSED_ARCHIVE_FILE_ID'),('coding','YOUR_LICENSED_ANNOTATION_FILE_ID')]:
            z=requests.get('https://www.googleapis.com/drive/v3/files/'+fid,headers={'Authorization':'Bearer '+r.json()['access_token']},params={'fields':'id,name,size,sha256Checksum,permissions(type,role)'},timeout=60)
            if z.status_code!=200: raise RuntimeError(f'Drive {key} metadata unavailable: HTTP {z.status_code}')
            m=z.json()
            if 'permissions' not in m: raise PermissionError(f'Cannot verify {key} sharing settings.')
            if any(p.get('type') in {'anyone','domain'} for p in m['permissions']): raise PermissionError(f'{key} is shared publicly or organization-wide. Restrict General access in Drive before using licensed data.')
            self.source_metadata[key]=m
        self.call('lsd','research:','--max-depth','1')

    def call(self, *args, live=False):
        if live:
            command=['rclone','--config',str(self.config),*map(str,args),'--stats','10s','--stats-one-line','--stats-log-level','NOTICE']
            with subprocess.Popen(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,bufsize=1) as proc:
                for line in proc.stderr:
                    if 'Transferred:' in line or re.search(r'\d+%.*(?:MiB|GiB|ETA)',line): print(line.strip(),flush=True)
                rc=proc.wait()
            if rc: raise RuntimeError(f'Private Drive transfer failed (rclone {rc}). Check network, OAuth and disk.')
            return
        result = subprocess.run(['rclone','--config',str(self.config),*map(str,args)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode:
            raise RuntimeError(f'Private Drive {args[0]} failed (rclone {result.returncode}). Check network, OAuth access, quota and free disk.')

    def restore(self):
        patterns = ['09_logs/**','05_experiments/**','10_hybrid/CASME2_features_*.zip']
        if CFG['mode'] != 'baselines':
            patterns += ['06_results/dataset_audit/CASME2/**','02_datasets/cache/CASME2/**',
                         '04_models/pretrained/**','02_datasets/CASME_II/annotations/*coding*']
        filters = [opt for pattern in patterns for opt in ('--include', pattern)]
        self.call('copy', 'research:', self.root, '--checksum', *filters)
        # The large archive is fetched only when an audit or missing features require it.

    def track(self, path):
        if path.is_relative_to(self.root):
            self.pending.add(path.relative_to(self.root).as_posix())

    def flush(self):
        if not self.pending:
            return
        with tempfile.NamedTemporaryFile(mode='w') as names:
            names.write('\n'.join(sorted(self.pending))+'\n')
            names.flush()
            self.call('copy', self.root, 'research:', '--checksum', '--files-from-raw', names.name)
        self.pending.clear()

MIRROR = None

def flush():
    if MIRROR is not None:
        MIRROR.flush()

def open_project():
    global MIRROR
    if Path('/kaggle/working').is_dir() or os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
        root = Path('/kaggle/temp') / ('FuzzyMENet-' + CFG['folder_id'])
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        note('Drive','Authenticating','Kaggle Secrets; private local mirror'); dashboard()
        MIRROR = DriveMirror(root)
        MIRROR.call('copy','research:',root,'--include','09_logs/kaggle_permission.json')
        confirm_cloud(root,CFG)
        MIRROR.flush()
        MIRROR.restore()
    else:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').exists():
            drive.mount('/content/drive')
        # This path identifies the supplied folder even for a project shortcut.
        by_id = Path('/content/drive/.shortcut-targets-by-id') / CFG['folder_id'] / 'FuzzyMENet'
        root = Path(CFG['root'])
        if not root.exists() and by_id.is_dir():
            root = by_id
        if not (root/'02_datasets').is_dir() and not (root/'10_hybrid').is_dir():
            raise FileNotFoundError('Set CFG root to the existing FuzzyMENet folder in the mounted research Drive.')
    CFG['root'] = str(root)
    return root

def check_cohort(rows, classes):
    expected = '3035a5bd560c735419d17782bc5b34a89ae90216b020564e741f4b4ccebb8da0'
    cohort = sorted((r['sample_id'],r['subject_id'],r['label']) for r in rows)
    if (classes != protocol_spec('five_class')[0] or hash_obj(cohort) != expected or
        any(classes.index(r['label']) != r['label_id'] for r in rows)):
        raise ValueError('Cohort differs from the verified 246-clip, 26-subject five-class manifest.')

def compute_devices():
    names = []
    for i in range(min(2,torch.cuda.device_count())):
        device = torch.device('cuda', i)
        probe = torch.ones((8,8),device=device)
        if (probe @ probe).sum().item() != 512:
            raise RuntimeError(f'CUDA arithmetic probe failed on device {i}')
        names.append(torch.cuda.get_device_name(i))
    return names

def now(): return datetime.now(timezone.utc).isoformat()
def hash_obj(x): return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def atomic(path, writer):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='._tmp_', dir=path.parent); os.close(fd)
    try:
        writer(Path(tmp)); os.replace(tmp, path)
        if MIRROR is not None: MIRROR.track(path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def save_json(p, x): atomic(p, lambda t: t.write_text(json.dumps(x, indent=2, default=str, allow_nan=False), encoding='utf-8'))
def load_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save_csv(p, df): atomic(p, lambda t: df.to_csv(t, index=False))
def save_torch(p, x):
    def write(t):
        with t.open('wb') as f: torch.save(x, f)
    atomic(p, write)
def save_joblib(p, x): atomic(p, lambda t: joblib.dump(x, t, compress=3))
def save_npy(p, x):
    def write(t):
        with t.open('wb') as f: np.save(f, x, allow_pickle=False)
    atomic(p, write)
def note(stage, status, detail=''):
    STATUS[stage] = {'Stage': stage, 'Status': status, 'Detail': str(detail)}
    LOG.append({'time': now(), **STATUS[stage]})
def dashboard(tables=None, message=''):
    clear_output(wait=True)
    display(Markdown('## FuzzyMENet — Research engine | CASME II\n**Frozen R3D-18 + experimental neuro-fuzzy heads • '+CFG['protocol']+' • '+CFG['mode']+'**'))
    print(f'Elapsed: {(time.monotonic()-START_TIME)/60:.1f} min | Device count: {torch.cuda.device_count()} | Drive: '+('private mirror' if MIRROR else 'native mount / local'))
    if STATUS: display(pd.DataFrame(STATUS.values()))
    if message: print(message)
    if LOG: display(pd.DataFrame(LOG[-5:]))
    if INTAKE_TABLE is not None:
        display(Markdown('### Dataset files in Drive')); display(INTAKE_TABLE)
    diag=Path(CFG['root'])/'02_datasets'/'CASME_II'/'upload_diagnostics.csv'
    if CLOUD_OK and diag.is_file() and STATUS.get('Execution',{}).get('Status')=='Stopped':
        try:
            q=pd.read_csv(diag).tail(8); display(Markdown('### Archive diagnostics')); display(q[['name','MiB','format','status','detail']])
        except Exception: pass
    for name, df in (tables or {}).items():
        display(Markdown('### '+name)); display(df)
def canonical(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
def subject(s):
    if pd.isna(s): raise ValueError('missing subject')
    m = re.fullmatch(r'(?:sub(?:ject)?[\s_-]*)?(\d+)(?:\.0+)?', str(s).strip(), re.I)
    if not m: raise ValueError(f'unsupported subject {s!r}')
    return f'sub{int(m.group(1)):02d}'
def frame_number(s):
    m = re.search(r'(\d+)$', PurePosixPath(s).stem)
    if not m: raise ValueError(f'no numeric frame suffix: {s}')
    return int(m.group(1))
def integer(x):
    if pd.isna(x) or str(x).strip().lower() in {'', '/', '-', 'nan', 'none', 'na', 'n/a'}: return None
    v = float(x)
    if not np.isfinite(v) or not v.is_integer(): raise ValueError(f'noninteger frame {x}')
    return int(v)
def label_norm(x):
    x = str(x).strip().lower()
    return {'happy':'happiness','other':'others','surprised':'surprise','repressed':'repression'}.get(x, x)
def protocol_spec(name):
    if name == 'five_class':
        names = ['happiness','disgust','repression','surprise','others']; return names, {x:x for x in names}
    if name == 'megc3':
        return ['negative','positive','surprise'], {'disgust':'negative','repression':'negative','happiness':'positive','surprise':'surprise'}
    raise ValueError('Unknown protocol')

# Dataset adapter contract: return manifest records with stable dataset-prefixed sample_id,
# subject_id, original_label, label, label_id, AU text, onset/apex/offset and ordered
# frame references. Implement dataset-specific readers + label maps, not guessed schemas.
# Planned adapters: SAMM, SMIC-HS, CAS(ME)3, DFME, SDFME. None is enabled in D01.
class CASME2Adapter:
    def __init__(self, zip_path, coding_path, protocol):
        self.zip_path, self.coding_path = Path(zip_path), Path(coding_path)
        self.classes, self.mapping = protocol_spec(protocol)
    def annotations(self):
        aliases = {'subject':['subject','subjectid','sub','subid'], 'sequence':['filename','file','sequence','sequencename','videoname'],
                   'onset':['onset','onsetframe'], 'apex':['apex','apexframe'], 'offset':['offset','offsetframe'],
                   'emotion':['estimatedemotion','emotion','emotionlabel','expression','estimatedemotionlabel'], 'au':['au','aus','actionunit','actionunits']}
        if self.coding_path.suffix.lower() == '.csv': sheets = {'CSV':pd.read_csv(self.coding_path, header=None, dtype=object)}
        else: sheets = pd.read_excel(self.coding_path, sheet_name=None, header=None, dtype=object)
        candidates = []
        for sheet, raw in sheets.items():
            for i in range(min(15,len(raw))):
                hdr = [canonical(x) for x in raw.iloc[i]]
                cols = {key: [j for j,v in enumerate(hdr) if v in names] for key,names in aliases.items()}
                if all(len(cols[k]) == 1 for k in ['subject','sequence','onset','apex','offset','emotion','au']):
                    candidates.append((sheet, i, raw, {k:v[0] for k,v in cols.items()})); break
        if len(candidates) != 1:
            preview = {str(k):v.head(4).fillna('').astype(str).values.tolist() for k,v in sheets.items()}
            raise ValueError(f'Expected one coding table; found {len(candidates)}. Header preview: {preview}')
        sheet,i,raw,cols = candidates[0]
        rows = []
        for j in range(i+1,len(raw)):
            row = raw.iloc[j]
            if all(pd.isna(row[k]) for k in cols.values()): continue
            r = {k:row[v] for k,v in cols.items()}
            r['excel_row'] = j+1; r['sheet'] = str(sheet); rows.append(r)
        return rows
    def index(self, z):
        idx = defaultdict(list); ignored = []
        for n in z.namelist():
            p = PurePosixPath(n)
            if p.suffix.lower() not in IMAGE_EXT or '__MACOSX' in p.parts or p.name.startswith('._'): continue
            subs = [v for v in p.parts[:-1] if re.fullmatch(r'sub(?:ject)?[\s_-]*\d+', v, re.I)]
            if len(subs) != 1 or len(p.parts)<3:
                ignored.append(n); continue
            idx[(subject(subs[0]), p.parent.name.strip().lower())].append(n)
        return idx, ignored
    def audit(self, out):
        rows = self.annotations(); manifest=[]; rejected=[]; all_rows=[]; keys=Counter(); bad=[]; matched=set()
        with zipfile.ZipFile(self.zip_path) as z:
            idx, ignored = self.index(z)
            # Count duplicate annotation keys before any sample can be included.
            for r in rows:
                try: keys[(subject(r['subject']),str(r['sequence']).strip().lower())]+=1
                except Exception: pass
            for n,r in enumerate(rows,1):
                original=label_norm(r['emotion']); record={'excel_row':r['excel_row'],'sheet':r['sheet'],'original_label':original,'raw_au': '' if pd.isna(r['au']) else str(r['au']),'raw_subject':str(r['subject']),'raw_sequence':str(r['sequence'])}
                include = original in self.mapping
                try:
                    sub=subject(r['subject']); seq=str(r['sequence']).strip(); key=(sub,seq.lower())
                    record.update(subject_id=sub, sequence_id=seq, sample_id=f'CASME2/{sub}/{seq}')
                    if keys[key]!=1: raise ValueError('duplicate annotation key')
                    if key not in idx: raise ValueError('no matching frame directory')
                    matched.add(key)
                    members=idx[key]
                    if len({str(PurePosixPath(x).parent) for x in members})!=1: raise ValueError('ambiguous frame directories')
                    nums=[frame_number(x) for x in members]
                    if len(set(nums))!=len(nums): raise ValueError('duplicate frame numbers')
                    lookup=dict(zip(nums,members)); onset=integer(r['onset']); apex=integer(r['apex']); offset=integer(r['offset'])
                    if onset is None or offset is None or onset>=offset: raise ValueError('invalid onset/offset')
                    if apex is not None and not onset<=apex<=offset: raise ValueError('apex outside interval')
                    expected=list(range(onset,offset+1)); missing=[v for v in expected if v not in lookup]
                    if missing: raise ValueError(f'{len(missing)} missing annotated frames; first={missing[:5]}')
                    # Decode every annotated frame, including those not sampled for R3D.
                    for num in expected:
                        with Image.open(io.BytesIO(z.read(lookup[num]))) as im: im.convert('RGB').load()
                    record.update(onset=onset,apex=apex,offset=offset,frame_count=len(expected),fps=200,
                                  duration_s=(offset-onset)/200, label=self.mapping.get(original,''),
                                  frame_members=[lookup[v] for v in expected],
                                  au_ids=sorted({int(x) for x in re.findall(r'\d+',record['raw_au']) if 1<=int(x)<=99}))
                    if include:
                        record['label_id']=self.classes.index(record['label']); manifest.append(record.copy())
                        record['status']='included'
                    else:
                        record['status']='protocol_excluded'; record['reason']='label outside selected protocol'; rejected.append(record.copy())
                except Exception as e:
                    record['status']='integrity_error'; record['reason']=str(e); rejected.append(record.copy())
                    if include or original in {'nan','none',''}: bad.append(record.copy())
                all_rows.append(record)
                if n%25==0 or n==len(rows): note('Dataset audit','Running',f'{n}/{len(rows)} annotations'); dashboard()
        def flat(rows): return pd.DataFrame([{k:v for k,v in r.items() if k!='frame_members'} for r in rows])
        save_csv(out/'annotation_inventory.csv',flat(all_rows))
        save_csv(out/'excluded_samples.csv',flat(rejected) if rejected else pd.DataFrame(columns=['sample_id','status','reason']))
        save_csv(out/'unmatched_frame_folders.csv',pd.DataFrame([{'subject_id':k[0],'sequence':k[1],'frames':len(idx[k])} for k in sorted(set(idx)-matched)],columns=['subject_id','sequence','frames']))
        save_csv(out/'unindexed_images.csv',pd.DataFrame({'member':ignored}))
        summary={'annotation_rows':len(rows),'indexed_sequences':len(idx),'indexed_frames':sum(map(len,idx.values())), 'unindexed_images':len(ignored),'included':len(manifest),'subjects':len({r['subject_id'] for r in manifest}),'integrity_errors_in_protocol':len(bad),'total_excluded':len(rejected),'missing_apex_included':sum(r['apex'] is None for r in manifest),'class_counts':dict(Counter(r['label'] for r in manifest)), 'original_label_counts':dict(Counter(r['original_label'] for r in all_rows))}
        save_json(out/'audit_summary.json',summary)
        if bad and CFG['strict_integrity']: raise ValueError(f'{len(bad)} selected rows failed integrity checks. See excluded_samples.csv. No training started.')
        if not manifest: raise ValueError('No valid selected clips')
        manifest.sort(key=lambda r:r['sample_id'])
        save_json(out/'manifest.json',manifest); save_csv(out/'dataset_manifest.csv',flat(manifest))
        save_csv(out/'class_distribution.csv',pd.DataFrame([{'label':c,'samples':summary['class_counts'].get(c,0)} for c in self.classes]))
        save_csv(out/'subject_distribution.csv',flat(manifest).groupby('subject_id').size().rename('samples').reset_index())
        au=Counter(x for r in manifest for x in r['au_ids']); save_csv(out/'au_distribution.csv',pd.DataFrame([{'AU':a,'samples':v} for a,v in sorted(au.items())],columns=['AU','samples']))
        return manifest,summary

ADAPTERS={'CASME2':CASME2Adapter}
FUTURE_DATASETS={'SAMM':'native benchmark','SMIC-HS':'3-class / no AU supervision','CAS(ME)3':'subset-specific labels','DFME':'pretraining with overlap audit','SDFME':'locked external test'}

def file_matches(base, pred):
    # Do not walk generated output/cache directories on mounted Drive.
    base=Path(base)
    if not base.is_dir(): return []
    skip={'10_hybrid','cache','processed','splits','05_experiments','06_results','07_checkpoints','09_logs','04_models','.git','__MACOSX','original_archives'}
    found=[]
    for directory, dirs, files in os.walk(base):
        dirs[:]=sorted(d for d in dirs if d not in skip and not d.startswith('.'))
        for name in files:
            p=Path(directory)/name
            if pred(p): found.append(p)
    return sorted(set(found))

def locate_dataset(root, mydrive, cfg):
    """Resolve both files without guessing between multiple distinct copies."""
    mydrive=Path(mydrive); root=Path(root)
    raw_pred=lambda p: p.suffix.lower()=='.zip' and upload_role(p.name)=='raw'
    code_pred=lambda p: upload_role(p.name)=='coding'
    overrides=[]
    for field,pred in [('raw_zip',raw_pred),('coding_file',code_pred)]:
        value=cfg.get(field,'')
        if value:
            p=Path(value)
            if not p.is_file(): raise FileNotFoundError(f'CFG[{field!r}] does not exist: {p}')
            if p.suffix.lower() not in ({'.zip'} if field=='raw_zip' else {'.xls','.xlsx','.csv'}): raise ValueError(f'Wrong file type for {field}: {p}')
            overrides.append(p)
        else: overrides.append(None)
    raw,coding=overrides
    if raw and coding: return raw,coding
    explicit=cfg.get('dataset_dir','')
    if explicit and not Path(explicit).is_dir(): raise FileNotFoundError(f'CFG dataset_dir does not exist: {explicit}')
    locations=[Path(explicit)] if explicit else [root/'02_datasets',root/'datasets',root,mydrive/'CASME_II',mydrive/'CASME2',mydrive/'CASME II']
    if not explicit and cfg.get('search_mydrive',True): locations.append(mydrive)
    # Prefer the project, then common standalone folder names, then Drive fallback.
    # Never silently choose between differing archives or annotation spreadsheets in a search scope.
    seen=[]
    for base in dict.fromkeys(locations):
        if not base.is_dir(): continue
        rs=[raw] if raw else file_matches(base,raw_pred)
        cs=[coding] if coding else file_matches(base,code_pred)
        seen.append({'folder':str(base),'raw_candidates':[str(p) for p in rs],'coding_candidates':[str(p) for p in cs]})
        if not rs or not cs: continue
        def select(paths, field):
            if len(paths)==1: return paths[0]
            # Identical duplicate copies are safe to reuse; different files require explicit selection.
            hashes={sha_file(p) for p in paths}
            if len(hashes)==1: return paths[0]
            raise RuntimeError(f'Multiple different {field} candidates: {[str(p) for p in paths]}. Set CFG[{field!r}] to the exact file path.')
        return select(rs,'raw_zip'),select(cs,'coding_file')
    raise FileNotFoundError('CASME II RAW ZIP and coding spreadsheet were not both found. Search details: '+json.dumps(seen,indent=2))


# ---------------- Colab file picker / persistent intake ----------------
# Recognize the four official download names (including browser duplicate suffixes).
# Do not accept arbitrary ZIP files as the RAW dataset or overwrite a different copy.
ROLE_INFO = {
    'raw': ('raw', 'CASME2_RAW'),
    'coding': ('annotations', 'CASME2-coding-20140508'),
    'compressed': ('raw', 'CASME2_Compressed video'),
    'objective': ('annotations', 'CASME2-ObjectiveClasses'),
}
REQUIRED_ROLES = ('raw', 'coding')

def upload_role(name):
    p=Path(str(name).replace('\\','/')).name
    stem=canonical(re.sub(r'\s*\(\d+\)$','',re.sub(r'\.tar$','',Path(p).stem,flags=re.I)))
    ext=Path(p).suffix.lower()
    if ext in {'.zip','.rar','.7z','.tar','.gz','.tgz'}:
        if stem in {'casme2raw','casmeiiraw'}: return 'raw'
        if stem in {'casme2compressedvideo','casmeiicompressedvideo','casme2compressedvideos','casmeiicompressedvideos'}: return 'compressed'
    if ext in {'.xls','.xlsx','.csv'}:
        if stem.startswith(('casme2coding','casmeiicoding')): return 'coding'
        if stem.startswith(('casme2objectiveclasses','casmeiiobjectiveclasses')): return 'objective'
    return None

def validate_zip(path,role):
    with zipfile.ZipFile(path) as z:
        members=[m for m in z.infolist() if not m.is_dir() and '__MACOSX' not in PurePosixPath(m.filename).parts]
        if not members: raise ValueError('empty ZIP archive')
        if any(m.flag_bits & 1 for m in members): raise ValueError('Password-protected ZIP: extract locally with the authorized password and re-create a standard ZIP')
        if role=='raw' and not any(PurePosixPath(m.filename).suffix.lower() in IMAGE_EXT for m in members): raise ValueError('RAW ZIP contains no image frames; zip the original frame folders, not the compressed videos')
        bad=z.testzip()
        if bad: raise ValueError(f'ZIP CRC/integrity failure: {bad}')
    return len(members)

def confirm_cloud(root,cfg):
    # Explicit permission gate before uploading/reading licensed data.
    global CLOUD_OK
    marker=Path(root)/'09_logs'/('kaggle_permission.json' if MIRROR else 'cloud_permission.json')
    setting=cfg.get('allow_cloud_processing')
    if setting is False: raise PermissionError('Cloud processing is disabled. Use an approved environment or change this setting only if your licence permits cloud processing and storage.')
    if setting is not None and setting is not True: raise ValueError('allow_cloud_processing must be None, True or False')
    if setting is None:
        try: prior=load_json(marker).get('confirmed') is True
        except Exception: prior=False
        if not prior:
            print('CASME II is licensed research data. Confirm your signed agreement permits both Google Drive storage and processing on this runtime. Keep Drive files and derived features private.')
            answer=input('Type YES only if permitted by your licence: ').strip().upper()
            if answer!='YES': raise PermissionError('Permission not confirmed. No dataset upload or training started.')
    try: recorded=load_json(marker).get('confirmed') is True
    except Exception: recorded=False
    if setting is True or not recorded:
        save_json(marker,{'confirmed':True,'time':now(),'scope':'CASME II cloud storage and processing; user declaration, not independent licence verification'})
    CLOUD_OK=True

def choose_frames(r, count, strategy):
    if count<3: raise ValueError('frames must be >=3')
    a,b=r['onset'],r['offset']; p=r['apex']
    if strategy=='apex_aware' and p is not None:
        left=count//2+1
        ids=np.concatenate([np.linspace(a,p,left),np.linspace(p,b,count-left+1)[1:]])
    elif strategy in {'uniform','apex_aware'}: ids=np.linspace(a,b,count)
    else: raise ValueError('Unknown sampling method')
    return np.rint(ids).astype(int).tolist()

def tensor_clip(z,r,transforms):
    # Native frames are decoded as RGB. Resize each to same input geometry via weights preset.
    arr=[]
    for f in choose_frames(r,CFG['frames'],CFG['sampling']):
        with Image.open(io.BytesIO(z.read(r['frame_members'][f-r['onset']]))) as im:
            arr.append(np.array(im.convert('RGB'),copy=True))
    if len({a.shape for a in arr})!=1: raise ValueError(f'Inconsistent frame shapes: {r["sample_id"]}')
    video=torch.from_numpy(np.stack(arr)).permute(0,3,1,2) # T,C,H,W uint8
    return transforms(video) # C,T,112,112; official weights normalization

def features(manifest, zip_path, cache, gpu):
    cache.mkdir(parents=True,exist_ok=True)
    paths=[cache/(hash_obj(r['sample_id'])+'.npy') for r in manifest]
    def get(p):
        try:
            meta=load_json(p.with_suffix('.json'))
            if sha_file(p)!=meta['sha256']: return None
            v=np.load(p,allow_pickle=False)
            if v.shape==(512,) and v.dtype==np.float32 and np.isfinite(v).all(): return v
        except Exception: pass
        return None
    values=[get(p) for p in paths]; missing=[i for i,v in enumerate(values) if v is None]
    if missing:
        note('R3D features','Initializing',f'{len(missing)} clips missing; downloading pretrained weights if needed'); dashboard()
        from torchvision.models.video import r3d_18, R3D_18_Weights
        weights=R3D_18_Weights.KINETICS400_V1
        if callable(zip_path): zip_path=zip_path()
        model=r3d_18(weights=weights); model.fc=nn.Identity(); model.requires_grad_(False); model.eval().to(gpu)
        if MIRROR is not None:
            for weight_file in Path(torch.hub.get_dir()).glob('checkpoints/*.pth'): MIRROR.track(weight_file)
        if gpu.type=='cuda' and torch.cuda.device_count()>=2:
            model=nn.DataParallel(model,device_ids=[0,1])
        tf=weights.transforms(); bs=max(1,int(CFG['batch_features']))
        with zipfile.ZipFile(zip_path) as z, torch.inference_mode():
            start=0
            while start<len(missing):
                inds=missing[start:start+bs]
                try:
                    x=torch.stack([tensor_clip(z,manifest[i],tf) for i in inds]).to(gpu)
                    # FP32 cache avoids precision differences between extraction runs.
                    vec=model(x).cpu().numpy().astype(np.float32)
                    if vec.shape!=(len(inds),512) or not np.isfinite(vec).all(): raise RuntimeError('Invalid backbone output')
                    for i,v in zip(inds,vec):
                        save_npy(paths[i],v)
                        save_json(paths[i].with_suffix('.json'),{'sha256':sha_file(paths[i]),'device':str(gpu),'gpu':torch.cuda.get_device_name(0) if gpu.type=='cuda' else 'CPU','time':now()})
                        values[i]=v
                    del x,vec
                except torch.cuda.OutOfMemoryError:
                    if bs<=1: raise
                    if 'x' in locals(): del x
                    bs=max(1,bs//2); torch.cuda.empty_cache(); continue
                flush()
                start+=len(inds)
                note('R3D features','Running',f'{len(manifest)-len(missing)+start}/{len(manifest)} cached'); dashboard()
        del model
        if gpu.type=='cuda': torch.cuda.empty_cache()
    X=np.stack(values); note('R3D features','Complete',f'{len(X)} × 512; {len(manifest)-len(missing)} reused')
    save_csv(cache/'feature_index.csv',pd.DataFrame({'sample_id':[r['sample_id'] for r in manifest],'feature_file':[p.name for p in paths]}))
    return X

# Frozen features can be shared across folds; fitted scalers and classifiers cannot.
def make_splits(manifest, classes):
    g=np.array([r['subject_id'] for r in manifest]); y=np.array([r['label_id'] for r in manifest]); splits=[]
    if len(set(g))<3: raise ValueError('At least 3 subjects required')
    for sub in sorted(set(g)):
        tr=np.flatnonzero(g!=sub); te=np.flatnonzero(g==sub)
        if len(set(y[tr]))!=len(classes): raise ValueError(f'Training fold {sub} missing a class; review selected protocol.')
        assert not set(g[tr])&set(g[te]); splits.append((sub,tr,te))
    assert sorted(np.concatenate([te for _,_,te in splits]).tolist())==list(range(len(manifest)))
    return splits,y

def score(y,pred,k):
    cm=confusion_matrix(y,pred,labels=list(range(k)))
    pr,rc,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(k)),zero_division=0)
    present=support>0
    return {'Accuracy':float(accuracy_score(y,pred)), 'UAR':float(rc[present].mean()), 'UF1':float(f1[present].mean()),'MacroPrecision':float(pr[present].mean()),'MCC':(float(matthews_corrcoef(y,pred)) if len(set(y)|set(pred))>1 else 0.0),'N':int(len(y))},cm,(pr,rc,f1,support)

def valid_commit(folder, expected):
    try:
        obj=load_json(folder/'complete.json')
        if obj['identity']!=expected: return False
        if not {'predictions.csv','model_meta.json','training_history.csv'}.issubset(obj['files']): return False
        if not any(n.endswith(('.pkl','.pth')) for n in obj['files']): return False
        return all((folder/n).is_file() and sha_file(folder/n)==digest for n,digest in obj['files'].items())
    except Exception: return False

def train_linear(Xtr,ytr,Xte,k,folder,identity,seed):
    # CPU head is small, deterministic full-batch training. All statistics fit on train only.
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    scaler=StandardScaler().fit(Xtr); a=torch.tensor(scaler.transform(Xtr),dtype=torch.float32); b=torch.tensor(ytr,dtype=torch.long)
    model=nn.Linear(a.shape[1],k); opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    ck=folder/'latest.pt'; backup=folder/'previous.pt'; hist=[]; start=0
    initial_model={k:v.detach().clone() for k,v in model.state_dict().items()}
    for candidate in [ck,backup]:
        if not candidate.exists(): continue
        try:
            state=torch.load(candidate,map_location='cpu',weights_only=True)
            if state['identity']!=identity: continue
            epoch=int(state['epoch']); history=state['history']
            if not 0<=epoch<=CFG['epochs'] or len(history)!=epoch or [h['epoch'] for h in history]!=list(range(1,epoch+1)): raise ValueError('Invalid checkpoint history')
            model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); torch.set_rng_state(state['rng']); hist=history; start=epoch
            if candidate == backup: atomic(ck, lambda t: shutil.copyfile(backup,t))
            break
        except Exception:
            model.load_state_dict(initial_model); opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay']); hist=[]; start=0; torch.manual_seed(seed)
            continue
    if start==0: ck.unlink(missing_ok=True)
    # Fixed epoch count; outer held-out subject is never inspected while training.
    for ep in range(start,CFG['epochs']):
        model.train(); opt.zero_grad(); loss=nn.functional.cross_entropy(model(a),b); loss.backward(); opt.step()
        hist.append({'epoch':ep+1,'train_loss':float(loss.detach())})
        if ck.exists(): atomic(backup,lambda t: shutil.copyfile(ck,t))
        save_torch(ck,{'identity':identity,'epoch':ep+1,'model':model.state_dict(),'optimizer':opt.state_dict(),'history':hist,'rng':torch.get_rng_state()})
        if (ep+1)%5==0 or ep+1==CFG['epochs']: flush()
    model.eval()
    with torch.no_grad(): logits=model(torch.tensor(scaler.transform(Xte),dtype=torch.float32)); prob=logits.softmax(1).numpy()
    save_torch(folder/'model.pth',{'state_dict':model.state_dict(),'input_dim':int(a.shape[1]),'classes':k})
    save_joblib(folder/'scaler.pkl',scaler)
    return prob.argmax(1),prob,None,hist,['model.pth','scaler.pkl']


# Experimental head: trainable Gaussian FML, normalized product-rule FRLM,
# learned rule consequents. Frozen R3D-18; no claim of exact paper reproduction.
class ExperimentalFuzzyHead(nn.Module):
    def __init__(self, input_dim, classes, variant):
        super().__init__()
        d,r=CFG['fuzzy_dim'],CFG['fuzzy_rules']; self.variant=variant
        self.proj=nn.Linear(input_dim,d)
        if variant=='R3D_MLP':
            self.out=nn.Sequential(nn.Linear(d,r),nn.Tanh(),nn.Linear(r,classes)); return
        self.centers=nn.Parameter(torch.linspace(-1,1,r)[:,None].repeat(1,d)+0.05*torch.randn(r,d))
        self.raw_width=nn.Parameter(torch.zeros(r,d))
        if variant=='R3D_Fuzzy_Fixed':
            self.centers.requires_grad_(False); self.raw_width.requires_grad_(False)
        self.out=nn.Linear(r,classes)
    def forward(self,x):
        z=torch.tanh(self.proj(x))
        if self.variant=='R3D_MLP': return self.out(z)
        width=nn.functional.softplus(self.raw_width)+0.1
        log_mu=-0.5*((z[:,None,:]-self.centers[None,:,:])/width[None,:,:]).square()
        if self.variant=='R3D_Fuzzy_NoRules':
            # Replace normalized product conjunction with mean membership.
            activation=log_mu.exp().mean(-1)
        else: activation=torch.softmax(log_mu.sum(-1),dim=1)
        return self.out(activation)


def train_fuzzy(name,Xtr,ytr,Xte,k,folder,identity,seed):
    # CPU full-batch deterministic heads; all trainable preprocessing fits outer train only.
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    scaler=StandardScaler().fit(Xtr)
    a=torch.tensor(scaler.transform(Xtr),dtype=torch.float32); b=torch.tensor(ytr,dtype=torch.long)
    model=ExperimentalFuzzyHead(a.shape[1],k,name)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['fuzzy_lr'],weight_decay=CFG['weight_decay'])
    initial={key:v.detach().clone() for key,v in model.state_dict().items()}
    ck=folder/'latest.pt'; backup=folder/'previous.pt'; hist=[]; start=0
    for candidate in (ck,backup):
        try:
            obj=torch.load(candidate,map_location='cpu',weights_only=True)
            ep=int(obj['epoch']); history=obj['history']
            if obj['identity']!=identity or not 0<=ep<=CFG['epochs'] or len(history)!=ep or [h['epoch'] for h in history]!=list(range(1,ep+1)): continue
            model.load_state_dict(obj['model']); opt.load_state_dict(obj['optimizer']); torch.set_rng_state(obj['rng']); start=ep; hist=history
            if candidate==backup: atomic(ck,lambda t: shutil.copyfile(backup,t))
            break
        except Exception:
            model.load_state_dict(initial); opt=torch.optim.AdamW(model.parameters(),lr=CFG['fuzzy_lr'],weight_decay=CFG['weight_decay']); torch.manual_seed(seed)
    if start==0: ck.unlink(missing_ok=True)
    for ep in range(start,CFG['epochs']):
        model.train(); opt.zero_grad(); loss=nn.functional.cross_entropy(model(a),b)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
        loss.backward(); opt.step(); hist.append({'epoch':ep+1,'train_loss':float(loss.detach())})
        if (ep+1)%CFG['checkpoint_every']==0 or ep+1==CFG['epochs']:
            if ck.exists(): atomic(backup,lambda t: shutil.copyfile(ck,t))
            save_torch(ck,{'identity':identity,'epoch':ep+1,'model':model.state_dict(),'optimizer':opt.state_dict(),'history':hist,'rng':torch.get_rng_state()}); flush()
    model.eval()
    with torch.no_grad():
        prob=model(torch.tensor(scaler.transform(Xte),dtype=torch.float32)).softmax(1).numpy()
    if not np.isfinite(prob).all(): raise FloatingPointError('Nonfinite prediction')
    save_torch(folder/'model.pth',{'state_dict':model.state_dict(),'input_dim':a.shape[1],'classes':k,'variant':name,'fuzzy_dim':CFG['fuzzy_dim'],'fuzzy_rules':CFG['fuzzy_rules']})
    save_joblib(folder/'scaler.pkl',scaler)
    return prob.argmax(1),prob,None,hist,['model.pth','scaler.pkl','latest.pt']


def extra_analysis(run,scores,classes):
    import matplotlib.pyplot as plt
    preds=pd.read_csv(run/'oof_predictions.csv'); comparisons=[]; calibration=[]
    for (name,seed),g in preds.groupby(['model','seed']):
        cols=['prob_'+c for c in classes]
        if all(c in g and g[c].notna().all() for c in cols):
            probs=g[cols].to_numpy(); truth=g.y_true.to_numpy(dtype=int)
            conf=probs.max(1); correct=probs.argmax(1)==truth; ece=0.
            for i in range(10):
                mask=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
                if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
            calibration.append({'model':name,'seed':seed,'ECE_10_bins':ece,'multiclass_Brier':float(np.mean(np.sum((probs-np.eye(len(classes))[truth])**2,axis=1))),'NLL':float(-np.log(np.maximum(probs[np.arange(len(truth)),truth],1e-12)).mean())})
        if name!='R3D_Fuzzy': continue
        for other in ('R3D_MLP','R3D_Fuzzy_Fixed','R3D_Fuzzy_NoRules','R3D_Linear','R3D_LogReg','R3D_SVM'):
            h=preds[(preds.model==other)&(preds.seed==seed)]
            if h.empty: continue
            paired=g[['sample_id','subject_id','y_true','y_pred']].merge(h[['sample_id','y_true','y_pred']],on='sample_id',suffixes=('_a','_b'),validate='one_to_one')
            assert len(paired)==len(g)==len(h) and (paired.y_true_a==paired.y_true_b).all()
            # Paired subject-cluster bootstrap, conditional on fitted OOF predictions.
            yy=paired.y_true_a.to_numpy(); a=paired.y_pred_a.to_numpy(); b=paired.y_pred_b.to_numpy(); groups=paired.subject_id.to_numpy()
            idx=[np.flatnonzero(groups==v) for v in sorted(set(groups))]; rng=np.random.default_rng(int(seed)); delta=[]
            def uf1(y,p):
                cm=confusion_matrix(y,p,labels=range(len(classes))); return (2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
            for _ in range(CFG['bootstrap_reps']):
                ix=np.concatenate([idx[j] for j in rng.integers(0,len(idx),len(idx))])
                if len(set(yy[ix]))==len(classes): delta.append(uf1(yy[ix],a[ix])-uf1(yy[ix],b[ix]))
            lo,hi=np.quantile(delta,[.025,.975]) if delta else (None,None)
            comparisons.append({'seed':seed,'reference':'R3D_Fuzzy','comparison':other,'UF1_delta':uf1(yy,a)-uf1(yy,b),'CI_low':lo,'CI_high':hi,'valid_reps':len(delta)})
    save_csv(run/'calibration.csv',pd.DataFrame(calibration,columns=['model','seed','ECE_10_bins','multiclass_Brier','NLL']))
    save_csv(run/'paired_ablation.csv',pd.DataFrame(comparisons,columns=['seed','reference','comparison','UF1_delta','CI_low','CI_high','valid_reps']))
    hist=pd.read_csv(run/'training_history.csv')
    if len(hist):
        fig,ax=plt.subplots(figsize=(8,5))
        for name,g in hist.groupby('model'): g.groupby('epoch').train_loss.mean().plot(ax=ax,label=name)
        ax.set(xlabel='Epoch',ylabel='Mean training loss across folds',title='Training loss (not held-out validation)'); ax.legend(); fig.tight_layout()
        for suffix in ['png','pdf']: fig.savefig(run/'figures'/('training_curves.'+suffix),dpi=CFG['figure_dpi'])
        plt.close(fig)
    save_json(run/'method_scope.json',{'backbone':'frozen R3D-18 Kinetics400','fuzzy_head':'experimental Gaussian memberships and normalized product rule firing; not verified professor architecture','ablation':'fixed membership parameters, mean membership instead of product rules, matched projection MLP comparator','evaluation':'subject-independent fixed-config LOSO; bootstrap intervals conditional on predictions; no external validation','calibration':'uncalibrated OOF probability diagnostics; SVM decision scores excluded'})

def one_fold(model_name, seed, sub, tr, te, X,y,manifest, classes, run):
    folder=run/'folds'/model_name/f'seed_{seed}'/sub; folder.mkdir(parents=True,exist_ok=True)
    identity=hash_obj([run.name,model_name,seed,sub,[manifest[i]['sample_id'] for i in tr],[manifest[i]['sample_id'] for i in te]])
    if CFG['resume'] and valid_commit(folder,identity): return pd.read_csv(folder/'predictions.csv',float_precision='round_trip'),True
    Xtr,Xte=X[tr],X[te]; ytr=y[tr]; k=len(classes); hist=[]; prob=None; decision=None
    if model_name=='R3D_Linear':
        pred,prob,decision,hist,artifacts=train_linear(Xtr,ytr,Xte,k,folder,identity,seed)
    elif model_name in {'R3D_MLP','R3D_Fuzzy','R3D_Fuzzy_Fixed','R3D_Fuzzy_NoRules'}:
        pred,prob,decision,hist,artifacts=train_fuzzy(model_name,Xtr,ytr,Xte,k,folder,identity,seed)
    else:
        if model_name=='Majority': model=DummyClassifier(strategy='most_frequent')
        elif model_name=='R3D_LogReg': model=make_pipeline(StandardScaler(),LogisticRegression(C=CFG['logreg_C'],max_iter=2000,random_state=seed))
        elif model_name=='R3D_SVM': model=make_pipeline(StandardScaler(),SVC(C=CFG['svm_C'],kernel='rbf',probability=False,decision_function_shape='ovr',random_state=seed))
        else: raise ValueError(model_name)
        model.fit(Xtr,ytr); pred=model.predict(Xte)
        if hasattr(model,'predict_proba'):
            prob=np.zeros((len(te),k)); prob[:,model.classes_.astype(int)]=model.predict_proba(Xte)
        elif hasattr(model,'decision_function'): decision=model.decision_function(Xte)
        save_joblib(folder/'model.pkl',model); artifacts=['model.pkl']
    df=pd.DataFrame({'sample_id':[manifest[i]['sample_id'] for i in te],'subject_id':sub,'model':model_name,'seed':seed,'y_true':y[te],'y_pred':pred})
    df['true_label']=[classes[int(x)] for x in df.y_true]; df['predicted_label']=[classes[int(x)] for x in df.y_pred]
    if prob is not None:
        for j,c in enumerate(classes): df['prob_'+c]=prob[:,j]
    if decision is not None and decision.ndim==2:
        for j,c in enumerate(classes): df['decision_'+c]=decision[:,j]
    save_csv(folder/'predictions.csv',df); save_csv(folder/'training_history.csv',pd.DataFrame(hist,columns=['epoch','train_loss']))
    save_json(folder/'model_meta.json',{'identity':identity,'model':model_name,'seed':seed,'test_subject':sub,'classes':classes,'backbone':'frozen R3D_18 KINETICS400_V1','train_samples':len(tr),'test_samples':len(te),'probabilities':prob is not None})
    files=artifacts+['predictions.csv','training_history.csv','model_meta.json']
    flush() # upload payload before publishing its commit marker
    save_json(folder/'complete.json',{'identity':identity,'files':{n:sha_file(folder/n) for n in files}})
    flush()
    return pd.read_csv(folder/'predictions.csv',float_precision='round_trip'),False

# Subject-cluster bootstrap; conditional on fitted out-of-fold predictions (not retraining CI).
def bootstrap(df,k,seed,reps):
    g=df.subject_id.to_numpy(); labels=sorted(set(g)); rng=np.random.default_rng(seed); idx=[np.flatnonzero(g==s) for s in labels]; ys=df.y_true.to_numpy(); ps=df.y_pred.to_numpy(); vals=[]
    for _ in range(reps):
        ii=np.concatenate([idx[j] for j in rng.integers(0,len(idx),len(idx))]); yy=ys[ii]
        if len(set(yy))!=k: continue
        cm=confusion_matrix(yy,ps[ii],labels=list(range(k))); tp=cm.diagonal(); actual=cm.sum(1); predicted=cm.sum(0); vals.append([(tp/actual).mean(),(2*tp/(actual+predicted)).mean()])
    if not vals: return {'UAR_CI_low':None,'UAR_CI_high':None,'UF1_CI_low':None,'UF1_CI_high':None,'bootstrap_valid':0}
    q=np.quantile(vals,[.025,.975],axis=0)
    return {'UAR_CI_low':q[0,0],'UAR_CI_high':q[1,0],'UF1_CI_low':q[0,1],'UF1_CI_high':q[1,1],'bootstrap_valid':len(vals)}

def run_cv(manifest,X,classes,run):
    splits,y=make_splits(manifest,classes); ids=[r['sample_id'] for r in manifest]
    save_csv(run/'cv_splits.csv',pd.DataFrame([{'fold':sub,'sample_id':ids[i],'subject_id':manifest[i]['subject_id'],'role':role} for sub,tr,te in splits for role,ix in [('train',tr),('test',te)] for i in ix]))
    total=len(splits)*len(CFG['models'])*len(CFG['seeds']); cv_start=time.monotonic(); done=0; reused=0; pieces=[]; fold_rows=[]; registry=[]
    for model in CFG['models']:
        for seed in CFG['seeds']:
            for sub,tr,te in splits:
                df,old=one_fold(model,seed,sub,tr,te,X,y,manifest,classes,run)
                if df.sample_id.tolist()!=[ids[i] for i in te] or not np.array_equal(df.y_true.to_numpy(),y[te]): raise RuntimeError('Committed fold predictions disagree with manifest')
                pieces.append(df); m,_,_=score(df.y_true,df.y_pred,len(classes)); fold_rows.append({'model':model,'seed':seed,'held_out_subject':sub,**m,'classes_present':int(df.y_true.nunique())})
                done+=1; reused+=int(old); registry.append({'model':model,'seed':seed,'subject':sub,'status':'complete','reused':old})
                save_csv(run/'experiment_registry.csv',pd.DataFrame(registry)); save_csv(run/'partial_predictions.csv',pd.concat(pieces,ignore_index=True)); save_csv(run/'partial_fold_metrics.csv',pd.DataFrame(fold_rows))
                flush(); eta=(time.monotonic()-cv_start)/done*(total-done)/60
                note('LOSO evaluation','Running',f'{done}/{total} folds; {reused} reused; {model}/{sub}; ETA {eta:.1f} min (rough)'); dashboard({'Latest fold metrics':pd.DataFrame(fold_rows[-6:]).round(4)})
    pred=pd.concat(pieces,ignore_index=True); leaderboard=[]; by_class=[]; cms=[]
    for (model,seed),df in pred.groupby(['model','seed'],sort=False):
        if len(df)!=len(ids) or set(df.sample_id)!=set(ids) or df.sample_id.duplicated().any(): raise RuntimeError('Incomplete or duplicate OOF coverage')
        m,cm,detail=score(df.y_true,df.y_pred,len(classes)); m.update(bootstrap(df,len(classes),int(seed),CFG['bootstrap_reps'])); leaderboard.append({'model':model,'seed':seed,**m})
        for j,c in enumerate(classes): by_class.append({'model':model,'seed':seed,'class':c,'precision':detail[0][j],'recall':detail[1][j],'f1':detail[2][j],'support':detail[3][j]})
        for i,a in enumerate(classes):
            for j,b in enumerate(classes): cms.append({'model':model,'seed':seed,'actual':a,'predicted':b,'count':int(cm[i,j])})
    scores=pd.DataFrame(leaderboard); cl=pd.DataFrame(by_class); cm_df=pd.DataFrame(cms)
    save_csv(run/'fold_metrics.csv',pd.DataFrame(fold_rows)); save_csv(run/'oof_predictions.csv',pred); save_csv(run/'model_comparison.csv',scores); save_csv(run/'class_metrics.csv',cl); save_csv(run/'confusion_matrices.csv',cm_df)
    hist=[]
    for p in sorted((run/'folds').glob('*/*/*/training_history.csv')):
        d=pd.read_csv(p)
        if len(d):
            d['model']=p.parts[-4]; d['seed']=p.parts[-3]; d['subject']=p.parts[-2]; hist.append(d)
    save_csv(run/'training_history.csv',pd.concat(hist,ignore_index=True) if hist else pd.DataFrame(columns=['epoch','train_loss','model','seed','subject']))
    note('LOSO evaluation','Complete',f'{done}/{total}; {reused} reused')
    return scores,cl,cm_df

def plot_results(run,scores,cm_df,classes):
    import matplotlib.pyplot as plt
    out=run/'figures'; out.mkdir(exist_ok=True)
    for (model,seed),d in cm_df.groupby(['model','seed']):
        mat=d.pivot(index='actual',columns='predicted',values='count').reindex(index=classes,columns=classes).to_numpy()
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(mat,cmap='Blues'); fig.colorbar(im,ax=ax)
        ax.set_xticks(range(len(classes)),classes,rotation=35,ha='right'); ax.set_yticks(range(len(classes)),classes); ax.set(xlabel='Predicted label',ylabel='Actual label',title=f'{model} | LOSO OOF | seed {seed}')
        for i in range(len(classes)):
            for j in range(len(classes)): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{model}_seed{seed}.png',dpi=CFG['figure_dpi']); fig.savefig(out/f'{model}_seed{seed}.pdf'); plt.close(fig)
    summary=scores.groupby('model',sort=False)[['Accuracy','UAR','UF1']].mean(); ax=summary.plot.bar(figsize=(8,4),ylim=(0,1),rot=15); ax.set_ylabel('Pooled OOF score'); ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=CFG['figure_dpi']); ax.figure.savefig(out/'model_comparison.pdf'); plt.close(ax.figure)

def sha_bundle_id(path):
    try: return read_bundle(path)[3]['bundle_id']
    except (ValueError, KeyError, OSError, zipfile.BadZipFile): return None

def export_hybrid(root, manifest, X, classes, source, feature_spec, cache, audit):
    fields = ('sample_id','subject_id','label_id','label','original_label','au_ids','onset','apex','offset','fps')
    rows = [{k:r[k] for k in fields if k in r} for r in manifest]
    out = Path(root)/'10_hybrid'; out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        save_npy(d/'features.npy', np.ascontiguousarray(X,dtype=np.float32))
        save_json(d/'manifest.json',rows)
        for n in ('audit_summary.json','class_distribution.csv','subject_distribution.csv','au_distribution.csv'):
            shutil.copyfile(audit/n,d/n)
        shutil.copyfile(cache/'sampled_frames.csv',d/'sampled_frames.csv')
        checks={f.name:sha_file(f) for f in d.iterdir()}
        info={'schema':'fmenet_hybrid_1','source':source,'feature_spec':feature_spec,'classes':classes,
              'protocol':CFG['protocol'],'shape':list(X.shape),'files':checks}
        identity=hash_obj(info); info['bundle_id']=identity
        save_json(d/'bundle.json',info)
        target=out/('CASME2_features_'+identity[:16]+'.zip')
        def write(t):
            with zipfile.ZipFile(t,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.iterdir()): z.write(f,f.name)
            with zipfile.ZipFile(t) as z:
                if z.testzip() is not None: raise ValueError('Bundle CRC error')
        if not target.is_file() or sha_bundle_id(target)!=identity:
            atomic(target,write)
    return target

def main():
    if CFG['checkpoint_every']<1 or CFG['fuzzy_dim']<1 or CFG['fuzzy_rules']<2: raise ValueError('Invalid checkpoint or fuzzy configuration')
    if not CFG['resume']: raise ValueError('For an independent fresh run change run_tag and keep resume=True; verified feature cache remains reusable.')
    if CFG['allow_cloud_processing'] is False: raise PermissionError('Cloud processing disabled by configuration.')
    if CFG['protocol']!='five_class' or not CFG['strict_integrity']: raise ValueError('This release requires the audited five-class protocol and strict integrity.')
    if CFG['dataset'] not in ADAPTERS: raise NotImplementedError(f'Adapter not implemented: {CFG["dataset"]}. Available: {list(ADAPTERS)}')
    if CFG['mode'] not in {'all','audit','features','baselines'}: raise ValueError('mode must be all, audit, features or baselines')
    if not CFG['models'] or not set(CFG['models'])<=SUPPORTED_MODELS or len(set(CFG['models']))!=len(CFG['models']): raise ValueError('Invalid or duplicate models')
    if not CFG['seeds'] or len(set(CFG['seeds']))!=len(CFG['seeds']) or CFG['epochs']<1 or CFG['bootstrap_reps']<1: raise ValueError('Invalid training configuration')
    root=open_project(); confirm_cloud(root,CFG); base=root/'02_datasets'; base.mkdir(parents=True,exist_ok=True)
    # Reuse downloaded official weights across Colab sessions.
    pretrained=root/'04_models'/'pretrained'; pretrained.mkdir(parents=True,exist_ok=True)
    torch.hub.set_dir(str(pretrained))
    torch.set_num_threads(max(1,min(int(CFG['cpu_threads']),os.cpu_count() or 1)))
    note('Drive','Ready','Private Google Drive mirror' if MIRROR else root); dashboard()
    # Verify write and readback using a tiny marker, without touching dataset files.
    probe=root/'09_logs'/'v2_storage_probe.json'; payload={'engine':ENGINE_VERSION,'time':now(),'status':'write_test'}
    save_json(probe,payload); flush()
    if MIRROR:
        with tempfile.TemporaryDirectory() as td:
            dst=Path(td)/probe.name; MIRROR.call('copyto','research:09_logs/'+probe.name,dst)
            if load_json(dst)!=payload: raise RuntimeError('Drive write/readback mismatch')
    elif load_json(probe)!=payload: raise RuntimeError('Drive write/readback mismatch')
    note('Drive storage','Verified','Write and read-back passed'); dashboard()
    if CFG['mode']=='baselines':
        return baseline_from_bundle(root)
    if MIRROR:
        if CFG['raw_zip'] or CFG['coding_file'] or CFG['dataset_dir']:
            raise ValueError('Kaggle uses the pinned Drive source; leave raw_zip, coding_file and dataset_dir empty.')
        raw=root/'02_datasets'/'CASME_II'/'raw'/'CASME2_RAW.zip'
        coding=root/'02_datasets'/'CASME_II'/'annotations'/'CASME2-coding-20140508.xlsx'
        if not coding.is_file(): raise FileNotFoundError('Verified coding spreadsheet missing from mirror.')
    else: raw,coding=locate_dataset(root,root,CFG)
    note('Dataset discovery','Ready',f'RAW: {raw} | Coding: {coding}'); dashboard()
    save_json(root/'09_logs'/'dataset_location.json',{'raw_zip':str(raw),'coding_file':str(coding),'time':now()})
    versions={p:md.version(p) for p in ['torch','torchvision','numpy','pandas','scikit-learn','Pillow','joblib','xlrd','openpyxl']}
    note('Source fingerprint','Running','Checking pinned archive SHA-256 and local coding file'); dashboard()
    archive_digest=MIRROR.source_metadata['archive'].get('sha256Checksum') if MIRROR else sha_file(raw)
    if not archive_digest: raise RuntimeError('Original archive SHA-256 unavailable; cannot reuse audit safely.')
    source={'archive_sha256':archive_digest,'coding_sha256':sha_file(coding),'protocol':CFG['protocol'],'strict_integrity':CFG['strict_integrity'],'adapter_version':VERSION,'pillow':versions['Pillow'],'pandas':versions['pandas'],'xlrd':versions['xlrd'],'openpyxl':versions['openpyxl']}
    note('Source fingerprint','Complete',source['archive_sha256'][:16]+'…')
    pinned = root/'06_results/dataset_audit/CASME2/f99e92098a8ea4323fb2c1a0'
    if source['archive_sha256']!='98669050698d1696f4e7106c5c586ee9d1078f689a097bb830ac6d9ce7c55acb' or source['coding_sha256']!='cc45b6cb428c97f3ce2902a79f90a623c38563ea676c7ae4dcabdff889939f27':
        raise ValueError('Input digest differs from the verified Drive audit.')
    # Reader versions need not match to consume an already verified frozen audit.
    if not CFG['force_audit'] and (pinned/'audit_complete.json').is_file():
        previous=load_json(pinned/'audit_complete.json')['source']
        if hash_obj(previous)[:24]==pinned.name and all(source[k]==previous[k] for k in ('archive_sha256','coding_sha256','protocol','strict_integrity','adapter_version')) and sha_file(pinned/'manifest.json')=='c19e2ad5f405de89a3c00899e62c517192b724a116284cec2fafd5cedcce1535':
            source=previous
    key=hash_obj(source)[:24]; audit=root/'06_results'/'dataset_audit'/'CASME2'/key; audit.mkdir(parents=True,exist_ok=True)
    save_json(audit/'source.json',source)
    note('Audit reports','Ready',audit)
    # Copy the large ZIP only if a new audit or missing features actually need it.
    # Stream disk-to-disk, not through browser memory; no extraction to Drive.
    local=raw if MIRROR is not None else Path(tempfile.gettempdir())/'FuzzyMENet_cache'/(source['archive_sha256']+'.zip')
    local_ready=False
    def local_archive():
        nonlocal local_ready
        if local_ready: return local
        if MIRROR:
            if not local.is_file() or sha_file(local)!=source['archive_sha256']:
                if shutil.disk_usage(root).free < int(MIRROR.source_metadata['archive']['size'])+512*1024**2: raise OSError('Insufficient temporary disk space for verified archive.')
                note('RAW archive','Downloading','Private 6.37 GiB archive; needed only for missing features or audit'); dashboard()
                if local.exists(): local.unlink()
                local.parent.mkdir(parents=True,exist_ok=True)
                MIRROR.call('copyto','research:02_datasets/CASME_II/raw/CASME2_RAW.zip',local,'--checksum',live=True)
                if sha_file(local)!=source['archive_sha256']: raise RuntimeError('Downloaded archive SHA-256 mismatch')
            local_ready=True; note('Runtime archive','Verified','Local SHA-256 matches pinned source'); dashboard(); return local
        local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists() or sha_file(local)!=source['archive_sha256']:
            if shutil.disk_usage(local.parent).free < raw.stat().st_size + 512*1024**2:
                raise OSError('Insufficient Colab temporary disk space for the RAW ZIP. Free local runtime space, then rerun.')
            note('Runtime archive','Copying',f'{raw.stat().st_size/1024**3:.2f} GiB from Drive to runtime disk'); dashboard()
            atomic(local,lambda t: shutil.copyfile(raw,t))
            if sha_file(local)!=source['archive_sha256']: raise RuntimeError('Local archive checksum mismatch')
        local_ready=True
        note('Runtime archive','Ready','Verified local copy; originals remain in Drive')
        return local
    adapter=ADAPTERS[CFG['dataset']](local,coding,CFG['protocol']); classes=adapter.classes
    audit_files=['manifest.json','audit_summary.json','annotation_inventory.csv','dataset_manifest.csv','excluded_samples.csv','class_distribution.csv','subject_distribution.csv','au_distribution.csv','unmatched_frame_folders.csv','unindexed_images.csv']
    try:
        marker=load_json(audit/'audit_complete.json'); good=marker['source']==source and set(marker['files'])==set(audit_files) and all(sha_file(audit/n)==v for n,v in marker['files'].items())
    except Exception: good=False
    if good and not CFG['force_audit']:
        manifest=load_json(audit/'manifest.json'); info=load_json(audit/'audit_summary.json')
    else:
        (audit/'audit_complete.json').unlink(missing_ok=True)
        note('Archive integrity','Running','Full ZIP CRC check on runtime copy'); dashboard()
        validate_zip(local_archive(),'raw')
        note('Archive integrity','Complete','All ZIP members passed CRC verification')
        manifest,info=adapter.audit(audit)
        save_json(audit/'audit_complete.json',{'source':source,'files':{n:sha_file(audit/n) for n in audit_files}})
    check_cohort(manifest,classes)
    flush()
    note('Dataset audit','Complete',f'{info["included"]} included clips / {info["subjects"]} subjects; {info["integrity_errors_in_protocol"]} selected integrity errors')
    note('Protocol','Verified','Exact audited sample IDs, subjects and five-class labels')
    tables={'Dataset summary':pd.DataFrame([info]).drop(columns=['class_counts','original_label_counts']), 'Class distribution':pd.read_csv(audit/'class_distribution.csv'), 'Original annotation labels':pd.DataFrame([{'label':k,'samples':v} for k,v in info['original_label_counts'].items()])}
    if CFG['mode']=='audit': dashboard(tables,f'Audit files: {audit}'); return
    # Validate the full LOSO design before expensive GPU feature extraction.
    make_splits(manifest,classes)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if MIRROR and CFG['require_two_gpus_on_kaggle'] and torch.cuda.device_count()!=2: raise RuntimeError('Enable Kaggle T4 x2 before running.')
    if CFG['require_gpu'] and device.type!='cuda': raise RuntimeError('GPU required: select Colab GPU runtime or set require_gpu=False for CPU testing')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    names=compute_devices()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    if device.type=='cuda': torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    note('GPU','Ready',names or 'CPU'); dashboard(tables)
    feature_spec={'audit':sha_file(audit/'manifest.json'),'frames':CFG['frames'],'sampling':CFG['sampling'],'weights':'R3D_18_Weights.KINETICS400_V1','transform':'official_weights_transforms','precision':'float32','versions':versions,'version':VERSION,'device_type':device.type,'gpu_name':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}
    feature_key=hash_obj(feature_spec)[:24]; cache=base/'cache'/'CASME2'/feature_key; cache.mkdir(parents=True,exist_ok=True); save_json(cache/'feature_config.json',feature_spec)
    X=features(manifest,local_archive,cache,device)
    # Preserve frame selection for reproducibility, no raw face images exported.
    save_csv(cache/'sampled_frames.csv',pd.DataFrame([{'sample_id':r['sample_id'],'frame_ids':json.dumps(choose_frames(r,CFG['frames'],CFG['sampling']))} for r in manifest]))
    if CFG['export_bundle'] or CFG['mode']=='features':
        target=export_hybrid(root,manifest,X,classes,source,feature_spec,cache,audit)
        note('Portable feature bundle','Complete',target)
    if CFG['mode']=='features':
        dashboard(tables,f'Feature bundle saved: {target}\nSet mode=baselines to train in Colab without re-reading RAW, or use the optional local notebook.'); return
    exp={k:CFG[k] for k in ['dataset','protocol','models','seeds','epochs','lr','weight_decay','svm_C','logreg_C','bootstrap_reps']}
    exp.update(feature_key=feature_key,feature_matrix_sha256=hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),version=VERSION,versions=versions,evaluation='fixed hyperparameters; pooled LOSO OOF; no test tuning',classes=classes,manifest_sha256=sha_file(audit/'manifest.json'))
    return finish_baselines(root,manifest,X,classes,exp,tables,{'python':sys.version,'versions':versions,'device':str(device),'gpu':names,'cuda':torch.version.cuda,'source':source,'created_or_resumed':now(),'audit_path':str(audit),'cache_path':str(cache)})

def read_bundle(path):
    required={'features.npy','manifest.json','audit_summary.json','class_distribution.csv','subject_distribution.csv','au_distribution.csv','sampled_frames.csv'}
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!=required|{'bundle.json'}: raise ValueError('Unexpected bundle contents')
        if sum(x.file_size for x in z.infolist())>100*1024**2: raise ValueError('Unexpected bundle size')
        meta=json.loads(z.read('bundle.json'))
        identity=meta.pop('bundle_id')
        if meta['schema']!='fmenet_hybrid_1' or hash_obj(meta)!=identity: raise ValueError('Bundle identity mismatch')
        if set(meta['files'])!=required: raise ValueError('Bundle checksum list mismatch')
        contents={n:z.read(n) for n in required}
        if any(hashlib.sha256(b).hexdigest()!=meta['files'][n] for n,b in contents.items()): raise ValueError('Bundle checksum mismatch')
    X=np.load(io.BytesIO(contents['features.npy']),allow_pickle=False)
    rows=json.loads(contents['manifest.json']); classes=meta['classes']
    if classes!=protocol_spec(meta['protocol'])[0]: raise ValueError('Incompatible classes')
    if X.dtype!=np.float32 or X.shape!=(len(rows),512) or list(X.shape)!=meta['shape'] or not np.isfinite(X).all(): raise ValueError('Invalid feature matrix')
    if len({r['sample_id'] for r in rows})!=len(rows): raise ValueError('Duplicate sample IDs')
    if any(not isinstance(r['label_id'],int) or not 0<=r['label_id']<len(classes) or classes[r['label_id']]!=r['label'] for r in rows): raise ValueError('Invalid label mapping')
    audit=json.loads(contents['audit_summary.json'])
    if audit['included']!=len(rows) or audit['subjects']!=len({r['subject_id'] for r in rows}) or audit['integrity_errors_in_protocol']!=0: raise ValueError('Audit/feature mismatch or integrity errors')
    check_cohort(rows,classes)
    make_splits(rows,classes)
    meta['bundle_id']=identity
    return X,rows,classes,meta,contents


def baseline_from_bundle(root):
    # Explicit optional fast path: no RAW ZIP read or GPU required.
    candidates=[Path(CFG['bundle'])] if CFG['bundle'] else sorted((root/'10_hybrid').glob('CASME2_features_*.zip'))
    if len(candidates)!=1:
        raise ValueError(f'Select one verified feature bundle using CFG bundle. Found: {candidates}')
    X,manifest,classes,meta,contents=read_bundle(candidates[0])
    if meta['protocol']!=CFG['protocol']:
        raise ValueError('Bundle protocol differs from CFG protocol. Select the matching protocol/bundle.')
    spec=meta['feature_spec']
    if meta['source'].get('archive_sha256') != '98669050698d1696f4e7106c5c586ee9d1078f689a097bb830ac6d9ce7c55acb' or meta['source'].get('coding_sha256') != 'cc45b6cb428c97f3ce2902a79f90a623c38563ea676c7ae4dcabdff889939f27' or spec.get('audit') != 'c19e2ad5f405de89a3c00899e62c517192b724a116284cec2fafd5cedcce1535':
        raise ValueError('Bundle source or frame manifest differs from the verified audit.')
    if spec['frames']!=CFG['frames'] or spec['sampling']!=CFG['sampling'] or spec['version']!=VERSION or spec['weights']!='R3D_18_Weights.KINETICS400_V1':
        raise ValueError('Feature bundle configuration is incompatible with this notebook.')
    versions={p:md.version(p) for p in ['torch','torchvision','numpy','pandas','scikit-learn','Pillow','joblib','xlrd','openpyxl']}
    exp={k:CFG[k] for k in ['dataset','protocol','models','seeds','epochs','lr','weight_decay','svm_C','logreg_C','bootstrap_reps']}
    exp.update(feature_key=hash_obj(spec)[:24],feature_matrix_sha256=hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest(),version=VERSION,versions=versions,evaluation='fixed hyperparameters; pooled LOSO OOF; no test tuning',classes=classes,manifest_sha256=spec['audit'])
    note('Portable feature bundle','Verified',f'{len(X)} clips × 512; {candidates[0]}'); dashboard()
    tables={'Class distribution':pd.read_csv(io.BytesIO(contents['class_distribution.csv'])),'Subject distribution':pd.read_csv(io.BytesIO(contents['subject_distribution.csv']))}
    return finish_baselines(root,manifest,X,classes,exp,tables,{'python':sys.version,'versions':versions,'device':'CPU','source':meta['source'],'bundle_id':meta['bundle_id'],'bundle_path':str(candidates[0]),'created_or_resumed':now()})

def finish_baselines(root,manifest,X,classes,exp,tables,environment):
    exp.update(engine=ENGINE_VERSION,run_tag=CFG['run_tag'],fuzzy_dim=CFG['fuzzy_dim'],fuzzy_rules=CFG['fuzzy_rules'],fuzzy_lr=CFG['fuzzy_lr'])
    run=root/'05_experiments'/'CASME2'/('D02_'+hash_obj(exp)[:24]); run.mkdir(parents=True,exist_ok=True)
    # Completed runs are immutable. A mismatching completion marker is an audit issue,
    # not authorization to overwrite final results or remove the marker.
    marker=run/'run_complete.json'
    if marker.exists():
        receipt=load_json(marker)
        if receipt.get('status')!='complete' or receipt.get('config_hash')!=hash_obj(exp):
            raise RuntimeError('Completion marker invalid. Preserve run and audit independently.')
        checks=receipt.get('files',{})
        required={'oof_predictions.csv','model_comparison.csv','class_metrics.csv','fold_metrics.csv','cv_splits.csv','confusion_matrices.csv','training_history.csv','calibration.csv','paired_ablation.csv','method_scope.json','features.pkl'}
        if set(checks)!=required or any(not (run/n).is_file() or sha_file(run/n)!=h for n,h in checks.items()):
            raise RuntimeError('Completed run has mismatching artifacts. Preserve it; use independent AI audit or a new run_tag.')
        note('LOSO evaluation','Complete','Verified existing finalized run; no retraining or overwrite')
        tables['Model comparison — pooled held-out predictions']=pd.read_csv(run/'model_comparison.csv').sort_values(['UF1','UAR'],ascending=False).round(4)
        dashboard(tables,f'Existing finalized run preserved: {run}')
        return run
    save_json(run/'config.json',exp); save_json(run/'environment.json',environment)
    try:
        save_joblib(run/'features.pkl',{'features':X,'sample_ids':[r['sample_id'] for r in manifest],'feature_key':exp['feature_key']}); flush()
        scores,cl,cm=run_cv(manifest,X,classes,run); plot_results(run,scores,cm,classes)
        extra_analysis(run,scores,classes)
        if MIRROR is not None:
            for fig in (run/'figures').iterdir(): MIRROR.track(fig)
        flush()
        note('Exports','Complete',run); save_csv(run/'execution_log.csv',pd.DataFrame(LOG))
        flush()
        save_json(run/'run_complete.json',{'status':'complete','config_hash':hash_obj(exp),'time':now(),'files':{n:sha_file(run/n) for n in ['oof_predictions.csv','model_comparison.csv','class_metrics.csv','fold_metrics.csv','cv_splits.csv','confusion_matrices.csv','training_history.csv','calibration.csv','paired_ablation.csv','method_scope.json','features.pkl']}})
        tables['Model comparison — pooled held-out predictions']=scores.sort_values(['UF1','UAR'],ascending=False).round(4)
        tables['Per-class results']=cl.round(4)
        artifact_rows=[]
        for label,pattern in [('Classical models and scalers','folds/**/*.pkl'),('Neural weights','folds/**/*.pth'),('Training checkpoints','folds/**/*.pt'),('CSV result tables','*.csv'),('Publication figures','figures/*')]:
            files=[p for p in run.glob(pattern) if p.is_file()]
            artifact_rows.append({'Artifact':label,'Files':len(files),'MiB':round(sum(p.stat().st_size for p in files)/1024**2,3)})
        artifacts=pd.DataFrame(artifact_rows); save_csv(run/'artifact_inventory.csv',artifacts)
        tables['Saved artifacts']=artifacts
        dashboard(tables,f'Run directory: {run}\nAll heads trained on CPU, using frozen R3D features. Experimental Gaussian fuzzy head; not a verified reproduction of the professor’s architecture. No external dataset evaluation.')
        if CFG['show_figures']:
            from IPython.display import Image as DisplayImage
            try: display(DisplayImage(filename=str(run/'figures'/'model_comparison.png'),width=750))
            except Exception as e: print('Figure preview unavailable; saved files retained:', e)
        if MIRROR is not None:
            for fig in (run/'figures').iterdir(): MIRROR.track(fig)
        flush()
        print('Drive synchronization complete.' if MIRROR else 'Mounted Drive exports complete.')
        return run
    except BaseException as e:
        note('Execution','Interrupted/error',str(e)); save_csv(run/'execution_log.csv',pd.DataFrame(LOG)); save_json(run/'last_error.json',{'time':now(),'error':repr(e),'traceback':traceback.format_exc()}); dashboard(message=f'Rerun same cell after resolving error. Run: {run}'); raise

if __name__=='__main__':
    try:
        main()
        flush()
    except BaseException as exc:
        note('Execution','Stopped',str(exc))
        logdir=Path(CFG['root'])/'09_logs'
        location='Drive not mounted or permission not confirmed'
        if CLOUD_OK:
            try:
                save_json(logdir/'last_error.json',{'time':now(),'error':repr(exc),'traceback':traceback.format_exc(),'stages':list(STATUS.values())})
                save_csv(logdir/'latest_execution_log.csv',pd.DataFrame(LOG)); location=str(logdir/'last_error.json')
            except Exception as log_exc: location=f'Could not save error log: {log_exc}'
        if CLOUD_OK: flush()
        dashboard(message=f'Stopped: {exc}\nError report: {location}\nCorrect the issue and rerun the same cell. Completed valid artifacts are retained.')
        raise

