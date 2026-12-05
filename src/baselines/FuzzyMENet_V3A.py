# FuzzyMENet V3-A | ONE executable cell | CPU | Kaggle / Colab
# Exploratory frozen-feature study; not the professor's exact architecture.
print('[START] FuzzyMENet V3-A — CPU', flush=True)
CFG = {
    'project_id': 'YOUR_PRIVATE_PROJECT_FOLDER_ID',
    'run_id': 'YOUR_VERIFIED_V2_RUN_FOLDER_ID',
    'owner': 'YOUR_AUTHORIZED_DRIVE_OWNER_EMAIL',
    'tag': 'v3a_pilot_01',
    'seeds': [42],  # confirmatory robustness run: change to [42, 43, 44, 45, 46]
    'epochs': 50, 'lr': 0.001, 'weight_decay': 0.01,
    'fuzzy_dim': 16, 'fuzzy_rules': 12,
    'cpu_threads': 1, 'bootstrap_reps': 1000,
    'models': ['Linear_CE','Linear_WCE','MLP_CE','MLP_WCE',
               'Fuzzy_CE','Fuzzy_WCE','Fuzzy_MeanLog_WCE','Fuzzy_NoRules_WCE'],
    'trust_verified_v2_pickle': True, # only the exact pinned, self-generated V2 artifact
    'figure_dpi': 300,
}
import io, json, hashlib, time, uuid, zipfile, random, platform, sys
from datetime import datetime, timezone
import numpy as np, pandas as pd, requests, torch, joblib, sklearn
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef, confusion_matrix
from IPython.display import display, clear_output, Markdown
import matplotlib.pyplot as plt
CLASSES=['happiness','disgust','repression','surprise','others']
PINNED={
 'features.pkl':'785d71b4820709de6ae8d962fa094293394821a6d43eff234755050998a3c9f8',
 'oof_predictions.csv':'2debb677c505df6c9f672bde5595479fc9ee61b0ca891c99eca92457b6e4cf59',
 'cv_splits.csv':'b4b0a00cf956a687660e7fcb284397d1ab1fc1938a6990a1c77b4c56b2cf5583',
 'model_comparison.csv':'5ba1342ab6fdbad73b75a4784dca9b0b3784b71fc603d8342f3d075489e747a8',
}
VERSION='V3A_1.0.0'
def sha(b): return hashlib.sha256(b).hexdigest()
def encode(o): return json.dumps(o,indent=2,sort_keys=True,allow_nan=False).encode()
def csv_bytes(d): return d.to_csv(index=False).encode()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def now(): return datetime.now(timezone.utc).isoformat()
class Drive:
    base='https://www.googleapis.com/drive/v3'
    def __init__(self,secrets):
        self.secrets=secrets; self.s=requests.Session(); self.refresh()
        check(self.get('/about',fields='user(emailAddress)')['user']['emailAddress']==CFG['owner'],'Wrong Drive owner')
    def refresh(self):
        t=json.loads(self.secrets.get_secret('FMENET_DRIVE_TOKEN'))
        r=requests.post('https://oauth2.googleapis.com/token',data={'client_id':self.secrets.get_secret('FMENET_DRIVE_CLIENT_ID'),'client_secret':self.secrets.get_secret('FMENET_DRIVE_CLIENT_SECRET'),'refresh_token':t['refresh_token'],'grant_type':'refresh_token'},timeout=60)
        if r.status_code!=200: raise RuntimeError(f'Drive token refresh HTTP {r.status_code}')
        self.s.headers.update(Authorization='Bearer '+r.json()['access_token'])
    def request(self,method,url,**kw):
        r=self.s.request(method,url,timeout=90,**kw)
        if r.status_code==401:
            self.refresh(); r=self.s.request(method,url,timeout=90,**kw)
        if not r.ok: raise RuntimeError(f'Drive {method} HTTP {r.status_code}')
        return r
    def get(self,path,**params): return self.request('GET',self.base+path,params=params).json()
    def private(self,id):
        m=self.get('/files/'+id,fields='id,name,parents,permissions(type,role)')
        check('permissions' in m and not any(p['type'] in ('anyone','domain','group') for p in m['permissions']), 'Cannot verify restricted access: '+m.get('name',id))
        return m
    def children(self,id):
        files=[]; token=None
        while True:
            p={'q':f"'{id}' in parents and trashed=false",'fields':'nextPageToken,files(id,name,mimeType,sha256Checksum,modifiedTime,size)','pageSize':1000}
            if token: p['pageToken']=token
            r=self.get('/files',**p); files.extend(r.get('files',[])); token=r.get('nextPageToken')
            if not token: return files
    def named(self,parent,name):
        matches=[f for f in self.children(parent) if f['name']==name]
        check(len(matches)<=1,'Duplicate Drive name: '+name)
        return matches[0] if matches else None
    def read(self,id): return self.request('GET',self.base+'/files/'+id,params={'alt':'media'}).content
    def folder(self,parent,name):
        f=self.named(parent,name)
        if f is None:
            f=self.request('POST',self.base+'/files',json={'name':name,'mimeType':'application/vnd.google-apps.folder','parents':[parent]},params={'fields':'id,name,mimeType'}).json()
        check(f['mimeType']=='application/vnd.google-apps.folder','Folder name collision'); self.private(f['id']); return f['id']
    def put(self,parent,name,data):
        existing=self.named(parent,name)
        if existing:
            self.private(existing['id'])
            check(self.read(existing['id'])==data,'Existing audit artifact differs; use new tag: '+name)
            return existing['id']
        # multipart/related, not form-data
        boundary='fmenet_'+uuid.uuid4().hex
        meta=encode({'name':name,'parents':[parent]})
        body=(f'--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n'.encode()+meta+f'\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()+data+f'\r\n--{boundary}--\r\n'.encode())
        result=self.request('POST','https://www.googleapis.com/upload/drive/v3/files',params={'uploadType':'multipart','fields':'id,name'},data=body,headers={'Content-Type':'multipart/related; boundary='+boundary}).json()
        self.private(result['id']); check(self.read(result['id'])==data,'Drive write/read-back mismatch: '+name); return result['id']

# Source: exact V2 artifact, fixed cohort and fold manifest. No raw images or external AI.
def load_source(data):
    for n,h in PINNED.items(): check(sha(data[n])==h,'Source SHA mismatch: '+n)
    check(CFG['trust_verified_v2_pickle'],'Trusted V2 joblib load not authorized')
    # Pickle can execute code; only load the exact pinned artifact generated by this project.
    pack=joblib.load(io.BytesIO(data['features.pkl']))
    X=np.asarray(pack['features'],dtype=np.float32); ids=list(pack['sample_ids'])
    check(X.shape==(246,512) and len(ids)==len(set(ids))==246 and np.isfinite(X).all(),'Feature shape/identity invalid')
    oof=pd.read_csv(io.BytesIO(data['oof_predictions.csv'])); splits=pd.read_csv(io.BytesIO(data['cv_splits.csv']))
    ref=oof.query("model=='Majority' and seed==42").set_index('sample_id')
    check(ref.index.is_unique and set(ref.index)==set(ids),'Cohort mismatch')
    ref=ref.loc[ids]; y=ref.y_true.to_numpy(dtype=int); g=ref.subject_id.to_numpy()
    check(pd.Series(y).value_counts().to_dict()=={0:32,1:63,2:27,3:25,4:99} and len(set(g))==26,'Wrong cohort')
    check(set(splits.fold)==set(g),'Wrong split subjects')
    for sub,d in splits.groupby('fold'):
        check(len(d)==246 and d.sample_id.is_unique and set(d.sample_id)==set(ids),'Split coverage mismatch')
        q=ref.loc[d.sample_id]
        check(np.array_equal(q.subject_id,d.subject_id) and np.array_equal(d.role,d.subject_id.map(lambda s:'test' if s==sub else 'train')),'Split leakage/mismatch')
    return X,np.array(ids),y,g,oof,pd.read_csv(io.BytesIO(data['model_comparison.csv']))

class Head(nn.Module):
    def __init__(self,name):
        super().__init__(); self.name=name; d,r=CFG['fuzzy_dim'],CFG['fuzzy_rules']
        if name.startswith('Linear'): self.out=nn.Linear(512,5); return
        self.proj=nn.Linear(512,d)
        if name.startswith('MLP'): self.out=nn.Sequential(nn.Linear(d,r),nn.Tanh(),nn.Linear(r,5)); return
        self.centers=nn.Parameter(torch.linspace(-1,1,r)[:,None].repeat(1,d)+0.05*torch.randn(r,d))
        self.raw_width=nn.Parameter(torch.zeros(r,d)); self.out=nn.Linear(r,5)
    def activations(self,x):
        z=torch.tanh(self.proj(x)); width=nn.functional.softplus(self.raw_width)+0.1
        log_mu=-0.5*((z[:,None,:]-self.centers[None,:,:])/width[None,:,:]).square()
        if 'NoRules' in self.name: return log_mu.exp().mean(-1)
        if 'MeanLog' in self.name: return torch.softmax(log_mu.mean(-1),dim=1)
        return torch.softmax(log_mu.sum(-1),dim=1)
    def forward(self,x):
        if self.name.startswith('Linear'): return self.out(x)
        if self.name.startswith('MLP'): return self.out(torch.tanh(self.proj(x)))
        return self.out(self.activations(x))

def binary(obj,kind):
    b=io.BytesIO()
    if kind=='torch': torch.save(obj,b)
    else: joblib.dump(obj,b,compress=3)
    return b.getvalue()

def zip_payload(payload):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for n,v in sorted(payload.items()):
            info=zipfile.ZipInfo(n,date_time=(2020,1,1,0,0,0)); info.compress_type=zipfile.ZIP_DEFLATED; z.writestr(info,v)
    return b.getvalue()

def unpack_fold(blob,identity):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names=set(z.namelist()); marker=json.loads(z.read('commit.json'))
        check(marker['identity']==identity,'Fold identity mismatch')
        required={'predictions.csv','training_history.csv','rule_diagnostics.csv','model.pth','scaler.pkl','latest.pt','model_meta.json'}
        check(set(marker['files'])==required and names==required|{'commit.json'},'Missing fold artifacts')
        for n,h in marker['files'].items(): check(sha(z.read(n))==h,'Fold checksum mismatch '+n)
        return tuple(pd.read_csv(io.BytesIO(z.read(n))) for n in ['predictions.csv','training_history.csv','rule_diagnostics.csv'])

def fit_fold(name,seed,sub,X,ids,y,g,identity):
    tr=g!=sub; te=~tr; check(not set(g[tr])&set(g[te]),'Subject overlap')
    scaler=StandardScaler().fit(X[tr]); a=torch.tensor(scaler.transform(X[tr]),dtype=torch.float32); b=torch.tensor(y[tr],dtype=torch.long)
    t=torch.tensor(scaler.transform(X[te]),dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model=Head(name); opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    counts=np.bincount(y[tr],minlength=5); check(np.all(counts>0),'Training class missing')
    weights=torch.tensor(len(b)/(5*counts),dtype=torch.float32) if name.endswith('WCE') else None
    hist=[]
    for ep in range(1,CFG['epochs']+1):
        opt.zero_grad(); loss=nn.functional.cross_entropy(model(a),b,weight=weights); check(torch.isfinite(loss).item(),'Nonfinite loss'); loss.backward(); opt.step()
        hist.append(dict(model=name,seed=seed,subject=sub,epoch=ep,train_loss=float(loss.detach())))
    model.eval(); rules=[]
    with torch.no_grad():
        prob=model(t).softmax(1).numpy(); check(np.isfinite(prob).all(),'Nonfinite predictions')
        if name.startswith('Fuzzy'):
            act=model.activations(a); normalized=act/act.sum(1,keepdim=True).clamp_min(1e-12)
            usage=normalized.mean(0).numpy(); winners=normalized.argmax(1).bincount(minlength=CFG['fuzzy_rules']).numpy()/len(a)
            ent=-(normalized*normalized.clamp_min(1e-12).log()).sum(1).mean().item()/np.log(CFG['fuzzy_rules'])
            for j in range(len(usage)):
                rules.append(dict(model=name,seed=seed,subject=sub,rule=j,train_mean_usage=float(usage[j]),train_winner_fraction=float(winners[j]),train_mean_normalized_entropy=float(ent),mean_width=float((nn.functional.softplus(model.raw_width[j])+0.1).mean()),center_norm=float(model.centers[j].norm())))
    pred=pd.DataFrame(dict(sample_id=ids[te],subject_id=g[te],model=name,seed=seed,y_true=y[te],y_pred=prob.argmax(1)))
    for j,c in enumerate(CLASSES): pred['prob_'+c]=prob[:,j]
    rulecols=['model','seed','subject','rule','train_mean_usage','train_winner_fraction','train_mean_normalized_entropy','mean_width','center_norm']
    meta=dict(identity=identity,model=name,seed=seed,held_out_subject=sub,train_counts=counts.tolist(),class_weights=None if weights is None else weights.tolist(),train_n=int(tr.sum()),test_n=int(te.sum()),classes=CLASSES,architecture=dict(dim=CFG['fuzzy_dim'],rules=CFG['fuzzy_rules']))
    payload={'predictions.csv':csv_bytes(pred),'training_history.csv':csv_bytes(pd.DataFrame(hist)),'rule_diagnostics.csv':csv_bytes(pd.DataFrame(rules,columns=rulecols)), 'model.pth':binary({'state_dict':model.state_dict(),'meta':meta},'torch'),'scaler.pkl':binary(scaler,'joblib'),'latest.pt':binary({'state_dict':model.state_dict(),'optimizer':opt.state_dict(),'epoch':CFG['epochs'],'identity':identity,'rng':torch.get_rng_state()},'torch'),'model_meta.json':encode(meta)}
    payload['commit.json']=encode({'identity':identity,'files':{n:sha(v) for n,v in payload.items()}})
    return zip_payload(payload)

def metric(d):
    y,p=d.y_true,d.y_pred; pr,rc,f1,s=precision_recall_fscore_support(y,p,labels=range(5),zero_division=0); present=s>0
    return dict(Accuracy=accuracy_score(y,p),UAR=rc[present].mean(),UF1=f1[present].mean(),MCC=matthews_corrcoef(y,p) if len(set(y)|set(p))>1 else 0.,N=len(d))

def validate_fold(d,ids,y,g,sub,name,seed):
    mask=g==sub; check(d.sample_id.tolist()==ids[mask].tolist() and np.array_equal(d.y_true,y[mask]) and set(d.subject_id)=={sub} and set(d.model)=={name} and set(d.seed)=={seed},'Fold predictions mismatch')
    p=d[['prob_'+c for c in CLASSES]].to_numpy(); check(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5) and np.array_equal(p.argmax(1),d.y_pred),'Invalid probabilities')

def compare(pred,old,ids,y,g):
    # Prespecified matched comparisons, paired subject-cluster bootstrap conditional on OOF predictions.
    groups=[np.flatnonzero(g==s) for s in sorted(set(g))]; rng=np.random.default_rng(2026)
    draws=[np.concatenate([groups[j] for j in rng.integers(0,len(groups),len(groups))]) for _ in range(CFG['bootstrap_reps'])]
    draws=[ix for ix in draws if len(set(y[ix]))==5]
    def uf(yy,pp):
        cm=np.bincount(5*yy+pp,minlength=25).reshape(5,5); return np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))
    pairs=[('Linear_WCE','Linear_CE'),('MLP_WCE','MLP_CE'),('Fuzzy_WCE','Fuzzy_CE'),('Fuzzy_WCE','MLP_WCE'),('Fuzzy_MeanLog_WCE','Fuzzy_WCE'),('Fuzzy_NoRules_WCE','Fuzzy_WCE'),('Fuzzy_MeanLog_WCE','Linear_WCE'),('Fuzzy_WCE','V2_R3D_Linear')]
    rows=[]
    for seed in CFG['seeds']:
        pp={m:d.set_index('sample_id').loc[ids].y_pred.to_numpy(dtype=int) for m,d in pred[pred.seed==seed].groupby('model')}
        pp['V2_R3D_Linear']=old.query("model=='R3D_Linear' and seed==42").set_index('sample_id').loc[ids].y_pred.to_numpy(dtype=int)
        for a,b in pairs:
            if a not in pp or b not in pp: continue
            pa,pb=pp[a],pp[b]; delta=[uf(y[ix],pa[ix])-uf(y[ix],pb[ix]) for ix in draws]
            lo,hi=np.quantile(delta,[.025,.975]) if delta else (np.nan,np.nan)
            rows.append(dict(seed=seed,model=a,reference=b,UF1_delta=uf(y,pa)-uf(y,pb),CI_low=lo,CI_high=hi,valid_reps=len(delta)))
    return pd.DataFrame(rows)

def summarize(pred,history,rules,old,ids,y,g):
    summary=[]; perclass=[]; confusion=[]; calibration=[]; folds=[]
    for (m,s),d in pred.groupby(['model','seed']):
        check(d.sample_id.is_unique and set(d.sample_id)==set(ids),'OOF coverage mismatch')
        a,b=d.y_true.to_numpy(),d.y_pred.to_numpy(); pr,rc,f1,n=precision_recall_fscore_support(a,b,labels=range(5),zero_division=0)
        cm=confusion_matrix(a,b,labels=range(5)); summary.append(dict(model=m,seed=s,**metric(d),others_prediction_fraction=(b==4).mean(),zero_recall_classes=int((rc==0).sum())))
        for j,c in enumerate(CLASSES):
            perclass.append(dict(model=m,seed=s,label=c,precision=pr[j],recall=rc[j],f1=f1[j],support=n[j],predicted_count=cm[:,j].sum()))
            for k,l in enumerate(CLASSES): confusion.append(dict(model=m,seed=s,actual=c,predicted=l,count=cm[j,k]))
        for sub,f in d.groupby('subject_id'): folds.append(dict(model=m,seed=s,subject=sub,**metric(f)))
        p=d[['prob_'+c for c in CLASSES]].to_numpy(); conf=p.max(1); correct=a==b; ece=0.
        for j in range(10):
            mask=(conf>=j/10)&((conf<(j+1)/10) if j<9 else (conf<=1))
            if mask.any(): ece+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
        calibration.append(dict(model=m,seed=s,ECE=ece,Brier=np.mean(np.sum((p-np.eye(5)[a])**2,1)),NLL=-np.log(np.clip(p[np.arange(len(a)),a],1e-12,1)).mean()))
    summary=pd.DataFrame(summary); means=summary.groupby('model')[['Accuracy','UAR','UF1','MCC','others_prediction_fraction','zero_recall_classes']].agg(['mean','std']); means.columns=['_'.join(c) for c in means.columns]; means=means.reset_index()
    return {'oof_predictions.csv':pred,'model_comparison.csv':summary,'seed_summary.csv':means,'fold_metrics.csv':pd.DataFrame(folds),'class_metrics.csv':pd.DataFrame(perclass),'confusion_matrices.csv':pd.DataFrame(confusion),'calibration.csv':pd.DataFrame(calibration),'training_history.csv':history,'rule_diagnostics.csv':rules,'paired_ablation.csv':compare(pred,old,ids,y,g)}

def figure_bytes(summary):
    d=summary.groupby('model')[['UAR','UF1']].mean().sort_values('UF1'); ax=d.plot.barh(figsize=(8,5),xlim=(0,1)); ax.set_xlabel('Pooled LOSO score'); ax.figure.tight_layout(); out={}
    for fmt in ('png','pdf'):
        b=io.BytesIO(); ax.figure.savefig(b,format=fmt,dpi=CFG['figure_dpi'],metadata={'CreationDate':None,'ModDate':None} if fmt=='pdf' else None); out['comparison.'+fmt]=b.getvalue()
    plt.close(ax.figure); return out

def get_secrets():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient()
    except ImportError:
        from google.colab import userdata
        class ColabSecrets:
            def get_secret(self,k): return userdata.get(k)
        return ColabSecrets()

def main(drive=None):
    torch.set_num_threads(CFG['cpu_threads']); torch.use_deterministic_algorithms(True)
    check(len(set(CFG['models']))==len(CFG['models']) and len(set(CFG['seeds']))==len(CFG['seeds']),'Duplicate experiment')
    if drive is None: drive=Drive(get_secrets())
    print('[1/4] Verify source permissions, ancestry and checksums',flush=True)
    drive.private(CFG['project_id']); run=drive.private(CFG['run_id']); cur=run
    for _ in range(8):
        if CFG['project_id'] in cur.get('parents',[]): break
        check(len(cur.get('parents',[]))==1,'Invalid source ancestry'); cur=drive.private(cur['parents'][0])
    else: raise ValueError('Source outside project')
    marker=drive.named(CFG['run_id'],'run_complete.json'); drive.private(marker['id']); marker=json.loads(drive.read(marker['id'])); check(marker['status']=='complete','Source not complete')
    data={}
    for n,h in PINNED.items():
        check(marker['files'].get(n)==h,'Unexpected source marker hash '+n); f=drive.named(CFG['run_id'],n); drive.private(f['id']); data[n]=drive.read(f['id'])
    X,ids,y,g,old,reported=load_source(data)
    print('[PASS] 246 x 512 verified features; 26 subject-independent folds; no raw image download',flush=True)
    spec={'version':VERSION,'config':CFG,'source':PINNED,'versions':{'torch':str(torch.__version__),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'python':platform.python_version(),'joblib':joblib.__version__,'matplotlib':plt.matplotlib.__version__}}
    key=sha(encode(spec)); parent=drive.folder(CFG['project_id'],'05_experiments'); parent=drive.folder(parent,'CASME2'); output=drive.folder(parent,'V3A_'+key[:24]); url='https://drive.google.com/drive/folders/'+output
    done=drive.named(output,'run_complete.json')
    if done:
        drive.private(done['id']); m=json.loads(drive.read(done['id'])); check(m['identity']==key,'Wrong completed identity')
        for n,h in m['files'].items():
            f=drive.named(output,n); check(f is not None,'Completed output missing: '+n); drive.private(f['id']); check(sha(drive.read(f['id']))==h,'Completed artifact changed: '+n)
        fdir=drive.named(output,'folds'); drive.private(fdir['id']); catalog={f['name']:f for f in drive.children(fdir['id'])}
        for n,h in m['folds'].items(): check(n in catalog and catalog[n].get('sha256Checksum')==h,'Completed fold missing or changed: '+n)
        print('[REUSE] Finalized run verified; no training or overwrite.',url,flush=True); display(pd.read_csv(io.BytesIO(drive.read(drive.named(output,'model_comparison.csv')['id'])))); return
    drive.put(output,'config.json',encode(spec)); fd=drive.folder(output,'folds'); saved={f['name']:f for f in drive.children(fd)}
    pieces=[]; histories=[]; diagnostics=[]; hashes={}; registry=[]; total=len(CFG['models'])*len(CFG['seeds'])*26; start=time.monotonic(); reused=0
    print('[2/4] Run controlled CPU LOSO experiments',flush=True)
    for name in CFG['models']:
        for seed in CFG['seeds']:
            for sub in sorted(set(g)):
                ident=sha(encode([key,name,seed,sub])); base=f'{name}__{seed}__{sub}'; filename=base+'.zip'; oldfold=False
                # Immutable bundles; if corruption is found, create a separate repair artifact.
                for n in sorted([n for n in saved if n==filename or n.startswith(base+'__repair_')],reverse=True):
                    try:
                        f=saved[n]; drive.private(f['id']); blob=drive.read(f['id']); check(sha(blob)==f.get('sha256Checksum'),'Remote digest mismatch'); d,h,r=unpack_fold(blob,ident); validate_fold(d,ids,y,g,sub,name,seed); filename=n; oldfold=True; break
                    except Exception as e: print('[INVALID FOLD]',n,type(e).__name__,flush=True)
                if not oldfold:
                    if filename in saved: filename=base+'__repair_'+uuid.uuid4().hex[:12]+'.zip'
                    blob=fit_fold(name,seed,sub,X,ids,y,g,ident); d,h,r=unpack_fold(blob,ident); validate_fold(d,ids,y,g,sub,name,seed); drive.put(fd,filename,blob)
                hashes[filename]=sha(blob); reused+=int(oldfold); pieces.append(d); histories.append(h); diagnostics.append(r); registry.append(dict(model=name,seed=seed,subject=sub,artifact=filename,sha256=sha(blob)))
                num=len(pieces)
                if num==1 or num%5==0 or num==total:
                    clear_output(wait=True); display(Markdown(f'## FuzzyMENet V3-A — CPU | {num}/{total} folds ({100*num/total:.1f}%)\nVerified features: 246 × 512 | Reused: {reused} | {name} / {sub} | Elapsed: {(time.monotonic()-start)/60:.1f} min'))
                    display(pd.DataFrame([dict(model=x.model.iloc[0],subject=x.subject_id.iloc[0],**metric(x)) for x in pieces[-5:]]))
    print('[3/4] Recompute pooled OOF metrics, ablation and rule diagnostics',flush=True)
    pred=pd.concat(pieces,ignore_index=True); hist=pd.concat(histories,ignore_index=True); nonempty=[r for r in diagnostics if len(r)]; rules=pd.concat(nonempty,ignore_index=True) if nonempty else diagnostics[0]
    check(len(pred)==len(CFG['models'])*len(CFG['seeds'])*246,'Final coverage mismatch')
    tables=summarize(pred,hist,rules,old,ids,y,g); tables['experiment_registry.csv']=pd.DataFrame(registry); tables['v2_reference.csv']=reported
    payload={n:csv_bytes(d) for n,d in tables.items()}; payload.update(figure_bytes(tables['model_comparison.csv']))
    print('[4/4] Save and read back final results',flush=True)
    for n,v in payload.items(): drive.put(output,n,v)
    drive.put(output,'run_complete.json',encode(dict(status='complete',identity=key,files={n:sha(v) for n,v in payload.items()},folds=hashes)))
    display(tables['model_comparison.csv'].sort_values('UF1',ascending=False)); display(tables['paired_ablation.csv']); print('[COMPLETE]',url,flush=True)
    print('Exploratory results; fixed hyperparameters, no test-fold tuning. Bootstrap conditional on OOF predictions. No Groq data transfer.',flush=True)

if __name__=='__main__':
    try: main()
    except Exception as e:
        print('[FAILED]',type(e).__name__,str(e),flush=True); raise
