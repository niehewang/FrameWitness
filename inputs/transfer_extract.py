"""Deterministic 5 x 128 x 128 RGB8 measurements from three public collections."""
from pathlib import Path, PurePosixPath
import json,re,sys,tempfile,zipfile,tarfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import argparse
from .transfer_fetch import ITEMS, priority, verified, sha, ensure, filehash
ROOT = None

def crop(b):
    if b.dtype!=np.uint8 or b.ndim!=3 or b.shape[2]!=3 or min(b.shape[:2])<128:raise ValueError('geometry')
    a,c=((d-128)//2 for d in b.shape[:2])
    return np.ascontiguousarray(b[a:a+128,c:c+128,::-1])
def start(n):
    if type(n)!=int or n<5:raise ValueError('length')
    return 2*(n-5)//5
def decode(path):
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not v.isOpened():raise ValueError('open')
    try:
        frames=[]
        n=0
        while True:
            ok,b=v.read()
            if not ok:break
            if n==0:hw=list(b.shape[:2])
            if hw!=list(b.shape[:2]):raise ValueError('geometry changed')
            if n>=6000:raise ValueError('unexpected length')
            frames.append(crop(b))
            n+=1
        a=start(n)
        return np.stack(frames[a:a+5]),n,hw
    finally:v.release()
def record(k,n,hw,x,source):
    if len(hw)!=2 or x.shape!=(5,128,128,3) or x.dtype!=np.uint8:raise ValueError('clip')
    return dict(key=k,n=n,hw=hw,start=start(n),source=source,hash=sha(x.tobytes()))
def grouped(rows):
    if len(rows)!=128 or len({r['hash'] for r in rows})!=128 or len({r['key'] for r in rows})!=128:
        raise ValueError('not unique')
    if sorted(rows,key=lambda r:priority(r['key']))!=rows:raise ValueError('order')
    return sha(''.join(r['key']+'\n' for r in rows).encode('ascii'))
def ucf():
    obj=json.loads((ROOT/'ucf'/'list.json').read_bytes())
    if obj['version']!=ITEMS['ucf'][1] or len({v['group'] for v in obj['selected']})!=128:raise ValueError('ucf')
    def one(item):
        p=ROOT/'ucf'/item['name']
        if p.parent!=ROOT/'ucf' or p.suffix!='.avi':raise ValueError('name')
        verified(p,item['size'],item['sha256'])
        x,n,hw=decode(p)
        return record(p.stem,n,hw,x,item['sha256']),x
    with ThreadPoolExecutor(3) as pool:return list(pool.map(one,obj['selected'])),[]
def reds(f):
    with zipfile.ZipFile(f) as z:
        names={}
        for info in z.infolist():
            if not info.filename.lower().endswith('.png'):continue
            parts=PurePosixPath(info.filename).parts
            if len(parts)<2 or not re.fullmatch(r'[0-9]{3}',parts[-2]) or not re.fullmatch(r'\d{8}\.png',parts[-1]):
                raise ValueError('entry')
            i=parts[-2]
            j=int(parts[-1].split('.')[0])
            if j in names.setdefault(i,{}):raise ValueError('duplicate key')
            names[i][j]=info
        if len(names)!=240 or not all(set(d)==set(range(100)) for d in names.values()):raise ValueError('REDS count')
        selected=sorted(names.keys()-{'000','011','015','020'},key=priority)[:128]
        batch=[]
        for i in selected:
            frames=[];origin=[]
            for j in range(start(100),start(100)+5):
                info=names[i][j]
                if info.file_size>4000000:raise ValueError('size')
                b=z.read(info)
                origin.append(sha(b))
                y=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
                hw=list(y.shape[:2])
                frames.append(crop(y))
            x=np.stack(frames)
            batch.append((record(i,100,hw,x,origin),x))
        return batch,[]
def live(f):
    if not (ROOT/'COPYRIGHT-LIVE.txt').is_file():raise ValueError('credit')
    with tarfile.open(f,'r:gz') as z:
        members=[u for u in z if u.isfile() and u.name.lower().endswith(('.mp4','.avi','.mkv','.webm','.mov'))]
    entries={PurePosixPath(u.name).stem:u.name for u in members}
    if not len(entries)==len(members)>=128:raise ValueError(('LIVE count',len(entries),len(members)))
    keys=sorted(entries,key=priority)
    keep={entries[k] for k in keys[:160]}
    records={};errors={}
    with tarfile.open(f,'r|gz') as z, tempfile.TemporaryDirectory(dir=ROOT) as temp:
        for u in z:
            if u.name not in keep:continue
            if not u.isfile() or u.size>100*1024**2:raise ValueError('entry')
            b=z.extractfile(u).read()
            k=PurePosixPath(u.name).stem
            path=Path(temp)/('video'+PurePosixPath(u.name).suffix)
            path.write_bytes(b)
            try:
                x,n,hw=decode(path)
                records[k]=(record(k,n,hw,x,sha(b)),x)
            except ValueError as ex:errors[k]=str(ex)
    batch=[];skip=[]
    for k in keys[:160]:
        if k in errors:skip.append((k,errors[k]));continue
        if k not in records:raise ValueError('entry missing')
        batch.append(records[k])
        if len(batch)==128:break
    return batch,skip
def save(k):
    if k=='ucf':batch,skip=ucf()
    else:
        _,_,name,n,h=ITEMS[k]
        f=ROOT/name
        verified(f,n,h)
        batch,skip={'reds':reds,'live':live}[k](f)
    rows=[r for r,x in batch]
    clips=np.stack([x for r,x in batch])
    out=ROOT/'prepared'
    out.mkdir(exist_ok=True)
    file=out/(k+'.npy')
    if file.exists():
        if not np.array_equal(clips,np.load(file,allow_pickle=False)):raise ValueError('conflict')
    else:
        with file.open('xb') as stream:np.save(stream,clips,allow_pickle=False)
    note=dict(corpus=k,origin=ITEMS[k],cv=cv2.__version__,order=grouped(rows),sha256=filehash(file),
              excludes=skip,rows=rows)
    ensure(out/(k+'.json'),(json.dumps(note,indent=1)+'\n').encode())
    print(k,note['order'],note['sha256'],len(rows),len(skip),flush=True)
def inspect_all(source):
    out=ROOT/'prepared'
    earlier=set()
    for k in ('KoNViD-128','DAVIS-train','DAVIS-test','UDM10','Vid4','REDS4','Set8'):
        with np.load(source/k/'patches.npz',allow_pickle=False) as z:
            for x in z['clips']:earlier.add(sha(x[:,32:160,32:160].tobytes()))
    print('Prior windows',len(earlier))
    for k in ITEMS:
        note=json.loads((out/(k+'.json')).read_text())
        file=out/(k+'.npy')
        x=np.load(file,allow_pickle=False)
        rows=note['rows']
        if grouped(rows)!=note['order'] or note['sha256']!=filehash(file):raise ValueError('hash')
        if x.shape!=(128,5,128,128,3) or x.dtype!=np.uint8:raise ValueError('format')
        for r,a in zip(rows,x):
            h=sha(a.tobytes())
            if h in earlier or h!=r['hash'] or r['start']!=start(r['n']):raise ValueError((k,r['key']))
            earlier.add(h)
        print(k,sha((out/(k+'.json')).read_bytes()),note['sha256'],len(rows),len(note['excludes']))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--clips", type=Path, help="Compare all three panels against the primary collections.")
    parser.add_argument("corpora", nargs="*", help="Subset of ucf, live and reds. Omit to check existing panels only.")
    args = parser.parse_args()
    ROOT = args.source.resolve(strict=True)
    if (not args.corpora and not args.clips) or set(args.corpora) - set(ITEMS):
        parser.error("Choose corpora or supply --clips to check previously prepared data.")
    for key in args.corpora:
        save(key)
    if args.clips:
        inspect_all(args.clips)
