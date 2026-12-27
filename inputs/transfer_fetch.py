"""Retrieve only pinned public archives and a group-separated UCF101 subset."""
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,re,requests,shutil,threading,time,sys

import argparse

ROOT = None

def location(location):
    global ROOT
    ROOT = location.resolve()
    if ROOT == Path(__file__).resolve().parent or Path(__file__).resolve().parent in ROOT.parents:
        raise ValueError("Use a separate dataset directory.")
    return ROOT


ITEMS={
 'reds':('snah/REDS','62dc25d16e6f43d2214f1b365023abda86f7a0ae','train_sharp_bicubic.zip',2652551733,'ff20eac3c20cd401d1380f9c36830f726d9fba6e926f247c99895eb82c7bebfe'),
 'live':('IntMeGroup/LSVQ','8cd18e0e9d95003b6c98c8cac5185abf0c1dc812','ia-batch1.tar.gz',982114684,'e7251fb8b4f0a5db8769024d6b742eefed929aa9c22cccc7648281c202c5bd52'),
 'ucf':('bitmind/UCF101-Videos','e88622e14fa09fa328b1a97e795232f6189eda41')}
bs=16*1024**2
guard=threading.Lock()

def sha(b):return hashlib.sha256(b).hexdigest()
def priority(k):return sha(k.encode('ascii')),k
def filehash(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verified(f,size,h):
    if f.is_symlink() or f.stat().st_size!=size or filehash(f)!=h:raise ValueError(f.name)
def pull(url,bound,start=None,end=None):
    for i,delay in enumerate([0,2,5,14,24]):
        time.sleep(delay)
        headers={'Accept-Encoding':'identity'}
        if start is not None:headers['Range']=f'bytes={start}-{end}'
        try:
            with requests.get(url,headers=headers,timeout=(14,48),stream=True) as r:
                r.raise_for_status()
                if start is not None:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{bound}':raise ValueError('range')
                limit=end-start+1 if start is not None else bound
                data=r.raw.read(limit+1,decode_content=True)
                if len(data)>limit or start is not None and len(data)!=limit:raise ValueError('size')
                return data
        except Exception as ex:
            if i==4:raise RuntimeError(type(ex).__name__) from None

def ensure(f,b):
    if f.exists():
        if f.read_bytes()!=b:raise ValueError('file differs '+f.name)
    else:
        with f.open('xb') as s:s.write(b)
def notice():
    source=pull('https://raw.githubusercontent.com/baidut/PatchVQ/master/README.md',200000).decode()
    x=source.index('COPYRIGHT NOTICE STARTS WITH THIS LINE')
    y=source.index('COPYRIGHT NOTICE ENDS WITH THIS LINE',x)
    s=source[source.rfind('\n',0,x)+1:source.index('\n',y)]
    if 'Permission is hereby granted' not in s or '2020' not in s or len(s)<1400:raise ValueError('notice')
    ensure(ROOT/'COPYRIGHT-LIVE.txt',(s+'\n').encode())

def url(k,path):
    repo,rev=ITEMS[k][:2]
    return f'https://huggingface.co/datasets/{repo}/resolve/{rev}/'+quote(path)
def archive(k):
    _,_,name,n,h=ITEMS[k]
    if k=='live':notice()
    f=ROOT/name
    if f.exists():verified(f,n,h);return
    temp=ROOT/(name+'.part')
    pieces=ROOT/(name+'.pieces')
    if not temp.exists():
        with temp.open('xb') as s:s.truncate(n)
    if temp.is_symlink() or temp.stat().st_size!=n:raise ValueError('temp')
    ok=set()
    if pieces.exists():
        with temp.open('rb') as s:
            for entry in pieces.read_text().splitlines():
                i,z=entry.split()
                s.seek(int(i))
                if sha(s.read(bs))==z:ok.add(int(i))
    def chunk(i):
        if i in ok:return
        b=pull(url(k,name),n,i,min(i+bs,n)-1)
        with guard:
            with temp.open('r+b') as s:s.seek(i);s.write(b);s.flush();os.fsync(s.fileno())
            with pieces.open('a') as d:d.write(str(i)+' '+sha(b)+'\n')
            ok.add(i)
            if len(ok) % 16 == 0:print(k,len(ok),flush=True)
    with ThreadPoolExecutor(5) as pool:list(pool.map(chunk,range(0,n,bs)))
    verified(temp,n,h);temp.rename(f)
    print('verified',name,n,h,flush=True)

def ucf():
    repo,rev=ITEMS['ucf']
    rows=json.loads(pull(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}?limit=1000',3000000))
    selected={}
    for r in rows:
        p=r['path']
        if not p.endswith('.avi'):continue
        name=p.replace('\\','/').split('/')[-1]
        match=re.fullmatch(r'(v_[a-zA-Z0-9]+_g\d\d)_c\d\d\.avi',name)
        if not match or not re.fullmatch('[0-9a-f]{64}',r['lfs']['oid']) or r['size']!=r['lfs']['size']:
            raise ValueError(name)
        key=match[1]
        if key not in selected or priority(name[:-4])<priority(selected[key]['name'][:-4]):
            selected[key]=dict(name=name,group=key,path=p,sha256=r['lfs']['oid'],size=r['size'])
    choice=sorted(selected.values(),key=lambda v:priority(v['name'][:-4]))[:128]
    if len(choice)!=128 or len({v['sha256'] for v in choice})!=128 or sum(v['size'] for v in choice)>650*1024**2:
        raise ValueError((len(selected),len(choice)))
    p=ROOT/'ucf'
    p.mkdir(exist_ok=True)
    ensure(p/'list.json',json.dumps(dict(version=rev,repository=repo,groups=len(selected),selected=choice),indent=2).encode())
    def fetch(r):
        dst=p/r['name']
        if not dst.exists():
            b=pull(url('ucf',r['path']),r['size'])
            if sha(b)!=r['sha256']:raise ValueError(r['name'])
            ensure(dst,b)
        verified(dst,r['size'],r['sha256'])
    with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,choice))
    print('verified UCF',len(selected),len(choice),sum(v['size'] for v in choice),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("corpora", nargs="+", choices=sorted(ITEMS))
    args = parser.parse_args()
    location(args.source).mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(ROOT).free < 7*1024**3:
        raise RuntimeError("Provide at least 7 GiB of free space.")
    for corpus in args.corpora:
        if corpus == "ucf":
            ucf()
        else:
            archive(corpus)
