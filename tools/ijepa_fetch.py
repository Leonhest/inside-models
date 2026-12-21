# Fetches only the target encoder and the predictor out of Meta's 10.4 GB file, straight from the zip, into one safetensors-like folder: names.json + weights.bin
import urllib.request, io, zipfile, pickletools, json, sys, os, time, zlib
from concurrent.futures import ThreadPoolExecutor
URL='https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar'; out=sys.argv[1]; os.makedirs(out,exist_ok=True)
def rng(a,b):
    for t in range(6):
        try:
            d=urllib.request.urlopen(urllib.request.Request(URL,headers={'Range':f'bytes={a}-{b}'}),timeout=60).read()
            if len(d)==b-a+1: return d
        except Exception as e: print('again',e,flush=True)
        time.sleep(2*t+1)
    raise SystemExit('could not fetch')
class R(io.RawIOBase):
    def __init__(s): s.p=0; s.n=int(urllib.request.urlopen(urllib.request.Request(URL,method='HEAD'),timeout=20).headers['content-length'])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else (s.p if w==1 else s.n)+o; return s.p
    def read(s,k=-1):
        if k<0: k=s.n-s.p
        if k<=0 or s.p>=s.n: return b''
        b=rng(s.p,min(s.n,s.p+k)-1); s.p+=len(b); return b
z=zipfile.ZipFile(R()); L={i.filename.split('/')[-1]:i for i in z.infolist()}; pk=z.read(L['data.pkl'])
# a safe reader for the listing: builds only names, shapes and storage keys, runs nothing from the file
import pickle, collections
class T:
    def __init__(s,*a): s.a=a
def rebuild(storage,offset,size,stride,*r): return ('T',storage,offset,tuple(size),tuple(stride))
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if n=='_rebuild_tensor_v2': return rebuild
        if (m,n)==('collections','OrderedDict'): return collections.OrderedDict
        if m=='torch' and n.endswith('Storage'): return n
        raise pickle.UnpicklingError(f'not allowed: {m}.{n}')
    def persistent_load(s,p): return (p[1],p[2],p[4])
d=U(io.BytesIO(pk)).load(); print({k:v for k,v in d.items() if not isinstance(v,dict)})
jobs=[]; names={}; at=0
for part in ('target_encoder','predictor'):
    for n,(_,(kind,key,num),off,size,stride) in d[part].items():
        i=L[key]; c=1
        for q in reversed(range(len(size))): assert size[q]==1 or stride[q]==c,(n,size,stride); c*=size[q]
        assert off==0 and c==num and not i.compress_type,(n,off,c,num); names[f"{part}.{n.replace('module.','')}"]=dict(kind=kind,shape=size,at=at,bytes=i.file_size,crc=i.CRC); jobs.append((i,at)); at+=i.file_size
json.dump(names,open(out+'/names.json','w')); print(len(jobs),'tensors',at/1e6,'MB',flush=True); f=os.open(out+'/weights.bin',os.O_RDWR|os.O_CREAT); os.ftruncate(f,at); done=[0]; t0=time.time()
def get(j):
    i,at=j; h=rng(i.header_offset,i.header_offset+29); a=i.header_offset+30+int.from_bytes(h[26:28],'little')+int.from_bytes(h[28:30],'little'); b=rng(a,a+i.file_size-1); assert zlib.crc32(b)==i.CRC,i.filename; os.pwrite(f,b,at); done[0]+=len(b)
    if done[0]//2e8!=(done[0]-len(b))//2e8: print(f'{done[0]/1e6:.0f} MB {time.time()-t0:.0f}s',flush=True)
with ThreadPoolExecutor(8) as p: list(p.map(get,jobs))
os.close(f); print('COMPLETE, every checksum right')
