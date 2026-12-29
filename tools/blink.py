"""Offline packaging only. Python 3.10+, Pillow. Does not contact Kling."""
import sys,json,shutil,math,re
from pathlib import Path
from PIL import Image,ImageChops,ImageStat
root=Path(__file__).resolve().parents[1]
def require(test,msg):
 if not test: raise SystemExit(msg)
def read(f): return json.loads(f.read_text(encoding='utf-8-sig'))
def load(f):
 with Image.open(f) as a:
  require(a.mode=='RGBA' and a.size==(416,288) and a.format=='PNG','Expected 416x288 RGBA PNG '+str(f))
  a.load(); alpha=a.getchannel('A');box=alpha.getbbox()
  require(box and min(box[0],box[1],416-box[2],288-box[3])>0 and alpha.getextrema()==(0,255),'Empty, opaque or clipped '+str(f))
  return a.copy()
def mad(a,b):
 return sum(ImageStat.Stat(ImageChops.difference(a.convert('RGBa'),b.convert('RGBa'))).mean)/4
def main():
 require(len(sys.argv)==3,'blink.py demo|aligned_frames new_output')
 base=root/'baseline/front';d=read(base/'pet.json');out=Path(sys.argv[2]).resolve()
 require(not out.exists() and base not in out.parents,'Use a new directory outside baseline')
 sample=sys.argv[1]=='demo'
 if sample: fs=[base/x['file'] for x in d['actions']['blink']['frames']]
 else:
  fs=sorted(Path(sys.argv[1]).glob('*.png'))
  require(6<=len(fs)<=48 and [x.name for x in fs]==[f'{i:04}.png' for i in range(len(fs))],'Use 6–48 contiguous 0000.png … frames at 16fps')
 ref=load(base/d['actions']['idle']['frames'][0]['file']);frames=list(map(load,fs))
 endpoint=[mad(ref,x) for x in [frames[0],frames[-1]]]
 require(max(endpoint)<1.5,'Endpoint mismatch, align before packaging '+str(endpoint))
 frames[0]=frames[-1]=ref
 jump=[mad(a,b) for a,b in zip(frames,frames[1:])]
 require(max(jump)>0,'Frozen clip')
 bottom=[i.getbbox()[3] for i in frames]
 require(max(bottom)-min(bottom)<=2,'Ground drift >2 px')
 out.mkdir(parents=True);home=out/'front';shutil.copytree(base,home);(home/'pilot').mkdir()
 act=d['actions']['blink'];act['frames']=[]
 for i,a in enumerate(frames):
  name=f'pilot/{i:04}.png';a.save(home/name)
  act['frames'].append(dict(file=name,ms=62+i%2))
 d['name']='点点 · 原始眨眼自检' if sample else '点点 · AI 眨眼试验'
 (home/'pet.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
 for group in ('actions','turns'):
  for act in d.get(group,{}).values():
   for f in act['frames']:require((home/f['file']).is_file(),f['file'])
 report=dict(demo=sample,frameCount=len(fs),endpointMAD=endpoint,maxAdjacentMAD=max(jump),bottomRange=max(bottom)-min(bottom),review='Visual review required, thresholds are pilot settings.')
 (out/'qa.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 # Standalone preview manifest. Omit turns and actions requiring other directions.
 d.pop('turns',None);d['actions']={k:d['actions'][k] for k in ['idle','blink','petHead','sleep']}
 solo=out/'Solo';solo.mkdir()
 for a in d['actions'].values():
  for f in a['frames']:
   target=solo/f['file'];target.parent.mkdir(exist_ok=True);shutil.copyfile(home/f['file'],target)
 (solo/'pet.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
 print(report)
if __name__=='__main__':main()
