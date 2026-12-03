from pathlib import Path
from zipfile import ZipFile
import numpy as np, csv, json, hashlib, io, statistics
from PIL import Image
from collections import defaultdict,Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import argparse
parser=argparse.ArgumentParser(description='Audit existing frozen predictions; no inference.')
parser.add_argument('--release-dir',type=Path,required=True)
parser.add_argument('--reference-archive',type=Path,required=True)
parser.add_argument('--frozen-plan',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
Q=args.output; Q.mkdir(parents=True,exist_ok=True)
base=args.release_dir; plan=json.loads(args.frozen_plan.read_text(encoding='utf8'))
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def datahash(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(p,rows):
 with p.open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
arch=args.reference_archive
assert sha(arch)==plan['test_archive_sha256']
pred=base/'prediction_archives'
scores={(r['method'],int(r['seed']),int(r['mask_index'])):r for r in csv.DictReader((base/'per_record_all_6600.csv').open())}
checks={(r['method'],int(r['seed']),int(r['mask_index'])):r for r in csv.DictReader((base/'prediction_sha256_manifest.csv').open())}
assert len(scores)==len(checks)==6600
M0='independent_backbone';M1='dual_full_asymmetric';seeds=(42,123,2025)
def decode(b):
 with Image.open(io.BytesIO(b)) as im:
  a=np.array(im.convert('L'));assert a.shape==(512,512);return a>127
rows=[]; group_rows=[]; totals=[]; images={}
with ZipFile(arch) as ref,ZipFile(pred/(M0+'.zip')) as b0,ZipFile(pred/(M1+'.zip')) as b1:
 manifest= json.loads(ref.read('heldout_manifest.json'));assert len(manifest)==200
 for s in seeds:
  for i,r in enumerate(manifest,1):
   k=r['file_id'];g=r['near_group'];y=decode(ref.read('masks/'+k+'.png'))
   masks=[]; met=[]
   for m,z in ((M0,b0),(M1,b1)):
    key=(m,s,i); rec=scores[key]; h=checks[key]; assert rec['record_key']==r['record_key'] and rec['file_id']==k and rec['near_group']==g
    payload=z.read(h['member']);assert datahash(payload)==h['sha256'];p=decode(payload)
    tp=int((y&p).sum());dice=(2*tp+1)/(int(y.sum())+int(p.sum())+1);iou=(tp+1)/(int((y|p).sum())+1)
    assert abs(dice-float(rec['dice']))<1e-12,(s,i,m,'dice',dice,rec['dice'])
    assert abs(iou-float(rec['iou']))<1e-12,(s,i,m,'iou',iou,rec['iou'])
    masks.append(p);met.append(rec)
   a,b=masks; add=~a&b; rem=a&~b; at=int((add&y).sum());af=int((add&~y).sum()); rt=int((rem&y).sum());rf=int((rem&~y).sum())
   row=dict(seed=s,mask_index=i,record_key=r['record_key'],near_group=g,added_reference_vessel=at,added_reference_background=af,removed_reference_vessel=rt,removed_reference_background=rf,changed_pixels=at+af+rt+rf,delta_dice=float(met[1]['dice'])-float(met[0]['dice']),delta_iou=float(met[1]['iou'])-float(met[0]['iou']),delta_cldice=float(met[1]['cldice'])-float(met[0]['cldice']))
   rows.append(row)
   if s==42 and i in (1,80,160):
    # Colors: gray unchanged vessel; green recovered FN; orange added FP; magenta removed TP; blue removed FP.
    c=np.zeros(y.shape,dtype=np.uint8); c[a&b]=1;c[add&y]=2;c[add&~y]=3;c[rem&y]=4;c[rem&~y]=5;images[i]=(y,a,b,c)
 for s in seeds:
  subset=[r for r in rows if r['seed']==s];groups=defaultdict(list)
  for r in subset:groups[r['near_group']].append(r)
  assert len(groups)==197
  gsub=[]
  for g,rs in sorted(groups.items()):
   v=dict(seed=s,near_group=g,records=len(rs),**{k:statistics.mean(r[k] for r in rs) for k in ('delta_dice','delta_iou','delta_cldice')})
   gsub.append(v);group_rows.append(v)
  keys=['added_reference_vessel','added_reference_background','removed_reference_vessel','removed_reference_background','changed_pixels']
  d={k:sum(r[k] for r in subset) for k in keys}
  d['beneficial_pixels']=d['added_reference_vessel']+d['removed_reference_background'];d['harmful_pixels']=d['added_reference_background']+d['removed_reference_vessel']
  d['harmful_fraction']=d['harmful_pixels']/d['changed_pixels'] if d['changed_pixels'] else 0
  eps=1e-12
  counts={}
  for k in ('delta_dice','delta_cldice'):
   vs=[r[k] for r in gsub];counts[k+'_improved']=sum(v>eps for v in vs);counts[k+'_worsened']=sum(v< -eps for v in vs);counts[k+'_unchanged']=sum(abs(v)<=eps for v in vs)
  totals.append(dict(seed=s,records=len(subset),groups=len(gsub),**d,**counts,overlap_down_centerline_up=sum(r['delta_dice']< -eps and r['delta_cldice']>eps for r in gsub),both_down=sum(r['delta_dice']< -eps and r['delta_cldice']< -eps for r in gsub)))
assert len(rows)==600 and len(group_rows)==591
table(Q/'primary_pixel_edit_diagnostics_600.csv',rows);table(Q/'primary_group_deltas_591.csv',group_rows);table(Q/'primary_seed_diagnostic_summary.csv',totals)
groups=defaultdict(list)
for r in group_rows:groups[r['near_group']].append(r['delta_dice'])
consistent={'all_3_seeds_worsen':sum(all(v< -1e-12 for v in a) for a in groups.values()),'all_3_seeds_improve':sum(all(v>1e-12 for v in a) for a in groups.values()),'unique_groups':len(groups)}
summary={'scope':'Post-hoc descriptive audit of existing frozen binary predictions; no inference, fitting, model selection, threshold changes, or new test set. Pixel edit correctness is 2-D reference agreement, not candidate-level link correctness or clinical topology. Counts pool pixels within each seed, not independent observations. Group signs use within-group mean differences, epsilon 1e-12.','reference_archive_sha256':sha(arch),'prediction_manifest_sha256':sha(base/'prediction_sha256_manifest.csv'),'records':len(rows),'group_seed_pairs':len(group_rows),'dice_iou_reconciliation':'all 1200 original backbone/CETR mask scores match to 1e-12','per_seed':totals,'cross_seed_group_signs':consistent}
(Q/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
fig,ax=plt.subplots(3,4,figsize=(6.8,5.6))
colors=ListedColormap(['black','#b7b7b7','#00a86b','#ffab40','#d81b60','#39a5ff'])
for j,i in enumerate((1,80,160)):
 for k,a in enumerate(images[i]):
  ax[j,k].imshow(a,cmap='gray' if k<3 else colors,vmin=0,vmax=1 if k<3 else 5,interpolation='nearest');ax[j,k].set_xticks([]);ax[j,k].set_yticks([])
  for spine in ax[j,k].spines.values():spine.set_visible(False)
  if j==0:ax[j,k].set_title(('Reference','Backbone','CETR-Net','Pixel edits')[k],fontsize=11)
  if k==0:ax[j,k].set_ylabel(f'ID {i:03d}',fontsize=11)
handles=[Patch(color='#b7b7b7',label='Unchanged vessel prediction'),Patch(color='#00a86b',label='Add vessel'),Patch(color='#ffab40',label='Add background'),Patch(color='#d81b60',label='Remove vessel'),Patch(color='#39a5ff',label='Remove background')]
fig.legend(handles=handles,loc='lower center',ncol=2,fontsize=9,frameon=False)
fig.subplots_adjust(left=.09,right=.99,top=.93,bottom=.16,wspace=.035,hspace=.04)
fig.savefig(Q/'Fig10_fixed_ID_pixel_edit_audit.png',dpi=600,facecolor='white');fig.savefig(Q/'Fig10_fixed_ID_pixel_edit_audit.svg',facecolor='white');plt.close(fig)
print(json.dumps(summary,indent=2),flush=True)
# Frozen source hashes: check raw bytes and newline-normalized snapshots, never silently assume identity.
for name,h in plan['code_sha256'].items():
 candidates=list((R/'PUBLIC_RELEASE_20261202'/'scripts').rglob(name))
 for p in candidates:
  raw=p.read_bytes(); print('SOURCE_HASH',name,'RAW',datahash(raw),'LF',datahash(raw.replace(b'\r\n',b'\n')),'CRLF',datahash(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')),'FROZEN',h,flush=True)
