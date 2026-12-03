from pathlib import Path
import os,csv,json,zipfile,hashlib,io
import argparse
parser=argparse.ArgumentParser(description='Render manuscript figures from archived evidence.')
parser.add_argument('--release-dir',type=Path,required=True)
parser.add_argument('--reference-archive',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
Q=args.output; Q.mkdir(parents=True,exist_ok=True)
F=Q/'FIGURES'; F.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(Q/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
import numpy as np
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans','savefig.facecolor':'white'})
C={'blue':('#e6effa','#24588b'),'green':('#e5f4ec','#267451'),'amber':('#fff2d6','#a46714'),'purple':('#f0e9f9','#73509b'),'gray':('#f3f5f7','#596675'),'red':('#fce9e7','#a63832')}
def canvas(w,h):
    fig=plt.figure(figsize=(w,h)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,w);ax.set_ylim(h,0);ax.axis('off'); return fig,ax
def box(ax,x,y,w,h,head,body='',color='gray',fs=8,hs=9):
    fc,ec=C[color]; ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.065',fc=fc,ec=ec,lw=.9,zorder=2))
    ax.text(x+w/2,y+.13,head,ha='center',va='top',fontsize=hs,fontweight='bold',color=ec,zorder=3)
    if body:ax.text(x+w/2,y+.32+(h-.32)/2,body,ha='center',va='center',fontsize=fs,color='#172634',linespacing=1.19,zorder=3)
def arrow(ax,a,b,c='gray',dash=False,rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,color=C[c][1],lw=1.05,linestyle='--' if dash else '-',connectionstyle=f'arc3,rad={rad}',shrinkA=1,shrinkB=1,zorder=1))
def line(ax,pts,c='gray',dash=False):
    for a,b in zip(pts[:-2],pts[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color=C[c][1],lw=1,ls='--' if dash else '-',zorder=1)
    arrow(ax,pts[-2],pts[-1],c,dash)
def text(ax,x,y,t,fs=7.6,**kw):ax.text(x,y,t,fontsize=fs,color='#354456',**kw)
def save(fig,name):
    for ext in ('svg','pdf','png'):fig.savefig(F/f'{name}.{ext}',dpi=600)
    plt.close(fig)
# FIG 2: sequence, shared prep, disjoint test, exact method scopes.
f,a=canvas(6.4,8.65)
box(a,.1,.08,6.2,.72,'Dataset and protocol: FIVES [2]','800 RGB fundus records + manual binary vessel masks; 4 diagnostic categories\nOfficial 600 development / 200 held-out annotation records','gray',8.0)
arrow(a,(3.2,.8),(3.2,.96))
box(a,.1,.97,6.2,.93,'Preprocessing and integrity screening','Resize RGB to 512 × 512 (bilinear), scale /255; masks: nearest-neighbor, >127\nSHA-256 / visual screening; exclude 2 development records; group-disjoint split\nNo image augmentation on validation or official test','gray',7.7)
arrow(a,(2.12,1.90),(2.12,2.08))
arrow(a,(5.29,1.90),(5.29,2.08),'purple')
box(a,.1,2.08,4.05,.76,'Development: 598 records / seed','508 train + 90 validation; seeds 42, 123, 2025\nBackbone train only: H/V flips, contrast 0.9–1.1, brightness ±0.05\nRefiner: fixed, unaugmented RGB','blue',7.1)
box(a,4.33,2.08,1.97,.76,'Official test: held out','200 records / 197 visual groups\n199 distinct image hashes','purple',7.5)
line(a,[(2.12,2.84),(2.12,3.01),(1.11,3.01),(1.11,3.16)],'blue')
line(a,[(2.12,2.84),(2.12,3.01),(3.25,3.01),(3.25,3.16)],'blue')
line(a,[(2.12,2.84),(2.12,3.01),(5.29,3.01),(5.29,3.16)],'blue')
box(a,.1,3.16,2.02,1.02,'Existing: primary control','Independent encoder–decoder\n45 epochs; Adam 1e−4\nbatch 4; BCE + soft Dice\n3 seed-matched backbones','blue',7.4)
box(a,2.23,3.16,2.04,1.02,'Proposed: CETR-Net','Frozen matching backbone\n7 head variants / seed\n8 epochs; Adam 3e−4\nhead-only gradients','green',7.4)
box(a,4.38,3.16,1.92,1.02,'Existing: later comparators','U-Net [3], Attention U-Net [4]\n45 epochs; adapted MaskVSC [7]\n45 + 8 epochs (ViG)\n3 seeds each; exploratory','blue',7.1,8.1)
arrow(a,(2.12,3.73),(2.23,3.73),'blue')
arrow(a,(3.25,4.18),(3.25,4.32),'green')
box(a,.1,4.33,4.17,1.24,'RQ1 / C1 — controlled mechanism evaluation','N1 CDES: natural, break-only, false-only, dual supervision\nN2 IECTR: geometry, geometry + confidence, full image evidence\nN3 ATCO: symmetric (0.30/0.30) vs asymmetric (0.45/0.75)\nPrimary: dual / full / asymmetric; seven matched heads\nTraining-only perturbations; loss = segmentation + action + topology','amber',7.7,8.5)
box(a,4.38,4.33,1.92,1.24,'Prior art — context only','clDice [5] (loss/metric),\nGKE-TUNet [6], morphology [8],\nDECL [9], STR-Net [10],\nBayeTopo [12], TFFM [13],\nSemTopNet [14], diffusion [15]\nNot separately trained','gray',7.0,8.1)
# context arrow only to methodology, not execution
arrow(a,(4.38,4.95),(4.27,4.95),'gray',True)
line(a,[(.1,3.67),(.045,3.67),(.045,5.85),(.22,5.85)],'blue')
arrow(a,(2.18,5.57),(2.18,5.75),'green')
box(a,.22,5.76,4.02,.63,'Validation-only selection and freeze','3 backbone + 21 heads = 24 locked evaluations','blue',7.8)
line(a,[(6.3,3.67),(6.355,3.67),(6.355,5.85),(6.25,5.85)],'blue')
box(a,4.4,5.76,1.85,.63,'Later validation / freeze','9 evaluations; test exposed','blue',7.1,8.1)
# held-out route along right outside boxes; dedicated test input into testing
line(a,[(6.30,2.46),(6.385,2.46),(6.385,6.7),(6.25,6.7)],'purple',True)
arrow(a,(2.2,6.39),(2.2,6.55),'blue')
arrow(a,(5.33,6.39),(5.33,6.55),'blue')
box(a,.22,6.55,6.03,.71,'Fixed official-test inference: threshold 0.5','RGB only → frozen model → 200 binary masks/run; 33 × 200 = 6,600 masks\nReference masks used only after inference for scoring; no test tuning','purple',7.7)
arrow(a,(3.2,7.26),(3.2,7.43),'purple')
box(a,.1,7.43,6.2,.88,'RQ2 / C2 — evaluation and correction reliability','Dice / IoU / clDice: record → 197 groups → seed means; paired bootstrap (2,000/seed)\nAblation and comparative tables; fixed-ID qualitative predictions; 600 paired pixel-edit audits\nNo cross-dataset, latency, FLOPs or patient-level inference claimed','purple',7.6)
text(a,.13,8.48,'Solid arrows: executed flow     Dashed: context / held-out input     Blue: existing     Amber: novelty     Green: CETR     Purple: evaluation',6.3,va='center')
save(f,'Fig02_Research_Framework')
# FIG 4: Baseline and proposed, formula-rich; coordinates in inch.
f,a=canvas(6.4,8.55)
a.text(.14,.11,'A   BASELINE MODEL',fontsize=10.5,fontweight='bold',color=C['blue'][1],va='top')
# use ax.text directly for headings to avoid color arg collision
a.text(2.12,.11,'B   PROPOSED MODEL: CETR-Net',fontsize=10.5,fontweight='bold',color=C['green'][1],va='top')
box(a,.12,.38,1.79,.67,'Input','RGB I, 512 × 512 × 3','blue',7.7)
arrow(a,(1.015,1.05),(1.015,1.2),'blue')
box(a,.12,1.2,1.79,1.67,'Encoder–decoder', '2 × (3 × 3 Conv / BN / ReLU)\nEncoder 24, 48, 96, 192\n2 × 2 max pooling\nBottleneck 384\nBilinear upsample + skip concat\nDecoder 192, 96, 48, 24\n1 × 1 Conv + sigmoid','blue',7.0)
arrow(a,(1.015,2.87),(1.015,3.03),'blue')
box(a,.12,3.03,1.79,.72,'Baseline output',r'$P_0=f_\theta(I)$  (1)'+'\n'+r'$M_0=\mathbf{1}[P_0\geq0.5]$','blue',8)
arrow(a,(1.015,3.75),(1.015,3.91),'blue')
box(a,.12,3.92,1.79,.88,'Backbone training','Adam 1e−4; 45 epochs\n'+r'$L_{seg}=\mathrm{BCE}+1-\mathrm{Dice}_{soft}$'+'\nValidation selection; freeze θ','blue',7.0)
box(a,.12,5.0,1.79,1.0,'Gap and hypothesis','Omissions and false bridges\nmay require opposing edits.\nBenefit tested, not assumed.\nRQ1/C1; RQ2/C2','gray',7.4)
box(a,.12,6.22,1.79,1.13,'Shared components','Same seed-matched encoder–\ndecoder, $P_0$ and final 24-channel\nfeature map; no backbone\nupdate during head training','blue',7.3)
box(a,2.12,.38,4.16,.67,'Frozen backbone (adopted from A)','$I\\rightarrow(P_0,F_{24})$; same checkpoint per seed; $M_0=1[P_0\\geq0.5]$','blue',8.0)
line(a,[(1.91,4.36),(2.005,4.36),(2.005,.72),(2.12,.72)],'blue')
arrow(a,(3.13,1.05),(3.13,1.23),'blue')
arrow(a,(5.26,1.05),(5.26,1.23),'amber',True)
box(a,2.12,1.23,2.02,1.31,'Prediction-only candidates','Skeleton of $M_0$; endpoints\n7 < distance < 25 px\n≤6 restore; ≤12 total\nReject: local centerline pairs\n20 path points; straight paths\nInference uses no $Y$','green',7.3,8.5)
box(a,4.26,1.23,2.02,1.31,'N1 CDES — training only','From $Y$: pair distance 9–27 px\nTrue coverage ≥.78; false ≤.30\n$B\\leq Y$, $F\\leq1-Y$\nConceptual $Y^{cf}=Y(1-B)\\vee F$ (2)\nExecuted: $M^*=M_0(1-B)\\vee F$\nAction labels + negative controls','amber',7.0,8.1)
arrow(a,(3.13,2.54),(3.13,2.73),'green')
arrow(a,(5.26,2.54),(5.26,2.73),'amber',True)
box(a,2.12,2.73,4.16,1.0,'N2 IECTR — candidate evidence (3)','Mean RGB (3) + mean final decoder features (24) over 20 path points\n'+r'$d_e=[v_e,g_e,p_e,u_e]$ (notation); $g_e=(\Delta y/H,\Delta x/W,\|g_{xy}\|)$'+'\n'+r'$p_e=(\mu(P_0),\sigma(P_0))$; $u_e=\mathrm{mean}[-p\log p-(1-p)\log(1-p)]$'+'\n33 values (code order: appearance, statistics, geometry); zeroed groups','amber',7.3,8.5)
arrow(a,(4.2,3.73),(4.2,3.91),'green')
box(a,2.12,3.91,4.16,.78,'Shared dense layer + two action heads (4)',r'$z_e=\mathrm{ReLU}(W_s d_e+b_s)$ (64 units)'+'\n'+r'$q_{R,e}=\sigma(W_Rz_e+b_R)$; $q_{D,e}=\sigma(W_Dz_e+b_D)$','green',8.0)
arrow(a,(4.2,4.69),(4.2,4.88),'green')
box(a,2.12,4.88,4.16,1.17,'Spatial integration — mutually exclusive edits (5–6)','Rasterize 3-pixel line; Gaussian 5 × 5, σ=0.7; clip kernel $K_e$\n'+r'$R=1-\prod(1-q_{R,e}K_e(1-M)),\ e\in E_R$'+'\n'+r'$D=1-\prod(1-q_{D,e}K_e M),\ e\in E_D$'+'\n'+r'$M=M_0$ at inference; $M=M^*$ in CDES training; $RD=0$','green',7.7)
arrow(a,(4.2,6.05),(4.2,6.22),'green')
box(a,2.12,6.22,4.16,.78,'Refined prediction and output (7)',r'$P=\mathrm{clip}(P_0+(1-P_0)R-P_0D,10^{-5},1-10^{-5})$'+'\nEmpty candidates → unchanged $P_0$; threshold 0.5 → binary vessel mask','green',7.9)
arrow(a,(4.2,7.0),(4.2,7.17),'amber',True)
box(a,2.12,7.17,4.16,1.21,'N3 ATCO — objective / training only (8–10)',r'$L_{seg}=\mathrm{BCE}(Y,P)+1-(2\sum YP+1)/(\sum Y+\sum P+1)$'+'\n'+r'$L_{edge}=\lambda_R L_R+\lambda_D L_D$; action-wise mean BCE'+'\n'+r'$L=L_{seg}+L_{edge}+0.025(1-\mathrm{clDice}_{soft}(P,Y))$'+'\nλR/λD = 0.45/0.75 (symmetric 0.30/0.30); 8 soft-skeleton iterations\nAdam 3e−4; 8 epochs; gradient updates only shared dense + heads','amber',7.25,8.6)
text(a,.14,7.55,'Blue = adopted / frozen\nGreen = head and output\nAmber = evaluated novelty\nDashed = training only\nN1–N3 → RQ1/C1;\nlocked output contrast → RQ2/C2',7.2,va='top',linespacing=1.4)
save(f,'Fig04_Baseline_Proposed_Architecture')
# FIG 5: audit and evaluation chronology (not another conceptual architecture).
f,a=canvas(6.4,5.4)
box(a,.12,.1,6.16,.75,'Common protocol: FIVES V2','508 train / 90 validation per seed; seeds 42, 123, 2025\n200 official test annotation records; 197 visual groups','gray',8)
line(a,[(3.2,.85),(3.2,1.02),(1.65,1.02),(1.65,1.17)],'blue')
line(a,[(3.2,.85),(3.2,1.02),(4.75,1.02),(4.75,1.17)],'blue')
box(a,.12,1.17,3.02,1.1,'Locked primary suite — 24','3 independently trained backbones\n+ 7 heads × 3 seeds = 21\nValidation-only selection; lock contrast\nand threshold before official scoring','blue',8)
box(a,3.26,1.17,3.02,1.1,'Later supplementary suite — 9','3 comparator families × 3 seeds\nU-Net, Attention U-Net, adapted MaskVSC\nValidation-only selection; fixed threshold\nTest already exposed: exploratory','blue',7.7)
arrow(a,(1.63,2.27),(1.63,2.45),'blue')
arrow(a,(4.77,2.27),(4.77,2.45),'blue')
box(a,.12,2.45,3.02,.68,'Archived primary predictions','24 × 200 = 4,800 binary masks','purple',8)
box(a,3.26,2.45,3.02,.68,'Archived later predictions','9 × 200 = 1,800 binary masks','purple',8)
line(a,[(1.63,3.13),(1.63,3.31),(3.2,3.31),(3.2,3.46)],'purple')
line(a,[(4.77,3.13),(4.77,3.31),(3.2,3.31),(3.2,3.46)],'purple')
box(a,.12,3.46,6.16,.81,'Metric audit — official-test reference masks enter here','Dice, IoU, clDice per annotation → mean within visual group → equally weighted 197 groups\nReport 3 seed means and sample SD; paired 2,000-group bootstrap per seed\nPrespecified primary contrast: CETR-Net − independent backbone; others exploratory','purple',7.7)
line(a,[(3.2,4.27),(3.2,4.43),(1.63,4.43),(1.63,4.56)],'purple')
line(a,[(3.2,4.27),(3.2,4.43),(4.77,4.43),(4.77,4.56)],'purple')
box(a,.12,4.56,3.02,.73,'RQ1 / C1','7 ablations vs shared backbone\nMatched supervision, routing, weights','amber',7.7)
box(a,3.26,4.56,3.02,.73,'RQ2 / C2','Locked contrast + 600-pair pixel audit\nFixed-ID masks and exploratory comparisons','purple',7.7)
save(f,'Fig05_Training_Test_Evaluation_Integrity')
# Actual prediction images, score-agnostic fixed IDs consistent with Fig. 1.
R=args.release_dir
ref=args.reference_archive
sha=lambda data:hashlib.sha256(data).hexdigest()
assert sha(ref.read_bytes())=='14b3e59423d501283f952ecdb4d4f1a3ba8e5fd36aeb14f05cfae7918dd5d598'
assert sha((R/'prediction_sha256_manifest.csv').read_bytes())=='42d90d4942eca1a3cdecca07cfd56e3912b0fc618ef79a64187969c1adb4a4e6'
def index(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as file:return {(x['method'],int(x['seed']),int(x['mask_index'])):x for x in csv.DictReader(file)}
metrics=index('per_record_all_6600.csv'); hashes=index('prediction_sha256_manifest.csv')
assert len(metrics)==len(hashes)==6600
methods=['independent_backbone','dual_full_asymmetric','unet','attention-unet','maskvsc']
labels=['RGB input','Reference','Backbone','CETR-Net','U-Net','Attention\nU-Net','Adapted\nMaskVSC']
rows=[]
def arr(data,mode):return np.array(Image.open(io.BytesIO(data)).convert(mode))
with zipfile.ZipFile(ref) as zr:
    refs=json.loads(zr.read('heldout_manifest.json')); assert len(refs)==200
    for seed in [42,123,2025]:
        fig,axs=plt.subplots(3,7,figsize=(6.4,4.7),gridspec_kw={'wspace':.08,'hspace':.68})
        fig.subplots_adjust(left=.015,right=.99,top=.85,bottom=.13)
        for j,idx in enumerate([1,80,160]):
            rec=refs[idx-1];fid=rec['file_id']; rgb=arr(zr.read(f'images/{fid}.png'),'RGB'); gt=arr(zr.read(f'masks/{fid}.png'),'L')>127
            assert rgb.shape==(512,512,3) and gt.shape==(512,512)
            for k,ax in enumerate(axs[j]):
                ax.set_xticks([]);ax.set_yticks([])
                for sp in ax.spines.values():sp.set_color('#9ba5af');sp.set_linewidth(.5)
                if j==0:ax.set_title(labels[k],fontsize=6.7,fontweight='bold',pad=5,color='#267451' if k==3 else '#24384b')
            axs[j,0].imshow(rgb);axs[j,1].imshow(gt,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axs[j,0].set_xlabel(f'ID {idx:03d}\n{fid.replace("official_test_","")}',fontsize=6.5,labelpad=2)
            axs[j,1].set_xlabel('Binary annotation',fontsize=6.2,labelpad=2)
            for k,method in enumerate(methods,2):
                key=(method,seed,idx); m=metrics[key]; h=hashes[key]
                assert m['file_id']==fid and m['near_group']==rec['near_group']
                with zipfile.ZipFile(R/'prediction_archives'/h['archive']) as zp:data=zp.read(h['member'])
                assert sha(data)==h['sha256']; pred=arr(data,'L')>127
                inter=np.logical_and(pred,gt).sum(); dice=(2*inter+1)/(pred.sum()+gt.sum()+1); iou=(inter+1)/(np.logical_or(pred,gt).sum()+1)
                assert abs(dice-float(m['dice']))<1e-12 and abs(iou-float(m['iou']))<1e-12,(key,dice,m['dice'])
                axs[j,k].imshow(pred,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                axs[j,k].set_xlabel(f"D {dice:.3f} | J {iou:.3f}\nclD {float(m['cldice']):.3f}",fontsize=6.1,labelpad=2)
                rows.append({**m,'archive_member':h['member'],'prediction_sha256':h['sha256'],'dice_recomputed':float(dice),'iou_recomputed':float(iou),'cldice_source':'archived per-record metrics'})
        fig.suptitle(f'Fixed FIVES V2 records — seed {seed}',fontsize=10.2,fontweight='bold',y=.975)
        fig.text(.02,.025,'D = Dice; J = IoU; clD = clDice. Fixed indices 001, 080, 160; not selected by score.',fontsize=6.8,color='#354456')
        name='Fig11_Qualitative_Comparison_seed42' if seed==42 else f'Qualitative_Comparison_seed{seed}'
        save(fig,name)
with (Q/'qualitative_comparison_45_records.csv').open('w',encoding='utf-8',newline='') as z:
    w=csv.DictWriter(z,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert len(rows)==45
report={'source_reference_sha256':sha(ref.read_bytes()),'prediction_manifest_sha256':sha((R/'prediction_sha256_manifest.csv').read_bytes()),'cases':[1,80,160],'seeds':[42,123,2025],'methods':methods,'masks_verified':45,'dice_iou_reconciled':45,'cldice':'archived per-record score, not recomputed','new_training':False,'new_inference':False,'figures':{p.name:sha(p.read_bytes()) for p in F.iterdir() if p.is_file()}}
(Q/'FIGURE_EVIDENCE_AUDIT.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
