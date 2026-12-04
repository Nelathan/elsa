"""Mean gap to Bayes per arm at fixed steps across seeds (1800-2400: mean of the 3 evals ending there, before the
cooldown that starts at 80 % of the steps). Arms and run globs are listed in GROUPS below; run from the repo root."""
import json,glob
from statistics import mean
groups={'base':['bg2-oracle/base/*','bg7-sra/base/*'],'repa2 oracle':['bg2-oracle/repa2/*'],'repa2 stiefel':['bg5-self/repa2-stiefel/*'],
 'sra2to2 (control)':['bg5-self/sra2to2/*'],'sra2to3 lam.5':['bg5-self/sra2to3/*','bg7-sra/sra2to3/*'],'sra2to4 lam.5':['bg5-self/sra2to4/*','bg7-sra/sra2to4/*'],
 'sra2to3 lam1':['bg9-sralam/sra2to3-lam1/*'],'sra2to3 lam2':['bg7-sra/sra2to3-lam2/*','bg9-sralam/sra2to3-lam2/*'],'sra2to3 lam5':['bg9-sralam/sra2to3-lam5/*'],
 'sra lam2 stop800':['bg10-srastop/sra2to3-lam2-stop800/*'],'sra lam2 stop1500':['bg10-srastop/sra2to3-lam2-stop1500/*'],'sra lam2 stop3000':['bg10-srastop/sra2to3-lam2-stop3000/*'],
 'mtp2 h8':['bg6-mtp/mtp2-h8/*'],'mtp2 h8 lam2':['bg6-mtp/mtp2-h8-lam2/*'],'inject k8':['bg3-code/inject-k8/*'],'pull k8 .1':['bg3-code/pull-k8-lam0.1/*'],
 'd8 base':['bg8-deep/base/*'],'d8 sra3to6':['bg8-deep/sra3to6/*'],'d8 sra2to6':['bg8-deep/sra2to6/*'],'d8 sra3to4':['bg8-deep/sra3to4/*'],'d8 repa3':['bg8-deep/repa3/*'],'d8 mtp3':['bg8-deep/mtp3-h8/*']}
S=(1000,1800,2100,2400,3000)
print('arm'.ljust(20),' '.join(f'{s:>14}' for s in S),' (mean gap; mean over the 3 evals ending at the step for 1800-2400)')
for g,pats in groups.items():
    files=[f for p in pats for f in glob.glob(f'experiments/runs/{p}.json')]
    if not files: continue
    logs=[{r['step']:r['gap'] for r in json.load(open(f))['log']} for f in files]
    row=[]
    for s in S:
        if s in (1800,2100,2400): v=[mean(l[s-200:s+1:100] if False else [l[s-200],l[s-100],l[s]]) for l in logs]
        else: v=[l[s] for l in logs]
        row.append(f"{mean(v):.4f}±{(max(v)-min(v))/2:.4f}")
    print(g.ljust(20),' '.join(row),f' n={len(files)}')
