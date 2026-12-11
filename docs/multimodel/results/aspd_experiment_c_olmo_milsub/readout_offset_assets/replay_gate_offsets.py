import json,sys
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from aspd.multimodel.v3.gating import V3BatchTopK

path,out=map(Path,sys.argv[1:])
checkpoints=('B_step705','A_step1221')
banks=('pre','mid')
gate=V3BatchTopK(8192,32,pool_anchors=2048,sync_statistics=False)
mask=torch.ones(1,2048,dtype=torch.bool)
offsets=defaultdict(list)
rows=[]

def stats(selection):
 counts=selection[0].sum(0).float()
 ordered=counts.sort(descending=True).values
 freq=counts[counts>0]/counts.sum()
 return {
   'effective_size': float((-torch.special.xlogy(freq,freq).sum()).exp()),
   'top1': float(ordered[:82].sum()/counts.sum()),
   'top10': float(ordered[:820].sum()/counts.sum()),
   'selections_per_anchor': float(counts.sum()/2048),
 }

with torch.inference_mode():
 for i in range(16):
  f=path/f'pool-{i:02}.pt'
  receipt=json.loads(f.with_suffix('.json').read_text())
  with f.open('rb') as file:
   assert file_digest(file,'sha256').hexdigest()==receipt['tensor_sha256'], f
  entries=torch.load(f,map_location='cpu',mmap=True,weights_only=True)['checkpoints']
  for ck in checkpoints:
   for bank in banks:
    entry=entries[ck][bank]
    z=entry['traces']['readout/raw_logits'].float()
    assert z.shape==(2048,8192) and z.isfinite().all()
    key=ck,bank
    if i<4:
     offsets[key].append(z.mean(dim=0))
     continue
    mean=torch.stack(offsets[key]).mean(dim=0)
    mean-=mean.mean()
    cached=entry['traces']['readout/normalized_logits']
    baseline_gate=gate(cached.relu()[None],mask,update_statistics=False).gate
    actual=torch.tensor(entry['details']['counts'])
    baseline=stats(baseline_gate)
    baseline['count_total_variation']=float((baseline_gate[0].sum(0)-actual).abs().sum()/(2*actual.sum()))
    base_z=F.layer_norm(z,(8192,),eps=1e-5)
    row={'pool':i,'domain':receipt['domain'],'checkpoint':ck,'bank':bank,'cached_baseline':baseline,'normalization_max_error':float((base_z-cached).abs().max())}
    for mode,u in (('half_offset',mean*.5),('offset',mean),('sham_permutation',mean.roll(4093))):
     shifted=F.layer_norm(z-u,(8192,),eps=1e-5)
     active=gate(shifted.relu()[None],mask,update_statistics=False).gate
     row[mode]=stats(active) | {'original_support_retained': float((active & baseline_gate).sum()/baseline_gate.sum())}
    rows.append(row)
  print(f'pool {i:02d} {receipt["domain"]} verified',flush=True)

out.write_text(json.dumps({'calibration_pools':list(range(4)),'evaluation_pools':list(range(4,16)),'rows':rows},indent=2)+'\n')
for ck in checkpoints:
 for bank in banks:
  group=[x for x in rows if (x['checkpoint'],x['bank'])==(ck,bank)]
  print(ck,bank,{mode:[round(median(x[mode][k] for x in group),5) for k in ('effective_size','top1','top10')] for mode in ('cached_baseline','half_offset','offset','sham_permutation')},'native count TV max',max(x['cached_baseline']['count_total_variation'] for x in group),'norm max',max(x['normalization_max_error'] for x in group))
