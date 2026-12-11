import json,sys
from pathlib import Path
from statistics import mean

import torch
import torch.distributed.checkpoint as dcp
from torch.nn import functional as F

from aspd.multimodel.v3.activation_targets import prepare_activation_target
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.gating import V3BatchTopK
from aspd.multimodel.v3.objective import full_activation_fvu
from aspd.multimodel.v3.reconstruction import ActivationDecoder
from aspd.multimodel.v3.sparse_support import prepare_sparse_support

path,checkpoint,out = map(Path,sys.argv[1:])
m=json.loads((checkpoint/'manifest.json').read_bytes())
marker=json.loads((checkpoint/'COMPLETE').read_bytes())
assert sha256(checkpoint/'manifest.json')==marker['manifest_sha256']
assert m['step']==705 and m['status']=='COMPLETE'

def pool(n):
 f=path/f'pool-{n:02}.pt'
 receipt=json.loads(f.with_suffix('.json').read_text())
 assert sha256(f)==receipt['tensor_sha256']
 return torch.load(f,map_location='cpu',mmap=True,weights_only=True)

def mid(data):
 return data['checkpoints']['B_step705']['mid']

decoders={}
for rank,model in enumerate(('reference','milsub')):
 label=f'rank-{rank:05}'
 rank_dir=checkpoint/label
 payload=rank_dir/'payload_sha256.json'
 assert sha256(payload)==m['rank_payload_manifest_sha256'][label]
 hashes=json.loads(payload.read_bytes())
 assert sha256(rank_dir/'dcp'/'.metadata')==m['rank_dcp_metadata_sha256'][label]
 reader=dcp.FileSystemReader(rank_dir/'dcp')
 metadata=reader.read_metadata()
 modules=[ActivationDecoder(8192,2048,device='cpu',dtype=torch.float32).eval() for _ in range(8)]
 state={'model':{f'activation_banks.mid.decoders.{model}.{idx}.{k}':v for idx,dec in enumerate(modules) for k,v in dec.state_dict().items()}}
 names={f'model.{name}' for name in state['model']}
 files={s.relative_path for key,s in metadata.storage_data.items() if key.fqn in names}
 assert files
 for f in files:
  assert sha256(rank_dir/'dcp'/f)==hashes[f],f
 dcp.load(state,storage_reader=reader,no_dist=True)
 for idx,dec in enumerate(modules):
  base=f'activation_banks.mid.decoders.{model}.{idx}.'
  dec.load_state_dict({k:state['model'][base+k] for k in ('weight','bias')})
 decoders[model]=modules
 print('loaded',model,len(files),'verified shards',flush=True)

with torch.inference_mode():
 offset=torch.stack([mid(pool(i))['traces']['readout/raw_logits'].float().mean(0) for i in range(4)]).mean(0)
 offset-=offset.mean()
 gate=V3BatchTopK(8192,32,pool_anchors=2048,sync_statistics=False)
 mask=torch.ones(1,2048,dtype=torch.bool)
 rows=[]
 for i in (4,5):
  data=pool(i)
  entry=mid(data)
  z=entry['traces']['readout/raw_logits'].float()
  cached=entry['traces']['readout/normalized_logits']
  conditions={
   'baseline':cached,
   'half':F.layer_norm(z-.5*offset,(8192,),eps=1e-5),
   'full':F.layer_norm(z-offset,(8192,),eps=1e-5),
   'pool_center':F.layer_norm(z-z.mean(0),(8192,),eps=1e-5),
  }
  for name,logits in conditions.items():
   codes=gate(logits.relu()[None],mask,update_statistics=False).values
   support=prepare_sparse_support(codes,mask,binary=False)
   counts=(codes[0]>0).sum(0).float(); freq=counts[counts>0]/counts.sum()
   effective=float((-torch.special.xlogy(freq,freq).sum()).exp())
   fvu={}
   for model,modules in decoders.items():
    for layer,decoder in enumerate(modules):
     target=prepare_activation_target(data['native'][model]['mid'][:,layer,:][None],mask,mode='per_anchor_l2',epsilon=1e-6).target
     loss,_=full_activation_fvu(codes,decoder,target,mask,support=support,sparse_backend='csr')
     fvu[f'{model}/{layer+7}']=float(loss)
   row={'pool':i,'arm':name,'fixed_decoder_fvu':fvu,'recorded_native_fvu':entry['details']['activation_fvu'],'effective_size':effective}
   rows.append(row)
   print(i,name,round(effective,2),round(mean(fvu.values()),5),round(mean(row['recorded_native_fvu'].values()),5),flush=True)
out.write_text(json.dumps({'checkpoint_manifest_sha256':marker['manifest_sha256'],'calibration_pools':list(range(4)),'evaluation_pools':[4,5],'results':rows},indent=2)+'\n')
