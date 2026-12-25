export type PhysicalNode = readonly (string | number)[];
export type MeasuredLink = {from:PhysicalNode; to:PhysicalNode};

export const physicalKey = (node:PhysicalNode):string => JSON.stringify(node);

export function connectedPaths(
  edges:readonly MeasuredLink[], allowed:ReadonlySet<number>, root:PhysicalNode, hops:number,
): Set<number> {
  const outgoing = new Map<string,number[]>();
  const incoming = new Map<string,number[]>();
  const add = (index:Map<string,number[]>, key:string, edge:number) => {
    const list = index.get(key) ?? [];
    list.push(edge);
    index.set(key,list);
  };
  for(const i of allowed) {
    add(outgoing,physicalKey(edges[i].from),i);
    add(incoming,physicalKey(edges[i].to),i);
  }

  const selected = new Set<number>();
  const rootKey = physicalKey(root);
  const reachedReceivers = walk(new Set([rootKey]), outgoing, "to");
  walk(reachedReceivers, incoming, "from");
  return selected;

  function walk(
    starting:Set<string>, index:Map<string,number[]>, endpoint:"to"|"from",
  ): Set<string> {
    const seen = new Set(starting);
    let frontier = starting;
    for(let hop=0;hop<hops&&frontier.size>0;hop++) {
      const next = new Set<string>();
      for(const n of frontier) {
        for(const i of index.get(n) ?? []) {
          selected.add(i);
          const key = physicalKey(edges[i][endpoint]);
          if(!seen.has(key)) {
            next.add(key);
            seen.add(key);
          }
        }
      }
      frontier = next;
    }
    return seen;
  }
}

const stages:Record<string,number> = {q:0,k:0,v:0,o:1,gate:2,up:2,down:3};
const columnStep = 192;
const rowStep = 72;
function executionPosition(node:PhysicalNode) {
  const name=String(node[0]).split(".");
  const projection=name.at(-1)!.replace("_proj","");
  return Number(name[2])*4+(stages[projection]??0);
}

export function pathLayout(edges:readonly MeasuredLink[], visible:ReadonlySet<number>, root:PhysicalNode) {
  const byKey = new Map([[physicalKey(root),root]]);
  for (const i of visible) {
    for (const node of [edges[i].from,edges[i].to]) byKey.set(physicalKey(node),node);
  }
  const grouped = new Map<number,PhysicalNode[]>();
  for (const node of byKey.values()) {
    const stage=executionPosition(node);
    const nodes=grouped.get(stage) ?? [];
    nodes.push(node);
    grouped.set(stage,nodes);
  }
  const columns=[...grouped.entries()].sort(([a],[b])=>a-b);
  const height=Math.max(172, Math.max(1,...columns.map(([,nodes])=>nodes.length))*rowStep+32);
  const width=columns.length*columnStep+22;
  const coords = new Map<string, {node:PhysicalNode;x:number;y:number}>();
  for(const [col,[,nodes]] of columns.entries()) {
    nodes.sort((a,b)=>Number(a[2]??0)-Number(b[2]??0)||String(a[0]).localeCompare(String(b[0]))||Number(a[1])-Number(b[1]));
    nodes.forEach((node,i)=>{
      coords.set(physicalKey(node),{node,x:12+col*columnStep,y:(height-(nodes.length-1)*rowStep)/2+i*rowStep});
    });
  }
  // Lay out ports using the union so an edge uses the same route in both panels.
  function portOffsets(side:"from"|"to") {
    const opposite = side==="from" ? "to" : "from";
    const byNode = new Map<string,number[]>();
    for(const i of visible) {
      const key = physicalKey(edges[i][side]);
      const list = byNode.get(key) ?? [];
      list.push(i);
      byNode.set(key,list);
    }
    const offsets = new Map<number,number>();
    const neighbor = (i:number) => coords.get(physicalKey(edges[i][opposite]))!;
    for(const list of byNode.values()) {
      list.sort((a,b)=>neighbor(a).y-neighbor(b).y || neighbor(a).x-neighbor(b).x || a-b);
      const step = Math.min(5,16/Math.max(1,list.length-1));
      list.forEach((i,index)=>offsets.set(i,(index-(list.length-1)/2)*step));
    }
    return offsets;
  }
  return {coords,width,height,fromPorts:portOffsets("from"),toPorts:portOffsets("to")};
}
