type CandidateEdge = {to: readonly (string|number)[]; taylor_E: number};

function groupMeasuredParents(edges: readonly CandidateEdge[]) {
  const groups = new Map<string, number[]>();
  edges.forEach((edge, i)=>{
    const a = JSON.stringify(edge.to);
    const parents = groups.get(a) ?? [];
    parents.push(i);
    groups.set(a, parents);
  });
  return groups;
}

export function maxMeasuredParents(edges: readonly CandidateEdge[]): number {
  return Math.max(1, ...Array.from(groupMeasuredParents(edges).values(), group=>group.length));
}

export function topMeasuredParents(edges: readonly CandidateEdge[], k: number, tau: number): Set<number> {
  const abs = (i: number) => Math.abs(edges[i].taylor_E);
  const selected = new Set<number>();
  for(const group of groupMeasuredParents(edges).values()) {
    group.sort((i,j)=>abs(j)-abs(i)||i-j);
    group.slice(0,k).forEach(i=>{if(abs(i)>tau) selected.add(i);});
  }
  return selected;
}
