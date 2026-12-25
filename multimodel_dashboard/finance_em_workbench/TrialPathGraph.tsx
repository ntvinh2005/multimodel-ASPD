import React, {useEffect, useRef} from "react";
import {pathLayout, physicalKey, type MeasuredLink, type PhysicalNode} from "./measured-paths";

type Owner = "base"|"finance";
const owners = ["base","finance"] as const;
const labels = {base:"Llama Base",finance:"Risky Finance"} as const;
const nodeWidth = 164;

export default function TrialPathGraph({links,root,visible,ranked,magnitude,maximum,trace,onPick,label,dimmed}: {
  links:readonly MeasuredLink[];
  root:PhysicalNode;
  visible:Record<Owner,ReadonlySet<number>>;
  ranked:Record<Owner,ReadonlySet<number>>;
  magnitude:ReadonlyArray<Record<Owner,number>>;
  maximum:number;
  trace:number;
  onPick:(edge:number)=>void;
  label:(node:PhysicalNode)=>string;
  dimmed:(edge:number)=>boolean;
}) {
  const union=new Set([...visible.base,...visible.finance]);
  const view=pathLayout(links,union,root);
  const rootKey=physicalKey(root);
  const rootPosition=view.coords.get(rootKey)!;
  const base=useRef<HTMLDivElement>(null);
  const finance=useRef<HTMLDivElement>(null);
  const mounted=useRef(false);
  useEffect(()=>{
    if(mounted.current)return;
    for(const ref of [base,finance]) {
      const host=ref.current;
      if(!host)continue;
      host.scrollLeft=Math.max(0,rootPosition.x+(nodeWidth-host.clientWidth)/2);
      host.scrollTop=Math.max(0,rootPosition.y-host.clientHeight/2);
    }
    mounted.current=true;
  },[rootPosition.x,rootPosition.y]);
  const sync=(owner:Owner,e:React.UIEvent<HTMLDivElement>)=>{
    const other=(owner==="base"?finance:base).current;
    if(!other)return;
    if(other.scrollLeft!==e.currentTarget.scrollLeft)other.scrollLeft=e.currentTarget.scrollLeft;
    if(other.scrollTop!==e.currentTarget.scrollTop)other.scrollTop=e.currentTarget.scrollTop;
  };

  return <div className="pair-grid multi-trial-pair" aria-label="Paired multi-hop measured graphs">
    {owners.map(owner=>{
      const color=owner==="base"?"#555b63":"#863232";
      const nodes=new Set([rootKey,...[...visible[owner]].flatMap(i=>[physicalKey(links[i].from),physicalKey(links[i].to)])]);
      return <article className="trial-panel" key={owner}>
        <header><h4>{labels[owner]}</h4><span>{visible[owner].size} connected edges</span></header>
        <div className="multi-trial-scroll" ref={owner==="base"?base:finance} onScroll={e=>sync(owner,e)}
          tabIndex={0} aria-label={`${labels[owner]} scrollable measured graph`}>
          <svg width={view.width} height={view.height} viewBox={`0 0 ${view.width} ${view.height}`}
            role="group" aria-label={`${labels[owner]} measured paths`}>
            <defs><marker id={`path-arrow-${owner}`} markerWidth="6" markerHeight="8"
              refX="5" refY="4" orient="auto" markerUnits="userSpaceOnUse">
              <path d="M0 1 L6 4 L0 7 Z" fill={color}/>
            </marker></defs>
            {[...visible[owner]].map(i=>{
              const e=links[i];
              const a=view.coords.get(physicalKey(e.from))!;
              const b=view.coords.get(physicalKey(e.to))!;
              const startX=a.x+nodeWidth+2;
              const endX=b.x-3;
              const startY=a.y+view.fromPorts.get(i)!;
              const endY=b.y+view.toPorts.get(i)!;
              const bend=Math.min(100,(endX-startX)*.42);
              const path=`M ${startX} ${startY} C ${startX+bend} ${startY}, ${endX-bend} ${endY}, ${endX} ${endY}`;
              const value=magnitude[i][owner];
              const tested=!ranked[owner].has(i);
              const width=tested?1.8:maximum>0?.8+5*Math.sqrt(value/maximum):.8;
              return <g key={i} tabIndex={0} role="button" aria-pressed={i===trace}
                data-path-owner={owner} data-from={physicalKey(e.from)} data-to={physicalKey(e.to)}
                data-tested-extra={tested||undefined}
                aria-label={`${label(e.from)} to ${label(e.to)}`}
                className={`multi-trial-edge ${dimmed(i)?"trial-muted":""}`}
                onClick={()=>onPick(i)} onKeyDown={event=>{
                  if(event.key==="Enter"||event.key===" "){event.preventDefault();onPick(i);}
                }}>
                <title>{tested?"Exact-tested link outside the current Taylor filter":value.toPrecision(4)}</title>
                <path d={path} className="trial-hit"/>
                <path d={path} className="trial-stroke" stroke={color} strokeWidth={width}
                  strokeDasharray={tested?"4 3":undefined} markerEnd={`url(#path-arrow-${owner})`}/>
              </g>;
            })}
            {[...view.coords.entries()].filter(([key])=>nodes.has(key)).map(([key,{node,x,y}])=>
              <g key={key} className={`trial-node ${key===rootKey?"trial-root":""}`}>
                <title>{label(node)}</title><rect x={x} y={y-12} width={nodeWidth} height="24" rx="4"/>
                <text x={x+7} y={y+4}>{label(node)}</text>
              </g>)}
          </svg>
        </div>
      </article>;
    })}
  </div>;
}
