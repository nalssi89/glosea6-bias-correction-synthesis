export const seasonOf=month=>["겨울","봄","여름","가을"][Math.floor((month%12)/3)];
export const seasons=["봄","여름","가을","겨울"];
export const leadOf=(p,n)=>(p.endsWith("week")?"W":"M")+String(n).padStart(2,"0");
export const leadsOf=p=>Array.from({length:p.endsWith("week")?8:3},(_,i)=>leadOf(p,i+1));
export const isCore=r=>r.product.endsWith("mon")||(r.lead>=3&&r.lead<=6);
export function scope(rows,product,lead,season,year){
  return rows.filter(r=>r.product===product && (year==="all" || String(r.fold)===year) &&
    (season==="all" || seasonOf(r.month)===season) &&
    (lead==="all" || (lead==="core"?isCore(r):leadOf(product,r.lead)===lead)));
}
const fields=["crps","rps","ref_crps","ref_rps","bias","mae","mse"];
const sum=(a,f)=>a.reduce((x,v)=>x+v[f],0);
function grouped(items,fn){
  const result=new Map();
  for(const item of items){
    const key=fn(item);
    if(!result.has(key)) result.set(key,[]);
    result.get(key).push(item);
  }
  return result;
}
function avg(items,weighted=false){
  const n=weighted?sum(items,"periods"):items.length;
  const result={};
  for(const k of fields) result[k]=Number.isFinite(items[0][k])?items.reduce((a,v)=>a+v[k]*(weighted?v.periods:1),0)/n:null;
  return result;
}
export function summarize(source,stage,dimension){
 const key=r=>dimension==="월"?r.month+"월":dimension==="리드"?leadOf(r.product,r.lead):dimension==="계절"?seasonOf(r.month):dimension==="연도"?String(r.fold):stage;
 const out=[];
 for(const [method,items] of grouped(source,r=>r.method)){
  for(const [period,group] of grouped(items,key)){
    const folds=grouped(group,r=>stage==="B"?1:r.fold);
    const acc=[];
    for(const fold of folds.values()){
      const perLead=[];
      for(const lead of grouped(fold,r=>r.lead).values()){
        const months=Array.from(grouped(lead,r=>r.month).values(),v=>avg(v,true));
        perLead.push(avg(months));
      }
      acc.push(avg(perLead));
    }
    const a=avg(acc);
    out.push({...a,product:group[0].product,method,기법:method,구간:period,stage,
      crpss:a.ref_crps>0?1-a.crps/a.ref_crps:null,rpss:a.ref_rps>0?1-a.rps/a.ref_rps:null,
      rmse:a.mse==null?null:Math.sqrt(a.mse),cases:sum(group,"cases"),periods:sum(group,"periods"),months:new Set(group.map(v=>v.month)).size});
  }
 }
 return out;
}
