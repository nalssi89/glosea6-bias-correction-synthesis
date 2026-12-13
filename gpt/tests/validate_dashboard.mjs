import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {scope,summarize,leadsOf,seasonOf} from "../dashboard/src/content/dashboard/scores.mjs";
const q=JSON.parse(readFileSync("dashboard/src/data.json","utf8")).queries;
let tests=0,subsets=0;
const close=(a,b)=>{assert(Number.isFinite(a)&&Number.isFinite(b)&&Math.abs(a-b)<1e-9,a+" != "+b);tests++};
function compare(derived,ref,metrics){
 assert.equal(derived.length,ref.length);
 for(const r of derived){
   const x=ref.find(t=>t.method===r.method && (!t.구간||t.구간===r.구간) && (!t.리드||t.리드===r.구간));
   for(const k of metrics) close(x[k],r[k]);
 }
}
for(const stage of ["A","AT","B"]) for(const p of ["t15m_week","t15m_mon","prcp_week","prcp_mon"]){
 const data=q["monthly"+stage].rows.filter(x=>x.product===p);
 const sub=scope(data,p,"core","all","all");
 const fields=["crpss","rpss","crps","rps","bias"];
 compare(summarize(sub,stage,"all"),q[stage==="B"?"performance":stage].rows.filter(r=>r.product===p),fields);
 if(stage==="B"){
  compare(summarize(data,stage,"리드"),q.leads.rows.filter(r=>r.product===p),fields.concat("mae"));
  for(const dim of ["연도","계절"]){
    compare(summarize(sub,stage,dim),q.time.rows.filter(r=>r.product===p&&r.분할===dim),fields.concat("cases","mae","rmse"));
  }
  for(const yr of [2022,2023,2024,2025,2026]){
   compare(summarize(sub.filter(r=>r.fold!==yr),stage,"all"),q.time.rows.filter(r=>r.product===p&&r.분할==="연도 제외"&&r.구간===String(yr)).map(r=>({...r,구간:null})),fields);
  }
 }
 for(const lead of leadsOf(p)) for(const yr of new Set(data.map(x=>x.fold))) for(const sea of ["봄","여름","가을","겨울"]){
    const inputs=scope(data,p,lead,sea,String(yr));
    assert(inputs.every(x=>x.fold===yr&&x.lead===Number(lead.slice(1))&&seasonOf(x.month)===sea));
    const cells=summarize(inputs,stage,"리드");
    assert.equal(cells.length,inputs.length?13:0);
    if(inputs.length)assert(cells.every(x=>Number.isFinite(x.crpss)&&Number.isFinite(x.rpss)));
    subsets++;
 }
}
console.log(tests+" baseline metric checks, "+subsets+" cross-filter combinations passed");
