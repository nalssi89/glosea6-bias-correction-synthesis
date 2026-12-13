import prcp_week from "./field_prcp_week.png";
import prcp_mon from "./field_prcp_mon.png";
import t15m_week from "./field_t15m_week.png";
import t15m_mon from "./field_t15m_mon.png";
import React,{useState} from "react";
import {useDataApp,DataComponent,SortableRegion,SortableItem,SectionHeader,MetricCard,SegmentedControl,EvidenceChart,DataTable} from "../../data-app-public.jsx";
import "./climate.css";
import geo from "./korea.json";
import methods from "./methods.json";

const products={t15m_week:"주별 기온",t15m_mon:"월별 기온",prcp_week:"주별 강수",prcp_mon:"월별 강수"};
const keys=Object.keys(products);
const codes=Object.keys(methods);
const labels=Object.fromEntries(codes.map(code=>[code,methods[code].name]));
const palette=Object.fromEntries(codes.map(code=>[labels[code],methods[code].color]));
const methodName=code=>labels[code]||code;
const metrics={crpss:"CRPSS",rpss:"RPSS",mae:"MAE",rmse:"RMSE",bias:"평균 편차",crps:"CRPS"};
const skill={crpss:"CRPSS",rpss:"RPSS"};
const desc={crpss:"분포 전체의 오차를 평년과 비교합니다.",rpss:"낮음·비슷함·높음의 확률 오차를 평년과 비교합니다.",mae:"평균 절대오차",rmse:"제곱평균제곱근 오차",bias:"예측 평균에서 관측을 뺀 값",crps:"예측분포 전체의 오차"};
const fmt=(v,n=4)=>v==null||!Number.isFinite(v)?"—":v.toFixed(n).replace("-","−");
const sign=v=>v>0?"good":v<0?"bad":"";
const unit=p=>p.startsWith("t15m")?"°C":"mm";
const best=(rows,m)=>Object.hasOwn(skill,m)?Math.max(...rows.map(x=>x[m])):Math.min(...rows.map(x=>Math.abs(x[m])));
const scoreLabels={crpss:"CRPSS",rpss:"RPSS",bss_bn:"BSS(BN)",bss_an:"BSS(AN)",acc:"ACC",msss:"MSSS",area_crpss:"영역 CRPSS"};
const allLabels={...scoreLabels,mae:"MAE",rmse:"RMSE",bias:"Bias",spread_error:"산포비",crps:"CRPS"};
const metricIds=Object.keys(allLabels);
function merit(k,v){
 if(!Number.isFinite(v))return -Infinity;
 if(k in scoreLabels)return v;
 return -Math.abs(v-(k==="spread_error"?1:0));
}
function direction(k){
 if(k in scoreLabels)return "↑";
 if(k==="bias")return "→0";
 if(k==="spread_error")return "→1";
 return "↓";
}
function metricTitle(k,p){
 const suffix=["mae","rmse","bias","crps"].includes(k)?" ("+unit(p)+")":"";
 return allLabels[k]+suffix+" "+direction(k);
}
function relativeColor(level){
 const tint=level>=.5?"var(--sea)":"var(--fire)";
 return "color-mix(in srgb,"+tint+" "+Math.round(Math.abs(level-.5)*60)+"%,var(--background))";
}
function MetricSheet({rows}){
 const data=rows("extended").filter(r=>r.분할==="전체");
 const [sort,setSort]=useState("crpss");
 return <Frame id="full-metrics" title="4개 상품 × 13개 기법 · 12개 검증 지표" q="extended" rows={data}>
  <div className="tileKey">실제 예측 230회 · 24년 고정 적합 · W03–06 / M01–03
   <b className="good">청록 상위</b><b className="bad">주황 하위</b>테두리는 상품별 최선 · 열 제목을 누르면 해당 지표순으로 정렬
  </div>
  <div className="ocscroll metricScroll" tabIndex={0}>
   <table className="metricSheet"><thead><tr><th>상품 · 기법</th>
    {metricIds.map(k=><th key={k}><button type="button" onClick={()=>setSort(k)} aria-pressed={sort===k}>{allLabels[k]}<br/>{direction(k)}</button></th>)}
   </tr></thead>
   {keys.map(p=>{
    const group=data.filter(r=>r.product===p).sort((a,b)=>merit(sort,b[sort])-merit(sort,a[sort]));
    const bestScores=metricIds.map(k=>Math.max(...group.map(r=>merit(k,r[k]))));
    return <tbody key={p}><tr className="sheetGroup"><th colSpan={13}>{products[p]} · {unit(p)}</th></tr>
     {group.map(r=><tr key={r.method}>
      <th><MethodSwatch code={r.method}/>{labels[r.method]}</th>
      {metricIds.map((k,i)=>{
       const value=merit(k,r[k]);
       const ahead=group.filter(a=>merit(k,a[k])>value+1e-10).length;
       const top=Number.isFinite(r[k])&&Math.abs(bestScores[i]-value)<1e-10;
       return <td key={k} className={top?"optimal":""} style={{background:relativeColor(1-ahead/(group.length-1))}}
         title={labels[r.method]+" · "+metricTitle(k,p)+" "+fmt(r[k],6)}>{fmt(r[k],3)}</td>;
      })}
     </tr>)}
    </tbody>;
   })}</table>
  </div>
  <p className="ocfine">↑ 클수록, ↓ 작을수록, →0·→1은 해당 값에 가까울수록 좋습니다. MAE·RMSE·Bias·CRPS는 기온 °C, 강수 mm입니다. BSS(BN/AN)는 각각 평년 하위·상위 삼분위 사건의 Brier 기술점수입니다. ACC는 격자별 평년 편차 상관의 면적 가중 평균입니다. 영역 CRPSS는 한반도 면적 평균 예측을 검증합니다. 산포비는 앙상블 산포와 RMSE의 비입니다.</p>
 </Frame>;
}
function MetricBars({rows}){
 const [p,set]=useState("prcp_week");
 const [metric,change]=useState("bss_an");
 const group=rows("extended").filter(r=>r.product===p&&r.분할==="전체")
  .sort((a,b)=>merit(metric,b[metric])-merit(metric,a[metric]));
 const vals=group.map(r=>r[metric]);
 const target=metric==="spread_error"?1:0;
 const domain=[Math.min(0,...vals),Math.max(1e-8,target,...vals)];
 return <Frame id="metric-bars" q="extended" rows={group} title={"지표별 기법 성능 · "+metricTitle(metric,p)}>
  <Pick label="상품" value={p} choices={products} set={set}/>
  <Pick label="지표" value={metric} choices={allLabels} set={change}/>
  <div className="metricBars">{group.map(r=><div key={r.method}>
    <span><MethodSwatch code={r.method}/>{labels[r.method]}</span>
    <ScoreBar value={r[metric]} domain={domain} signed={metric in scoreLabels}/>
    <strong>{fmt(r[metric],4)}</strong>
  </div>)}</div>
  <p className="ocfine">24년 고정 적합 · 핵심 리드 · 위에서부터 좋은 순서입니다. BSS는 BN 하위, AN 상위 삼분위 사건을 평가합니다.</p>
 </Frame>;
}

const tabs=[
 {id:"overview",label:"종합 비교 · 기법 정의"},
 {id:"sheet",label:"전체 성능표"},
 {id:"horizon",label:"리드 타임별 성능"},
 {id:"time",label:"계절 · 달력월별 성능"},
 {id:"years",label:"연도별 성능"},
 {id:"checks",label:"검증 방법 · 채택 판정"},
 {id:"regions",label:"한반도 지도 · 신뢰도 · PIT"}
];

function Pick({label,value,choices,set}){
 return <div className="direct" role="group" aria-label={label}>
  <strong>{label}</strong>
  {Object.entries(choices).map(([id,text])=>
   <button type="button" key={id} aria-pressed={id===value} onClick={()=>set(id)}>{text}</button>)}
 </div>;
}

const years=["2022","2023","2024","2025","2026"];
const tests=["A","AT","performance"];
const testNames=["연도 교차","시간 분리","실제 예측"];
const scoreText=v=>Number.isFinite(v)?(v>0?"+":"")+fmt(v*100,1)+"%":"—";

function Tile({value,label,top=false,gate=false}){
 const valid=Number.isFinite(value);
 const tint=value<0?"var(--fire)":"var(--sea)";
 const strength=valid?Math.min(62,6+Math.sqrt(Math.abs(value))*105):0;
 const background=valid?"color-mix(in srgb,"+tint+" "+strength+"%,var(--background))":"var(--muted)";
 const text=gate?(value>0?"통과":"미통과"):scoreText(value);
 const description=label+" · "+(gate?text:fmt(value,6))+(top?" · 최고":"");
 return <span className={"tile"+(top?" peak":"")} style={{background}} title={description} aria-label={description} tabIndex={gate?undefined:0}>
  {gate||!valid?text:<><span className="scoreNumber">{text}</span><span className="scoreSymbol" aria-hidden="true">{top?"◆":""}</span></>}
 </span>;
}

function Bundle({id,title,sources,children,controls}){
 const ids=Object.keys(sources);
 return <DataComponent id={id} title={title} queryId={ids[0]} queryIds={ids}
  sourceRowsByQuery={sources} displayRows={Object.values(sources).flat()} kind="table" headerControls={controls}>
  <div data-reviewed-rows="true">{children}</div>
 </DataComponent>;
}

function MethodMatrix({data,m,focus,select}){
 const byProduct=keys.map(p=>data.filter(r=>r.product===p).sort((a,b)=>b[m]-a[m]));
 return <div className="ocscroll">
  <div className="methodMap">
   <strong>기법</strong>{keys.map(p=><strong key={p}>{products[p]}</strong>)}
   {codes.map(code=><React.Fragment key={code}>
    <button type="button" aria-pressed={focus===code} onClick={()=>select(code)}>
     <MethodSwatch code={code}/>{labels[code]}
    </button>
    {byProduct.map((group,i)=>{
     const score=group.find(r=>r.method===code)?.[m];
     return <Tile key={keys[i]} label={labels[code]+" · "+products[keys[i]]}
      value={score} top={Number.isFinite(score)&&Math.abs(score-group[0][m])<1e-10}/>;
    })}
   </React.Fragment>)}
  </div>
 </div>;
}

function Delta({data,m}){
 return <div className="delta"><strong>QDM − Mean Bias Correction</strong>
  {keys.map(p=>{
   const score=method=>data.find(r=>r.product===p&&r.method===method)[m];
   const diff=score("M6")-score("M1");
   return <span key={p} title={fmt(diff*100,2)+"%p"}>{products[p]} <b className={sign(diff)}>{diff>0?"▲ 우세":diff<0?"▼ 열세":"동일"} <span className="scoreNumber">{fmt(diff*100,2)}%p</span></b></span>;
  })}
  <small>CRPSS 기준</small>
 </div>;
}

function SeriesGrid({rows,tab,metric}){
 const [active,setActive]=useState(defaultSeries);
 const toggle=code=>setActive(previous=>previous.includes(code)?
  (previous.length===1?previous:previous.filter(c=>c!==code)):[...previous,code]);
 const modes={
  horizon:[["extended","리드","리드별 실제 예측"]],
  time:[["extended","계절","계절별 실제 예측"],["extended","월","달력월별 실제 예측"]],
  years:[["extended","연도","연도별 실제 예측"],["monthlyA","연도","과거예측 교차검증 · 1993–2016년"]]
 };
 return <>
  <div className="chartPicker" role="group" aria-label="차트에 표시할 기법">
   {codes.map(code=><button key={code} type="button" onClick={()=>toggle(code)}
    aria-pressed={active.includes(code)} style={{"--line":methods[code].color}}>
     <MethodSwatch code={code}/>{labels[code]}
   </button>)}
   <button type="button" onClick={()=>setActive(defaultSeries)}>기본값</button>
  </div>
  {modes[tab].map(([q,dimension,title])=>{
   const axis=q+(dimension==="월"?"Month":tab);
   const field=q==="monthlyA"&&!(metric in skill)?"crpss":metric;
   const source=rows(q).filter(r=>active.includes(r.method)&&(q!=="extended"||r.분할===dimension));
   const charts=keys.map(p=>{
    const id="cycle-"+axis+"-"+p;
    const part=source.filter(r=>r.product===p);
    const base=q.startsWith("monthly")?scope(part,p,"core","all","all"):part;
    const results=q.startsWith("monthly")?summarize(base,q==="monthlyA"?"A":"B",dimension):base;
    const periods=dimension==="리드"?leadsOf(p):dimension==="계절"?seasons:
     dimension==="월"?Array.from({length:12},(_,i)=>(i+1)+"월"):Array.from(new Set(results.map(r=>r.구간))).sort();
    const plot=results.map(r=>({...r,기법:labels[r.method],구간:r.리드||r.구간}))
     .sort((a,b)=>periods.indexOf(a.구간)-periods.indexOf(b.구간));
    return [id,<EvidenceChart id={id} queryId={q} title={products[p]+" · "+metricTitle(field,p)}
     sourceRows={base} rows={plot} height={202}
     spec={{type:dimension==="계절"?"bar":"line",x:"구간",xScale:"category",y:field,series:"기법",
      colors:palette,showLegend:false,showXAxisLabel:false,showYAxisLabel:false,startAtZero:true,valueDecimals:4}}/>];
   });
   return <section className="seriesGroup" key={axis}>
    <h3>{title}{field!==metric?" · 과거예측은 CRPSS 기준":""}</h3>
    <Layout id={"cycles-"+axis} blocks={[charts.slice(0,2),charts.slice(2)]}/>
   </section>;
  })}
 </>;
}

function Boundaries(){
 return <g fill="none" pointerEvents="none" stroke="var(--text)" strokeLinejoin="round">
  <path d={geo.ne_coastline} opacity=".45" strokeWidth=".55"/>
  <path d={geo.intl_borders} opacity=".7" strokeWidth=".75"/>
  <path d={geo.skorea_provinces} opacity=".65" strokeWidth=".55"/>
  <path d={geo.prk_provinces} opacity=".6" strokeWidth=".55"/>
  <path d={geo.mdl_dmz} strokeWidth="1" strokeDasharray="3 2"/>
 </g>;
}

function MapGallery({rows}){
 const [m,set]=useState("crpss");
 const [point,inspect]=useState({lat:37.5,lon:127});
 const grid=rows("grid");
 const limit=Math.max(...grid.map(r=>Math.abs(r[m])));
 return <Frame id="mapGallery" q="grid" rows={grid} title="운영 예측 · 403격자 동시 비교"
  controls={<Toggle label="지도 지표" value={m} choices={skill} set={set}/>}>
  <div className="geoLegend"><span>{fmt(-limit,2)}</span><div className="ocscale"/><span>+{fmt(limit,2)}</span>
   <strong>{point.lat.toFixed(2)}°N　{point.lon.toFixed(2)}°E</strong></div>
  <div className="summaryGrid">{keys.map(p=><section key={p} className="geoCard">
   <h3>{products[p]} <b>{fmt(grid.find(r=>r.product===p&&r.lat===point.lat&&r.lon===point.lon)?.[m])}</b></h3>
   <Surface data={grid.filter(r=>r.product===p)} m={m} point={point} inspect={inspect} limit={limit}/>
  </section>)}</div>
  <p className="ocfine">격자를 가리키거나 누르면 같은 위치의 점수를 네 지도에서 함께 볼 수 있습니다. {geo.credit}</p>
 </Frame>;
}

function Summary({rows}){
 const [m,setMetric]=useState("crpss");
 const [method,setMethod]=useState("M1");
 const sources={
  performance:rows("performance"),
  leads:rows("leads").filter(r=>r.method===method),
  time:rows("time").filter(r=>r.method===method&&r.분할!=="연도 제외"),
  A:rows("A").filter(r=>r.method===method),
  AT:rows("AT").filter(r=>r.method===method)
 };
 const options=Object.fromEntries(["M1","M6","M10","M7_history","M8_history"].map(k=>[k,labels[k]]));
 return <>
  <SectionHeader id="allHead" title="운영 성능과 기법별 비교" filters={<Toggle label="지표" choices={skill} value={m} set={setMetric}/>}/>
  <Note id="allScope">ERA5 육상 403격자 · 2022년 3월–2026년 7월 발행 230회 · 주별 W03–06, 월별 M01–03 기준</Note>
  <Bundle id="allSummary" sources={sources} title={"평년 대비 오차 감소율 · "+skill[m]}>
   <div className="toolbar"><Pick label="구간별 기법" value={method} choices={{...options,[method]:labels[method]}} set={setMethod}/></div>
   <div className="tileKey"><b className="good">＋ 오차 감소</b><b className="bad">− 오차 증가</b>평년과 같으면 0% · 색이 진할수록 차이가 큽니다.</div>
   <div className="summaryGrid">{keys.map(p=>{
    const get=(id,match=()=>true)=>sources[id].find(r=>r.product===p&&r.method===method&&match(r))?.[m];
    const sections=[
     ["리드",leadsOf(p),c=>get("leads",r=>r.리드===c)],
     ["계절",seasons,c=>get("time",r=>r.분할==="계절"&&r.구간===c)],
     ["연도",years,c=>get("time",r=>r.분할==="연도"&&r.구간===c)],
     ["검증 방법",testNames,c=>get(tests[testNames.indexOf(c)])]
    ];
    return <section className="strips" key={p}>
     <h3>{products[p]}</h3>
     {sections.map(([name,columns,read])=>
      <div key={name} className="strip">
       <strong>{name}</strong>
       <div style={{"--across":columns.length===8?4:columns.length}}>
        {columns.map(c=><div key={c}><small>{c}</small>
         <Tile value={read(c)} label={[products[p],labels[method],c].join(" · ")}/>
        </div>)}
       </div>
      </div>)}
    </section>;
   })}</div>
   <p className="ocfine">운영은 Mean Bias Correction을 적용합니다. 비교와 구간별 실제 예측은 24년 고정 적합 기준입니다. 운영은 마지막 12회 중 월별 기온 외 상품에 30년을 적용했습니다. 2022·2026년은 일부 기간이며 시간 분리 검증은 5–10월 일부만 포함합니다.</p>
  </Bundle>
 </>;
}

function comparePanel(tab,p,sources){
 const subset=id=>sources[id].filter(r=>r.product===p);
 if(tab==="regions"){
  const area=subset("operating");
  return {columns:area.map(r=>r.지역),names:["CRPSS","RPSS"],read:(name,i)=>area[i][name.toLowerCase()]};
 }
 if(tab==="prob"){
  const row=subset("operating")[0];
  return {columns:["평년보다 낮음","평년보다 높음"],names:["Brier 기술점수","ROC AUC − 0.5"],
   read:(name,i)=>name==="Brier 기술점수"?row[i?"bss_an":"bss_bn"]:row[i?"auc_AN":"auc_BN"]-.5};
 }
 if(tab==="test"){
  const rows=subset("gates");
  return {columns:["후보","갱신","30년"],names:["CRPS","RPS"],read:(name,i)=>{
   const r=rows.find(r=>r.experiment===["B","C","30"][i]&&r.metric===name.toLowerCase());
   return r?(r.passed?1:-1):null;
  }};
 }
 const columns={horizon:leadsOf(p),time:seasons,years,checks:testNames}[tab];
 const records=tab==="checks"?tests.map(subset):columns.map(c=>subset("extended").filter(r=>r.구간===c));
 return {columns,names:codes,read:(name,i,m)=>records[i].find(r=>r.method===name)?.[m]};
}

function Panorama({tab,rows}){
 const [metric,setMetric]=useState("crpss");
 const dimension=tab==="years"?"연도":tab==="horizon"?"리드":"계절";
 const titles={horizon:"리드별",time:"계절별",years:"연도별",checks:"검증 방법별",regions:"지역별 운영",prob:"범주별 운영",test:"전체 영역 핵심 리드"};
 const notes={
  horizon:"주별 1–8주 · 월별 1–3개월",
  time:"대상 시작월 기준 · 봄 3–5월, 여름 6–8월, 가을 9–11월, 겨울 12–2월",
  years:"대상 시작연도 기준 · 2022년과 2026년은 일부 기간만 포함",
  checks:"연도 교차 1993–2016년 · 시간 분리 2017–2021년 5–10월 일부 · 실제 예측 230회",
  regions:"남한 178격자에 제주 5격자 포함 · 가장자리는 남북과 중복",
  prob:"Brier 기술점수는 평년 대비 개선율, ROC AUC는 무작위 기준 0.5와의 차이를 백분율로 표시",
  test:"후보와 갱신은 운영 기준과 비교하고 30년 적합은 마지막 12회에서 24년 적합과 비교합니다."
 };
 const detailed=["horizon","time","years","checks"].includes(tab);
 const ids={horizon:["extended"],time:["extended"],years:["extended"],checks:tests,regions:["operating"],prob:["operating"],test:["gates"]}[tab];
 const sources=Object.fromEntries(ids.map(id=>[id,rows(id).filter(r=>{
  if(id==="extended")return r.분할===dimension;
  if(id==="gates")return r.area==="all"&&r.group==="core";
  if(tab==="prob")return r.area==="all";
  return true;
 })]));
 const trends=["horizon","time","years"].includes(tab);
 const switchMetric=<Pick label="지표" value={metric} set={setMetric} choices={trends?allLabels:skill}/>;
 return <>
  {trends&&<>
   <SectionHeader id={"series-"+tab} title={titles[tab]+" 성능 추이"} filters={switchMetric}/>
   <Note id={"period-"+tab}>{notes[tab]} · 기법 이름을 누르면 선과 막대의 표시가 바뀝니다.</Note>
   <SeriesGrid rows={rows} tab={tab} metric={metric}/>
  </>}
  {tab==="regions"&&<MapGallery rows={rows}/>}
  <Bundle id={"summary-"+tab} title={titles[tab]+(detailed?(tab==="checks"?" 성능":" 실제 예측")+" · "+allLabels[metric]:" 결과")} sources={sources}
  controls={detailed&&!trends?switchMetric:null}>
  <div className="tileKey">{notes[tab]}{tab!=="test"&&(metric in scoreLabels?<><b className="good">＋ 양수</b><b className="bad">− 음수</b></>:"상품·구간별 상대 비교 · 청록 상위 / 주황 하위")}{detailed&&"테두리는 열별 최고"}</div>
  <div className="panorama">{keys.map(p=>{
   const {columns,names,read}=comparePanel(tab,p,sources);
   const ranks=columns.map((_,i)=>names.map(n=>merit(metric,read(n,i,metric))));
   const high=ranks.map(values=>Math.max(...values));
   return <section key={p}><h3>{products[p]}</h3>
    <div className="ocscroll"><div className="tileTable" style={{"--across":columns.length,"--min":(168+columns.length*52)+"px"}}>
     <span/>{columns.map(c=><small key={c}>{c}</small>)}
     {names.map(n=><React.Fragment key={n}>
      <span className="tileName">{detailed&&<MethodSwatch code={n}/>}{methodName(n)}</span>
      {columns.map((c,i)=>{
       const value=read(n,i,metric);
       const score=merit(metric,value);
       const top=detailed&&Number.isFinite(value)&&Math.abs(score-high[i])<1e-10;
       if(trends&&(!(metric in scoreLabels)||metric==="acc")){
        const level=1-ranks[i].filter(v=>v>score+1e-10).length/(names.length-1);
        const color=metric==="acc"?(value<0?"var(--fire)":"var(--sea)"):null;
        const background=color?"color-mix(in srgb,"+color+" "+(8+50*Math.abs(value))+"%,var(--background))":relativeColor(level);
        return <span key={c} className={"tile"+(top?" peak":"")} tabIndex={0} style={{background}}
         title={[products[p],methodName(n),c,metricTitle(metric,p),fmt(value,6)].join(" · ")}>
         <span className="scoreNumber">{fmt(value,3)}</span><span className="scoreSymbol">{top?"◆":""}</span>
        </span>;
       }
       return <Tile key={c} label={[products[p],methodName(n),c].join(" · ")} value={value}
        top={top} gate={tab==="test"&&value!=null}/>;
      })}
     </React.Fragment>)}
    </div></div>
   </section>;
  })}</div>
 </Bundle></>;
}
function Toggle({label,value,choices,set}){return <SegmentedControl ariaLabel={label} value={value} options={Object.entries(choices).map(([value,label])=>({value,label}))} onChange={set}/>;}
function Note({id,children}){return <p className="ocnote" data-editable-id={id} data-editable-narrative="true">{children}</p>}
function Frame({id,title,q,rows,children,controls,detail,display}){
 return <DataComponent id={id} title={title} queryId={q} kind="table" sourceRows={rows} displayRows={display||rows} headerControls={controls} description={detail}><div data-reviewed-rows="true">{children}</div></DataComponent>
}
function Layout({id,blocks}){
 return <SortableRegion id={"climate:"+id} label="성능 검증" variant="canvas" spacing="standard" columns={12} rows={blocks.map((group,j)=>({id:id+"-row"+j,items:group.map(v=>v[0]),kind:group.length===4?"metrics":undefined}))}>
 {blocks.flatMap(group=>group.map(([key,node])=><SortableItem key={key} id={key} label={key} kind={group.length===4?"metric":"chart"} span={12/group.length} minSpan={group.length===4?3:5}>{node}</SortableItem>))}
 </SortableRegion>
}
function MethodSwatch({code}){
 return <span className="ocswatch" style={{backgroundColor:methods[code]?.color}} aria-hidden="true"/>;
}
function MethodInfo({code,children}){
 const method=methods[code];
 return <div className="ocinfo" aria-live="polite">
 <strong><MethodSwatch code={code}/>{method.fullName}</strong>
 <span>{method.description}</span>{children}
 </div>;
}
function ScoreBar({value,domain,signed,top=false}){
 const [min,max]=domain;
 const position=x=>100*(x-min)/(max-min);
 const zero=position(0);
 const end=position(value);
 const status=signed?(value<0?"negative":"positive"):"loss";
 return <span className={"ocscorebar "+status+(top?" best":"")} style={{"--zero":zero+"%"}} aria-hidden="true">
 <span className="ocscorefill" style={{left:Math.min(zero,end)+"%",width:Math.abs(end-zero)+"%"}}/>
 </span>;
}
function ScoreLegend({m,rank=false}){
 const isSkill=m in skill;
 const reading=isSkill?"← 평년보다 낮음 · 0 평년 수준 · 평년보다 높음 →":m==="bias"?"← 과소 예측 · 0 편차 없음 · 과대 예측 →":"오른쪽으로 길수록 오차가 큽니다.";
 return <div className="ocscorelegend">
 <span><i className={"oclegendbar"+(m in skill||m==="bias"?"":" loss")} aria-hidden="true"/>{reading}</span>
 {!rank&&<span><i className="oclegendbest" aria-hidden="true"/>구간별 최고 · 공통 척도</span>}
 </div>;
}
function Heat({rows,m,field,cols,focus,click,meta}){
 const cells=cols.map(c=>rows.filter(r=>r[field]===c&&Number.isFinite(r[m])));
 const winners=cells.map(group=>best(group,m));
 const signed=m in skill||m==="bias";
 const max=Math.max(1e-9,...cells.flatMap(group=>group.map(r=>Math.abs(r[m]))));
 const domain=[signed?-max:0,max];
 return <div className="ocscroll" tabIndex="0" aria-label="기법별 성능 막대 비교">
 <table className="ocgrid" style={{"--score-width":(235+cols.length*95)+"px"}}>
 <thead><tr><th scope="col">기법</th>{cols.map((c,k)=><th scope="col" key={c}>{c}{meta?.(c,cells[k][0])}</th>)}</tr></thead>
 <tbody>{codes.map(code=><tr key={code} className={focus===code?"focus":""}>
 <th scope="row"><button type="button" title={methods[code].fullName} onClick={()=>click(code)} aria-pressed={focus===code}><MethodSwatch code={code}/>{labels[code]}</button></th>
 {cells.map((group,k)=>{
  const value=group.find(r=>r.method===code)?.[m];
  if(!Number.isFinite(value))return <td key={cols[k]} className="ocmissing" title="자료 없음">—</td>;
  const top=Math.abs((m in skill?value:Math.abs(value))-winners[k])<1e-10;
  const tooltip=labels[code]+" · "+cols[k]+" · "+fmt(value,6)+(top?" · 구간 최고":"");
  return <td key={cols[k]} title={tooltip}><span className="oc-invisible">{tooltip}</span><ScoreBar value={value} domain={domain} signed={signed} top={top}/></td>;
 })}</tr>)}</tbody></table></div>;
}

function Ranking({product,rows,m,all,focus,onSelect}){
 const sorted=rows.filter(r=>Number.isFinite(r[m])).sort((a,b)=>b[m]-a[m]);
 if(!sorted.length)return <section className="ocrank"><h3>{products[product]}</h3><p>검증 자료 없음</p></section>;
 const shown=all?sorted:sorted.filter((r,i)=>i<3||r.method==="M1"||r.method==="M6");
 const max=Math.max(0.01,Math.ceil(Math.max(0,...shown.map(r=>r[m]))*100)/100);
 const min=Math.min(-0.01,Math.floor(Math.min(0,...shown.map(r=>r[m]))*100)/100);
 const zero=-min/(max-min)*100;
 return <section className="ocrank" aria-label={products[product]+" 기법 순위"}>
 <header><h3>{products[product]}</h3><span>{labels[sorted[0].method]} 최고</span></header>
 <div className="ocrankaxis" aria-hidden="true"><span className="ocaxisrange"><span>{fmt(min*100,0)}%</span><span>{fmt(max*100,0)}%</span></span></div>
 <div className="ocrankrows">{shown.map(r=><button style={{"--method-color":methods[r.method].color}} type="button" key={r.method} className="ocrankrow" aria-pressed={r.method===focus}
 title={labels[r.method]+" · "+m.toUpperCase()+" "+fmt(r[m],6)} aria-label={labels[r.method]+" · "+m.toUpperCase()+" "+fmt(r[m],6)} onClick={()=>onSelect(r.method)}>
 <span className="ocrankname"><MethodSwatch code={r.method}/>{labels[r.method]}</span>
 <ScoreBar value={r[m]} domain={[min,max]} signed/>
 <span className="rankValue">{fmt(r[m])}</span>
 </button>)}</div>
 <div className="ocrankaxis ocrankzero" aria-hidden="true"><span style={{left:zero+"%"}}>0</span></div>
 </section>;
}

function Highlights({rows}){
 const data=rows("performance");
 return <Frame id="results-strip" q="performance" rows={data} title="평년 대비 오차 감소율 · CRPSS · 실제 예측 24년 고정 적합">
  <div className="summaryGrid">{keys.map(p=>{
   const ranked=data.filter(r=>r.product===p).sort((a,b)=>b.crpss-a.crpss);
   const raw=ranked.find(r=>r.method==="M0");
   const mean=ranked.find(r=>r.method==="M1");
   return <section key={p} className="headline">
    <h3>{products[p]} <small>{p.endsWith("week")?"W03–06":"M01–03"}</small></h3>
    <div><b className={sign(mean.crpss)}>{scoreText(mean.crpss)}</b><span>Mean Bias Correction</span></div>
    <div className="beforeAfter"><span>보정 전 {scoreText(raw.crpss)}</span><span>→</span><strong>보정 후 {scoreText(mean.crpss)}</strong></div>
    <strong><MethodSwatch code={ranked[0].method}/>{labels[ranked[0].method]} · 최고</strong>
   </section>;
  })}</div>
  <Delta data={data} m="crpss"/>
 </Frame>;
}

function Overview({rows}){
 const [m,setM]=useState("crpss");
 const [phase,setPhase]=useState("performance");
 const [focus,setFocus]=useState("M6");
 const [product,setProduct]=useState("t15m_week");
 const data=rows(phase);
 const selected=data.filter(r=>r.product===product);
 const phaseLabels={performance:"실제 예측",A:"연도 교차",AT:"시간 분리"};
 return <>
  <div className="gPair">
   <Frame id="rankVisual" q={phase} rows={selected} title={"기법별 성능 순위 · "+skill[m]}>
    <Pick label="상품" choices={products} value={product} set={setProduct}/>
    <Ranking product={product} rows={selected} m={m} all focus={focus} onSelect={setFocus}/>
    <div className="tileKey">← 평년보다 낮음　│　평년보다 높음 →</div>
   </Frame>
   <Frame id="matrix" q={phase} rows={data} title="13개 기법 × 4개 상품">
    <div className="chartSettings"><Pick label="검증" value={phase} choices={phaseLabels} set={setPhase}/>
     <Pick label="지표" value={m} choices={skill} set={setM}/></div>
    <MethodMatrix data={data} m={m} focus={focus} select={setFocus}/>
    <div className="tileKey"><b className="bad">− 악화</b><div className="ocscale"/><b className="good">＋ 개선</b>◆ 상품별 최고</div>
   </Frame>
  </div>
  <MethodInfo code={focus}/>
  <Frame id="glossary" q={phase} rows={data} title="편의보정 기법 정의">
   <dl className="ocglossary">{codes.map(code=><div key={code}>
    <dt><MethodSwatch code={code}/>{methods[code].fullName}</dt><dd>{methods[code].description}</dd>
   </div>)}</dl>
  </Frame>
  <Summary rows={rows}/>
 </>;
}

function Fields({rows}){
 const files={prcp_week,prcp_mon,t15m_week,t15m_mon};
 const [expanded,expand]=useState(null);
 const fields=rows("fields");
 return <Frame id="field-gallery" title="2026년 7월 27일 예측장 · 원시와 보정 비교" q="fields" rows={fields}>
  <div className="summaryGrid">{keys.map(p=>
   <button className="fieldPreview" type="button" key={p} aria-pressed={expanded===p} onClick={()=>expand(expanded===p?null:p)}>
    <img src={files[p]} alt={products[p]+" 원시와 보정 예측장"}/>
    {products[p]} · {fields.find(r=>r.product===p).lead} {expanded===p?"접기":"확대"}
   </button>)}</div>
   {expanded&&<img className="largeField" src={files[expanded]} alt={products[expanded]+" 확대"}/>}
 </Frame>;
}

function MapPair({rows}){
 const [product,setProduct]=useState("prcp_week");
 const [candidate,setCandidate]=useState(false);
 const [m,setMetric]=useState("crpss");
 const [point,inspect]=useState({lat:37.5,lon:127});
 const best=product.startsWith("prcp")?"M6":"M2";
 const other=candidate?best:"M1";
 const grid=rows("pairedMaps").filter(r=>r.product===product&&["M0",other].includes(r.method));
 const limit=Math.max(...grid.map(r=>Math.abs(r[m])));
 const panels=["M0",other].map(code=>grid.filter(r=>r.method===code));
 const values=panels.map(cells=>cells.find(r=>r.lat===point.lat&&r.lon===point.lon)[m]);
 return <Frame id="mapCompare" q="pairedMaps" rows={grid} title="보정 전후 비교 · ERA5 0.25° 육상 403격자">
  <div className="chartSettings">
   <Pick label="상품" choices={products} value={product} set={setProduct}/>
   <Pick label="보정" choices={{M1:labels.M1,[best]:labels[best]}} value={other} set={code=>setCandidate(code===best)}/>
   <Pick label="지표" choices={skill} value={m} set={setMetric}/>
  </div>
  <div className="gPair">{panels.map((cells,i)=><section className="geoCard" key={i}>
   <h3>{i?"보정 후":"보정 전"} · {labels[cells[0].method]} <b>{fmt(values[i])}</b></h3>
   <Surface data={cells} m={m} point={point} inspect={inspect} limit={limit}/>
  </section>)}</div>
  <div className="geoLegend">{fmt(-limit,2)}<div className="ocscale"/>{fmt(limit,2)}
   <strong>{point.lat.toFixed(2)}°N　{point.lon.toFixed(2)}°E</strong>
   <b className={sign(values[1]-values[0])}>{skill[m]} 변화 {fmt(values[1]-values[0])}</b>
  </div>
  <p className="ocfine">24년 고정 적합 · 같은 격자를 가리키거나 누르면 두 지도가 함께 바뀝니다. {geo.credit}</p>
 </Frame>;
}

export function DashboardContent(){
 const {reviewedRows:rows}=useDataApp();
 const [tab,select]=useState("overview");
 const [numbers,setNumbers]=useState(false);
 const pages={
  overview:<Overview rows={rows}/>,
  sheet:<MetricSheet rows={rows}/>,
  horizon:<><Panorama tab="horizon" rows={rows}/><CompareTime initial="리드" rows={rows}/></>,
  time:<><Panorama tab="time" rows={rows}/><CompareTime initial="계절" rows={rows}/></>,
  years:<><Panorama tab="years" rows={rows}/><CompareTime initial="연도" rows={rows}/></>,
  checks:<><MetricBars rows={rows}/><Panorama tab="checks" rows={rows}/><Methods rows={rows}/><Panorama tab="test" rows={rows}/><Decision rows={rows}/></>,
  regions:<><MapPair rows={rows}/><Fields rows={rows}/><Panorama tab="regions" rows={rows}/><Regions rows={rows}/><Panorama tab="prob" rows={rows}/><Probability rows={rows}/></>
 };
 return <article className={"ocp gemView "+(numbers?"numbers":"visual")}>
  <header className="climateHead">
   <h1>GloSea6 편의보정 종합 성능 대시보드</h1>
   <span>ERA5 0.25° 한반도 육상 403격자　·　남한 178 / 북한 225　·　13개 기법　·　과거예측 157회 × 24년　·　실제 예측 230회 (2022–2026)</span>
  </header>
  <Highlights rows={rows}/>
  <nav aria-label="결과 메뉴" className="resultNav">
   {tabs.map(t=><button key={t.id} type="button" aria-pressed={tab===t.id} onClick={()=>select(t.id)}>{t.label}</button>)}
   <button type="button" className="numberSwitch" aria-pressed={numbers} onClick={()=>setNumbers(!numbers)}>{numbers?"수치 숨기기":"수치 보기"}</button>
  </nav>
  <div key={tab} className="resultPage">{pages[tab]}</div>
 </article>;
}
import {seasons,leadsOf,scope,summarize} from "./scores.mjs";
const stages={B:"실제 예측",A:"연도 교차검증",AT:"시간 분리"};
const defaultSeries=["M1","M6","M7_history","M8_history"];
const supported={crpss:"CRPSS",rpss:"RPSS",crps:"CRPS",bias:"평균 편차"};
const choices=xs=>Object.fromEntries(xs.map(x=>[x,x]));
const stageLabel={B:"2022–2026년 발행 230회 · 24년 고정 사후 비교",A:"1993–2016년 중 한 해씩 제외 · 발행 157회 × 24개 시험연도",AT:"1993–2016년 적합 후 2017–2021년 시험 · 발행 12회 × 5년"};
function Trend({id,q,data,source,m,title,focus,cols}){
 const picked=Array.from(new Set([...defaultSeries,focus]));
 const plot=data.filter(r=>picked.includes(r.method)&&Number.isFinite(r[m]))
  .sort((a,b)=>cols.indexOf(a.구간)-cols.indexOf(b.구간))
  .map(r=>({...r,기법:labels[r.method]}));
 const selected=source.filter(r=>picked.includes(r.method));
 return <EvidenceChart id={id} queryId={q} title={title} height={268} sourceRows={selected} rows={plot}
 spec={{type:cols.length>3&&cols.every(c=>plot.some(r=>r.구간===c))?"line":"bar",x:"구간",y:m,series:"기법",xScale:"category",colors:palette,showLegend:true,showXAxisLabel:false,showYAxisLabel:false,startAtZero:true,valueDecimals:4}}/>
}
function CompareTime({rows,initial}){
 const [product,setProduct]=useState("prcp_week"),[lead,setLead]=useState(initial==="리드"?"all":"core"),[season,setSeason]=useState("all"),[year,setYear]=useState("all");
 const [m,setM]=useState("crpss"),[stage,setStage]=useState("B"),dim=initial,[focus,setFocus]=useState("M6");
 const key="monthly"+stage;
 const base=rows(key);
 const dates=Array.from(new Set(base.map(r=>String(r.fold)))).sort();
 const ids=initial==="리드"?"lead":initial==="연도"?"year":"climate";
 const byYear=dim==="연도",byLead=dim==="리드",bySeason=dim==="계절";
 const ll=byLead?"all":lead,yy=byYear?"all":year,ss=bySeason?"all":season;
 const source=scope(base,product,ll,ss,yy);
 const data=summarize(source,stage,dim);
 const cols=byYear?dates:bySeason?seasons:leadsOf(product);
 const name=metrics[m]+(m in skill?"":" ("+unit(product)+")");
 const changeStage=v=>{setStage(v);setYear("all");setSeason("all");if(v!=="B"&&!(m in supported))setM("crpss")};
 const controls=<><Pick label="상품" value={product} choices={products} set={v=>{setProduct(v);setLead("core")}}/>
 <Pick label="검증" value={stage} choices={stages} set={changeStage}/>
 <Pick label="지표" value={m} choices={stage==="B"?metrics:supported} set={setM}/></>;
 const slice=<>{!byLead&&<Pick label="리드" value={ll} choices={{core:product.endsWith("week")?"W03–06":"M01–03",...(product.endsWith("week")?{all:"W01–08"}:{}),...choices(leadsOf(product))}} set={setLead}/>}
 {!bySeason&&<Pick label="계절" value={ss} choices={{all:"전체",...choices(seasons)}} set={setSeason}/>}
 {!byYear&&<Pick label={stage==="B"?"대상 연도":"시험연도"} choices={{all:"전체",...choices(dates)}} value={yy} set={setYear}/>}</>;
 const sorted=data.filter(r=>r.method===focus).sort((a,b)=>cols.indexOf(a.구간)-cols.indexOf(b.구간));
 
 const blocks=[
 [ [ids+"-heat",<Frame id={ids+"-heat"} q={key} title={dim+"별 "+name} detail={desc[m]} rows={source} display={data}>
 <ScoreLegend m={m}/>
 <Heat rows={data} m={m} field="구간" cols={cols} focus={focus} click={setFocus} meta={(c,r)=><small>{r?r.cases.toLocaleString()+"건":"표본 없음"}</small>}/>
 <MethodInfo code={focus}/>
 <div className="ocfine">열 제목 아래는 기법당 사례 수입니다. — 표시는 검증 자료가 없는 구간입니다. {byYear?"연도를 가로지르는 월·주가 있어 시험연도와 관측연도가 다를 수 있습니다.":""}</div>
 </Frame>] ],
 [[ids+"-trend",<Trend id={ids+"-trend"} q={key} data={data} source={source} m={m} title={"기준 기법과 선택 기법 · "+name} focus={focus} cols={cols}/>]],
 [[ids+"-details",<Frame id={ids+"-details"} q={key} title={labels[focus]+" · 표본과 오차"} rows={source.filter(r=>r.method===focus)} display={sorted}>
 <details className="ocdetails"><summary>정확한 점수와 표본 수 보기</summary><DataTable searchable={false} caption="표본과 오차" rows={sorted} columns={[{field:"구간",label:dim},{field:"cases",label:"사례"},{field:"months",label:"포함 월 수"},...["crpss","rpss","crps","bias",...(stage==="B"?["mae","rmse"]:[])].map(k=>({field:k,label:metrics[k]+(k in skill?"":" ("+unit(product)+")"),renderCell:v=>fmt(v)}))]}/></details>
 </Frame>]]
 ];
 return <><SectionHeader id={ids+"Hdr"} title={products[product]+" · "+dim+"별 상세"} filters={controls}/>
 <Note id={ids+"Summary"}>{stageLabel[stage]} · {stage==="B"?"대상 시작연도 기준으로 2022년과 2026년은 일부 기간만 포함됩니다.":"시험 원천연도 기준입니다. 표본형 예측은 유한 멤버 보정을 적용했습니다."} 계절은 대상 시작월로 구분합니다. 봄 3–5월, 여름 6–8월, 가을 9–11월, 겨울 12–2월입니다.</Note>
 <div className="ocaxis">{slice}</div>
 {data.length?<Layout id={ids} blocks={blocks}/>:<div className="ocinfo">이 기간에 해당하는 검증 자료가 없습니다. 다른 계절이나 연도를 선택하세요.</div>}</>
}
function Methods({rows}){
 const [product,setProduct]=useState("prcp_week"),[lead,setLead]=useState("core"),[season,setSeason]=useState("all"),[focus,choose]=useState("M6"),[m,set]=useState("crpss");
 const ids=["A","AT","B"],src={},d=[];
 for(const s of ids){
   const q="monthly"+s,arr=scope(rows(q),product,lead,season,"all");
   src[q]=arr;
   d.push(...summarize(arr,s,"stage").map(r=>({...r,검증:stages[s]})));
 }
 const omitted=rows("time").filter(x=>x.product===product&&x.분할==="연도 제외");
 const controls=<><Pick label="상품" value={product} choices={products} set={p=>{setProduct(p);setLead("core")}}/><Toggle label="검증 지표" value={m} choices={skill} set={set}/></>;
 const slice=<><Pick label="리드" value={lead} choices={{core:product.endsWith("week")?"W03–06":"M01–03",...choices(leadsOf(product))}} set={setLead}/><Pick label="계절" choices={{all:"전체",...choices(seasons)}} value={season} set={setSeason}/></>;
 return <><SectionHeader id="testsHead" title={products[product]+" · 검증 방법 상세"} filters={controls}/>
 <Note id="methodguide">A는 24년 중 한 해씩 제외한 과거예측, A-T는 1993–2016년으로 적합한 뒤 2017–2021년만 시험한 결과입니다. 실제 예측은 230회 발행분입니다. 표본과 점수 보정 방식이 다르므로 각 열 안에서 비교하세요.</Note>
 <Layout id="checks" blocks={[[["phase-matrix",<DataComponent id="phase-matrix" title={skill[m]+" · 검증별 비교"} queryId="monthlyB" queryIds={Object.keys(src)} kind="table" displayRows={d} sourceRowsByQuery={src} headerControls={slice}>
 <div data-reviewed-rows="true">
 <div className="ocstagewinners">{ids.map(stage=>{
  const group=d.filter(r=>r.검증===stages[stage]&&Number.isFinite(r[m]));
  const winner=group.sort((a,b)=>b[m]-a[m])[0];
  return <div key={stage}><span>{stages[stage]} 최고</span><strong>{winner?<><MethodSwatch code={winner.method}/>{labels[winner.method]}</>:"표본 없음"}</strong></div>;
 })}</div>
 <ScoreLegend m={m}/><Heat rows={d} m={m} field="검증" cols={ids.map(s=>stages[s])} click={choose} focus={focus} meta={(c,r)=><small>{r?r.cases.toLocaleString()+"건":"표본 없음"}</small>}/>
 <MethodInfo code={focus}/><p className="ocfine">열별 사례 수는 발행분과 리드의 조합입니다. 과거예측은 시험연도도 구분합니다. 시간 분리는 5–10월 일부만 포함합니다.</p></div>
 </DataComponent>]],
 [["omit",<Frame id="omit" title={"한 해씩 뺀 실제 예측 · "+skill[m]} q="time" rows={omitted}>
 <p className="ocfine">아래는 위 계절·리드 선택과 별개로 전체 계절과 핵심 리드만 사용합니다. 각 열에 표시한 연도의 검증 자료만 제외하고 점수를 다시 계산했습니다. 모형은 다시 학습하지 않았습니다.</p>
 <ScoreLegend m={m}/><Heat rows={omitted} m={m} field="구간" cols={["2022","2023","2024","2025","2026"]} click={choose} focus={focus} meta={(c,r)=><small>제외 후 {r.cases}건</small>}/>
 </Frame>]] ]}/></>
}

function Surface({data,m,point:linked,inspect,limit}){
 const [local,setLocal]=useState(0);
 const point=linked?data.findIndex(v=>v.lat===linked.lat&&v.lon===linked.lon):local;
 const setPoint=i=>inspect?inspect(data[i]):setLocal(i);
 const r=data[point]||data[0];
 const max=limit||Math.max(...data.map(row=>Math.abs(row[m])),.0001);
 const project=row=>[(row.lon-123.5)*33+10,(43.5-row.lat)*42+10];
 const p=project(r);
 const move=e=>{
  const k={ArrowLeft:[-.25,0],ArrowRight:[.25,0],ArrowUp:[0,.25],ArrowDown:[0,-.25]}[e.key];
  if(!k)return;e.preventDefault();
  const i=data.findIndex(v=>v.lon===r.lon+k[0]&&v.lat===r.lat+k[1]);if(i!==-1)setPoint(i);
 };
 return <div className="ocmap"><svg viewBox="0 0 286 466" aria-label="한반도 0.25도 육상 격자 점수 지도" role="img" tabIndex={0} onKeyDown={move}>
 {[34,36,38,40,42].map(y=><g key={y}><line x1="20" x2="282" y1={project({lat:y})[1]} y2={project({lat:y})[1]} stroke="var(--border)"/><text x="0" y={project({lat:y})[1]+3} fill="var(--dim)" fontSize="9">{y}°</text></g>)}
 {data.map((v,i)=>{const [x,y]=project(v);return <rect key={i} x={x-4} y={y-5.1} width="8" height="10.2" fill={"color-mix(in srgb,"+(v[m]>=0?"var(--sea)":"var(--fire)")+" "+(10+90*Math.sqrt(Math.abs(v[m])/max))+"%,var(--background))"} onPointerEnter={()=>setPoint(i)} onClick={()=>setPoint(i)}><title>{v.lat+"°N "+v.lon+"°E · "+fmt(v[m])}</title></rect>})}
 <Boundaries/>
 <rect x={p[0]-4} y={p[1]-5} width="8" height="10" fill="none" stroke="var(--text)" strokeWidth="1.5" pointerEvents="none"/>
 </svg>{!linked&&<div><small>{r.lat.toFixed(2)}°N · {r.lon.toFixed(2)}°E</small>
 <h3 className={sign(r[m])}>{fmt(r[m])}</h3>
 <p>평균 편차　{fmt(r.bias,2)} {unit(r.product)}</p><p>MAE　{fmt(r.mae,2)} {unit(r.product)}</p>
 <p>상관계수　{fmt(r.acc,3)}</p><p>CRPS 보정 q값　{fmt(r.q,3)}</p>
 <div className="ocscale"/><div className="oclegend"><span>−{fmt(max,2)}</span><span>0</span><span>+{fmt(max,2)}</span></div><small>진할수록 절댓값이 큽니다. 상품별 범위입니다.</small>
 <input type="range" aria-label="403격자 선택" min="0" max={data.length-1} value={point} onChange={e=>setPoint(Number(e.target.value))}/></div>}</div>
}
function Regions({rows}){
 const [product,set]=useState("prcp_week"),[m,change]=useState("crpss");
 const g=rows("grid").filter(x=>x.product===product),o=rows("operating").filter(x=>x.product===product),st=rows("station").filter(x=>x.product===product);
 const title=products[product]+" · "+skill[m];
 const controls=<><Pick label="상품" value={product} choices={products} set={set}/><Toggle label="지표" value={m} choices={skill} set={change}/></>;
 return <><SectionHeader id="geography" title="지역과 독립 지점 검증" filters={controls}/>
 <Note id="geoNote">운영 Mean Bias Correction의 230회 예측장을 ERA5와 비교했습니다. 남한 178격자에 제주 5격자가 포함되고, 가장자리는 남북과 중복됩니다. 북한은 지점 검증 자료가 없습니다.</Note>
 <Layout id="regional" blocks={[[["gridmap",<Frame id="gridmap" q="grid" title={"육상 403격자 · "+title} rows={g}><Surface data={g} m={m}/></Frame>],
 ["reg",<EvidenceChart id="reg" queryId="operating" title={"지역별 운영 성능 · "+skill[m]} sourceRows={o} rows={o} spec={{type:"bar",x:"지역",y:m,valueDecimals:4,showValues:true,startAtZero:true,colors:{[m]:"#12867f"}}} height={285}>
 <DataTable caption="지역별 검증" searchable={false} rows={o} columns={[{field:"지역",label:"지역·지도"},{field:"격자",label:"격자 수"},...["crpss","rpss","acc"].map(k=>({field:k,label:k.toUpperCase(),renderCell:v=>fmt(v)}))]}/></EvidenceChart>]],
 [["asos",<EvidenceChart id="asos" queryId="station" title={"ASOS 66지점 · "+title} sourceRows={st} rows={st.map(r=>({...r,기법:labels[r.method]}))} height={248} spec={{type:"bar",x:"기법",y:m,series:"지점군",startAtZero:true,showLegend:true,valueDecimals:4}}>
 <p className="ocfine">24년 고정 적합을 사용한 Raw Forecast, Mean Bias Correction, 사전 후보의 비교입니다. 가장 가까운 ERA5 격자가 마스크 밖인 4곳은 인접 육상격자를 사용했습니다. 62곳과 4곳의 집단별 점수입니다.</p>
 </EvidenceChart>]] ]}/></>
}
function Probability({rows}){
 const [p,set]=useState("prcp_week"),[event,change]=useState("AN");
 const c=rows("calibration").filter(r=>r.product===p),d=c.filter(r=>r.event===event),pit=c.filter(r=>r.event==="PIT");
 const r=rows("operating").find(r=>r.product===p&&r.area==="all");
 const metric=[["auck","ROC AUC",r["auc_"+event]],["bssk","Brier 기술점수",r["bss_"+event.toLowerCase()]],["relk","신뢰도 오차",r["reliability_"+event]],["resk","해상도",r["resolution_"+event]]];
 const plot=d.map(v=>({...v,예측:v.mean==null?null:100*v.mean,관측:v.frequency==null?null:100*v.frequency}));
 return <><SectionHeader id="probability" title="운영 Mean Bias Correction의 확률 검증" filters={<><Pick label="상품" value={p} set={set} choices={products}/><Toggle label="범주" value={event} set={change} choices={{BN:"평년보다 낮음",AN:"평년보다 높음"}}/></>}/>
 <Note id="calNote">ERA5 403격자 · 230회. AUC는 0.5가 무작위 수준이며 Brier 기술점수는 0보다 높을수록 평년보다 낫습니다. 신뢰도 오차는 작을수록, 해상도는 클수록 좋습니다.</Note>
 <Layout id="reliability" blocks={[metric.map(([id,title,n])=>[id,<MetricCard id={id} queryId="operating" sourceRows={[r]} displayRows={[r]} title={title+" · "+event} value={fmt(n)}/>]),
 [["verify-prob",<EvidenceChart id="verify-prob" queryId="calibration" title="예측 확률과 실제 발생률 (%)" rows={plot} sourceRows={d} spec={{type:"line",x:"구간",y:"예측",fields:["예측","관측"],colors:{예측:"#607A99",관측:"#078b78"},showLegend:true,yDomain:[0,100]}} height={272}>
 <p className="ocfine">두 선이 가까울수록 신뢰도가 높습니다. 사례가 드문 구간은 아래 비중과 함께 확인하세요.</p></EvidenceChart>],
 ["binmass",<EvidenceChart id="binmass" queryId="calibration" title="확률 구간별 가중 비중 (%)" rows={d.map(v=>({...v,비중:100*v.mass}))} sourceRows={d} spec={{type:"bar",x:"구간",y:"비중",startAtZero:true}} height={272}><p className="ocfine">전체 검증 자료에서 각 예측 확률 구간이 차지하는 면적·시간 가중 비율입니다.</p></EvidenceChart>]],
 [["pit",<EvidenceChart id="pit" queryId="calibration" title="전체 예측분포의 PIT 히스토그램 (%)" rows={pit.map(v=>({...v,비중:100*v.mass,균등:10}))} sourceRows={pit} spec={{type:"bar",x:"구간",y:"비중",startAtZero:true,showValues:true,valueDecimals:2}} height={218}><p className="ocfine">관측값이 예측분포에서 차지하는 상대 순위를 10구간으로 나눴습니다. 균등분포는 각 10%입니다. 이 그래프는 선택한 상품의 전 범주를 사용합니다.</p></EvidenceChart>]]
 ]}/></>
}
function Interval({d}){
 const hi=Math.max(...d.flatMap(r=>[Math.abs(r.low90),Math.abs(r.high90)]))*1.05;
 const offset=x=>50+50*x/hi;
 return <div className="ocscroll"><div className="ocinterval"><div className="ocbar"><b>기법</b><span className="ocbounds"><span>−{fmt(hi,3)}　개선</span><span>0</span><span>악화　+{fmt(hi,3)}</span></span><b>차이 [90% 구간]</b><b>Holm p</b></div>
 {d.map(r=><div className="ocbar" key={r.method}><strong><MethodSwatch code={r.method}/>{labels[r.method]}</strong><div className="ocline"><span className="ocsegment" style={{left:offset(r.low90)+"%",width:(offset(r.high90)-offset(r.low90))+"%",background:r.high90<0?"var(--sea)":r.low90>0?"var(--fire)":"var(--secondary)"}}/><i style={{left:offset(r.crps_minus_m1)+"%"}}/></div><span>{fmt(r.crps_minus_m1)} [{fmt(r.low90)}, {fmt(r.high90)}]</span><span>{fmt(r.p_holm)}</span></div>)}
 </div></div>
}
function Decision({rows}){
 const [p,set]=useState("prcp_week"),[mode,change]=useState("B");
 const d=rows("performance").filter(r=>r.product===p&&r.method!=="M1");
 const gates=rows("gates").filter(r=>r.product===p&&r.experiment===mode);
 const qc=rows("qc");
 const details=gates.map(r=>({...r,kind:({core:"핵심",early:"W01–02",late:"W07–08"})[r.group]+" · "+({all:"전체",north:"북한",south:"남한"})[r.area]+" · "+r.metric.toUpperCase(),result:r.passed?"통과":"미통과"}));
 return <><SectionHeader id="decisions" title="채택 조건과 불확실성" filters={<Pick label="상품" value={p} choices={products} set={set}/>}/>
 <Note id="dNote">사전 후보는 기온 Mean–Variance Scaling, 강수 QDM입니다. 네 상품 모두 전체 CRPS 차이의 90% 구간 상한이 0 미만이어야 하는 우월성 조건을 충족하지 않아 Mean Bias Correction을 유지했습니다.</Note>
 <Layout id="verdict" blocks={[[["gate",<Frame id="gate" q="gates" title="사전 판정표" controls={<Toggle label="실험" choices={{B:"후보 − 운영 기법","30":"30년 − 24년",C:"갱신 − 고정"}} value={mode} set={change}/>} rows={gates} display={details}>
 <DataTable searchable={false} caption="사전 검증 판정" rows={details} columns={[{field:"kind",label:"대상"},{field:"method",label:"기법",renderCell:methodName},{field:"n",label:"사례"},{field:"periods",label:"고유 기간"},...["diff","low","high","limit"].map((f,i)=>({field:f,label:["차이","90% 하한","90% 상한","허용 한계"][i],renderCell:v=>fmt(v)})),{field:"result",label:"판정",renderCell:value=><span className={"ocverdict "+(value==="통과"?"good":"bad")}>{value}</span>}]}/>
 <p className="ocfine">{mode==="30"?"마지막 12회만 비교합니다. 평균손실이 5% 넘게 커지면 24년으로 되돌립니다. 월별 기온은 24년을 유지합니다.":"우월성은 상한이 0 미만, 비열등성은 상한이 기준 손실의 5% 이내일 때 통과합니다."} CRPS 단위는 {unit(p)}, RPS는 무단위입니다.</p></Frame>]],
 [["ci",<Frame id="ci" q="performance" title={"13개 설정 사후 비교 · 운영 기법 대비 CRPS 차이 ("+unit(p)+")"} rows={d}>
 <Interval d={d}/><p className="ocfine">왼쪽은 운영 기법보다 낮은 손실입니다. 점은 추정치, 선은 주 8개 초기일 또는 월 3개 대상 월을 단위로 2,000회 재표집한 개별 90% 구간입니다. p값은 네 상품의 48개 비교를 Holm 보정했습니다.</p></Frame>]],
 [["qa",<Frame id="qa" q="qc" title="전체 운영 파일 검산" rows={qc}>
 <DataTable rows={qc} caption="검산" searchable={false} columns={[{field:"상품",label:"상품"},{field:"files",label:"파일 수"},{field:"rows",label:"영역평균 행"},{field:"warnings",label:"산포 경고"},{field:"fallback",label:"대체 건수"}]}/><p className="ocfine">영역평균 앙상블의 표준편차가 평년의 1.2배를 넘는 행에 경고를 기록했습니다.</p></Frame>]]
 ]}/></>
}
