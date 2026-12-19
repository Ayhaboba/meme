(() => {
"use strict";
const d=JSON.parse(document.getElementById("data").textContent), $=id=>document.getElementById(id);
const cv=$("plot"), g=cv.getContext("2d");
const pick=$("case-pick"), status=$("status"), nav=$("navigate"), list=$("event-list");
const f=(n,dec=2)=>Number(n).toLocaleString("ru-RU",{maximumFractionDigits:dec});
const tm=(s,ss=true)=>new Date(Math.floor(s)*1000).toISOString().slice(11,ss?19:16);
const md=s=>new Date(Math.floor(s)*1000).toISOString().slice(5,10).split("-").reverse().join(".");
const dur=s=>s<60?Math.round(s)+" с":Math.floor(s/60)+" мин "+Math.floor(s%60)+" с";
const fmtVal=n=>f(n,n<.1?5:n<1?3:2);
const epochPretty=(s,forNext)=>{
 const dt=new Date(s);
 return dt.toISOString().slice(11,forNext?23:19);
};
const vis={case:0,size:5,log:false,lo:0,hi:0,t:null,active:null,on:null};
const now=()=>d.cases[vis.case], limits=()=>now().bounds;
const palette={up:"#52deb1",dn:"#f18189",ice:"#78cfff",sun:"#f5bd72",wait:"#c9baf9",
                soft:"#9eb1c5",no:"#52687c",grid:"#1c2a39",bg:"#0c141d",warn:"#9b6563"};
const evStyle=e=>e.policy==="wait"?["·",palette.wait,"WAIT"]:
 e.kind==="decision"?["◆",palette.ice,"Сигнал"] :
 e.kind==="buy"?["▲",palette.up,"Покупка"] :
 e.kind==="sell"?["▼",palette.dn,"Продажа"] :
 e.kind==="unknown"?["?",palette.sun,"Нет цены"] :
 ["×",palette.sun,"Таймаут"];
const sizes=[...document.querySelectorAll("[data-size]")];
let bucketMemo={}, dims={w:0,h:0,L:0,R:0,top:0,bottom:0}, drag=null, px=1;
function xs(t){ return dims.L+(dims.R-dims.L)*(t-vis.lo)/(vis.hi-vis.lo); }
function combined(sz){
 const key=vis.case+"/"+sz;
 if(bucketMemo[key])return bucketMemo[key];
 const rows=[], m=new Map();
 for(const a of now().bars){
  const t=Math.floor(a[0]/sz)*sz;
  if(!m.has(t)){const b=a.slice();b[0]=t; rows.push(b);m.set(t,b);continue;}
  const b=m.get(t);
  b[2]=Math.max(b[2],a[2]);b[3]=Math.min(b[3],a[3]);b[4]=a[4];
  for(let i=5;i<=8;i++)b[i]+=a[i];
 }
 return bucketMemo[key]={rows,m};
}
function writeStatus(s){
 const bar=s===null?combined(vis.size).rows.filter(a=>a[0]<vis.hi&&a[0]+vis.size>vis.lo).slice(-1)[0]:
  combined(vis.size).m.get(Math.floor(s/vis.size)*vis.size);
 status.replaceChildren();
 const add=(name,value)=>{const a=document.createElement("span");a.textContent=name+" ";const b=document.createElement("strong");b.textContent=value;a.appendChild(b);status.appendChild(a)};
 if(!bar){add(s===null?"Интервал":"Свеча "+tm(s), "нет записей");return;}
 add(s===null?"Последняя":"Свеча",tm(bar[0])+" UTC");
 for(const [i,l] of [[1,"O"],[2,"H"],[3,"L"],[4,"C"]])add(l,fmtVal(bar[i]));
 add("Объём",f(bar[5]+bar[6],3)+" SOL");
 add("Записей",f(bar[7],0));
 if(bar[8])add("Флаг источника",f(bar[8],0));
}
function htmlText(el,name,txt){const n=document.createElement(name); n.textContent=txt;el.appendChild(n);return n;}
function updateHeader(){
 const c=now(), s=c.stats;
 [...pick.children].forEach((b,i)=>b.setAttribute("aria-pressed",i===vis.case));
 $("instrument-name").textContent=c.mint.slice(0,7)+"…"+c.mint.slice(-6)+" / SOL · архив Pump.fun";
 $("mint").textContent=c.mint;
 const metrics=$("metrics"); metrics.replaceChildren();
 for(const [a,b] of [[dur(s.span),"длина истории"],[f(s.records,0),"записей рынка"],[s.covered15+"/"+s.total15,"непустых 15 с"],[f(s.volume,2)+" SOL","объём"]]){
  const el=document.createElement("div");el.className="metric"; htmlText(el,"strong",a);htmlText(el,"span",b);metrics.appendChild(el);
 }
 $("flag-key").hidden=s.flags===0;
 list.replaceChildren();
 for(const e of c.markers){
  const row=document.createElement("li"), btn=document.createElement("button");
  const [char,color]=evStyle(e);
  btn.type="button";btn.dataset.event=e.key;btn.dataset.kind=e.kind;
  const ic=htmlText(btn,"span",char);ic.className="icon";ic.style.color=color;
  const label=htmlText(btn,"span",e.label);label.className="evlabel";
  if(e.eff!==null)htmlText(label,"small",fmtVal(e.eff)+" nSOL/токен с издержками");
  const t=htmlText(btn,"time",tm(e.t));t.className="time";t.dateTime=new Date(e.t*1000).toISOString();
  btn.addEventListener("click",()=>jump(e.t,e.key));
  row.appendChild(btn);list.appendChild(row);
 }
 const n=$("notice");n.replaceChildren();
 if(c.after && Object.keys(c.after).length){
  htmlText(n,"strong","Дедлайн не переписываем.");
  htmlText(n,"p","Метка следующей записи: "+epochPretty(Object.values(c.after)[0],true)+" UTC, уже за пределами срока. Продажи демо нет; ставка осталась занята.");
  if(s.flags) htmlText(n,"p",f(s.flags,0)+" записей с флагом качества автора источника отмечены на свечах. Это не проверенная котировка.");
 }else{
  htmlText(n,"strong","Контроль, а не стратегия.");
  htmlText(n,"p","Этот mint выбран по заполненности свечей среди реально отмеченных случайных выходов. Маркеры принадлежат seed 2004, а не реальным ордерам.");
  htmlText(n,"p","Макс. промежуток между записями: "+dur(s.longestGap)+". Пустые интервалы не заполнены.");
 }
 n.querySelectorAll("p").forEach((e,i)=>e.style.margin=i?"5px 0 0":"4px 0 0");
}
function syncControls(){
 const [a,b]=limits(), whole=b-a, visible=vis.hi-vis.lo, room=whole-visible;
 nav.disabled=room<=.001; nav.value=room>.001?Math.round((vis.lo-a)/room*1000):0;
 $("prev").disabled=vis.lo===a;$("next").disabled=vis.hi===b;
 $("minus").disabled=visible>=whole-.01;$("plus").disabled=visible<=Math.min(18,whole)+.01;
 $("window").textContent=md(vis.lo)+" "+tm(vis.lo)+" → "+(md(vis.hi)!==md(vis.lo)?md(vis.hi)+" ":"")+tm(vis.hi)+" UTC · "+dur(visible);
 $("linear").setAttribute("aria-pressed",vis.log);
 sizes.forEach(x=>x.setAttribute("aria-pressed",Number(x.dataset.size)===vis.size));
 list.querySelectorAll("button").forEach(x=>x.setAttribute("aria-current",x.dataset.event===vis.active?"true":"false"));
}
function view(lo, hi){
 const [a,b]=limits(), len=Math.max(Math.min(hi-lo,b-a),Math.min(18,b-a));
 vis.lo=Math.max(a,Math.min(lo,b-len)); vis.hi=vis.lo+len;
 if(vis.t!==null&&(vis.t<vis.lo||vis.t>=vis.hi))vis.t=null;
 syncControls();writeStatus(vis.t);draw();
}
function full(){vis.t=null;vis.active=null;view(...limits());}
function z(factor,c=(vis.lo+vis.hi)/2){
 const r=(c-vis.lo)/(vis.hi-vis.lo), span=Math.max(18,Math.min(limits()[1]-limits()[0],factor*(vis.hi-vis.lo)));
 if(factor<1 && span<135)vis.size=1;
 if(factor>1 && span>180 && vis.size===1)vis.size=5;
 view(c-r*span,c+(1-r)*span);
}
function jump(t,key=null){
 vis.t=t;vis.active=key;vis.size=1;view(t-14,t+24);
}
function centerMarks(){
 const m=now().markers, lo=m[0].t, hi=m[m.length-1].t;
 vis.active=null;vis.t=lo;vis.size=1;view(lo-8,hi+13);
}
function choose(i){
 vis.case=i;vis.active=null;vis.t=null;vis.log=false;vis.on=null;
 vis.size=cv.clientWidth<500?15:5;
 [vis.lo,vis.hi]=limits();
 updateHeader();full();
}
function line(x1,y1,x2,y2,color,width=1,pattern=[]){
 g.beginPath();g.strokeStyle=color;g.lineWidth=width;g.setLineDash(pattern);g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke();g.setLineDash([]);
}
function label(t,x,y,color=palette.soft,sz=11,align="left",weight=480){
 g.font=weight+" "+sz+"px ui-monospace, SFMono-Regular, Consolas, monospace";
 g.fillStyle=color;g.textAlign=align;g.textBaseline="middle";g.fillText(t,x,y);
}
function stripes(a,b,y,h,fill,ink){
 if(b-a<.25)return;
 g.save();g.beginPath();g.rect(a,y,b-a,h);g.clip();g.fillStyle=fill;g.fillRect(a,y,b-a,h);
 for(let u=a-h;u<b;u+=10)line(u,y+h,u+h,y,ink,.65);
 g.restore();
}
function markShape(e,x,y,selected){
 const [ch,col]=evStyle(e);
 g.beginPath();g.arc(x,y,selected?9:7.8,0,Math.PI*2);g.fillStyle="#101924";g.fill();g.strokeStyle=col;g.lineWidth=selected?1.9:1;g.stroke();
 label(ch,x,y,col,14,"center",700);
}
function draw(){
 const w=cv.clientWidth,h=cv.clientHeight;
 if(!w||!h||vis.hi<=vis.lo)return;
 px=Math.min(window.devicePixelRatio||1,2.25);
 const needW=Math.round(w*px),needH=Math.round(h*px);
 if(cv.width!==needW||cv.height!==needH){cv.width=needW;cv.height=needH;}
 g.setTransform(px,0,0,px,0,0);g.clearRect(0,0,w,h);g.fillStyle=palette.bg;g.fillRect(0,0,w,h);
 const narrow=w<550;
 dims={w,h,L:narrow?41:58,R:w-11,top:22,bottom:h-105};
 const {L,R,top,bottom}=dims, volBase=h-69, volTop=bottom+5, evY=h-41, utcY=h-14, c=now();
 const range=vis.hi-vis.lo, candles=combined(vis.size), shown=candles.rows.filter(b=>b[0]+vis.size>vis.lo&&b[0]<vis.hi);
 const marks=c.markers.filter(e=>vis.lo<=e.t&&e.t<vis.hi);
 let lo=shown.length?Math.min(...shown.map(b=>b[3])):.1;
 let hi=shown.length?Math.max(...shown.map(b=>b[2])):1;
 for(const e of marks){ if(e.eff===null)continue;hi=Math.max(hi,e.eff);if(e.eff>0)lo=Math.min(lo,e.eff); }
 const project=(v)=>vis.log?Math.log(Math.max(lo/10,v)):v;
 let lowP=project(lo),highP=project(hi);
 const pad=(highP-lowP||Math.max(Math.abs(highP)*.06,.02))*.11;
 lowP=vis.log?lowP-pad:Math.max(0,lowP-pad); highP+=pad;
 const yc=v=>bottom-4-(project(v)-lowP)/(highP-lowP)*(bottom-4-top);
 const yGrid=(t)=>bottom-4-t*(bottom-4-top);
 const maxV=Math.max(0.01,...shown.map(a=>a[5]+a[6]));
 g.fillStyle="#101a26";g.fillRect(L,bottom+1,R-L,volBase-bottom);g.fillRect(L,volBase+4,R-L,evY+12-volBase-4);
 // Gaps remain missing, not zero or synthesized prices. Hatch one contiguous span at a time.
 let absent=null;
 for(let t=Math.floor(vis.lo/vis.size)*vis.size;t<=vis.hi;t+=vis.size){
  if(t<vis.hi&&!candles.m.has(t)){if(absent===null)absent=t;}
  else if(absent!==null){
   stripes(Math.max(L,xs(absent)),Math.min(R,xs(t)),top,volBase-top,"#141d28","#62503c"); absent=null;
  }
 }
 if(absent!==null)stripes(Math.max(L,xs(absent)),R,top,volBase-top,"#141d28","#62503c");
 const nTicks=5;
 for(let i=0;i<nTicks;i++){
  const t=i/(nTicks-1),y=yGrid(t),v=vis.log?Math.exp(lowP+t*(highP-lowP)):lowP+t*(highP-lowP);
  line(L,y,R,y,palette.grid);
  label(fmtVal(v),L-5,y,palette.soft,narrow?9:10,"right");
 }
 const steps=[1,2,5,10,15,20,30,60,120,180,300,600,900];
 const step=steps.find(x=>x>=range/(narrow?4.6:8))||900;
 for(let t=Math.ceil(vis.lo/step)*step;t<vis.hi;t+=step){
  const x=xs(t);
  line(x,top,x,volBase,"#1d2b37",1);
  if(x>=L+20&&x<=R-20)label(tm(t,step<60),x,utcY,palette.soft,narrow?9:10,"center");
 }
 label("nSOL/токен",L,9,palette.soft,10);
 label("объём",L-5,bottom+11,palette.soft,narrow?8:9,"right");
 label("SOL",L-5,volBase-4,palette.soft,narrow?8:9,"right");
 label("демо",L-5,evY,palette.soft,narrow?8:9,"right");
 label("UTC",L-5,utcY,palette.soft,narrow?8:9,"right");
 line(L,volBase,R,volBase,palette.grid);line(L,evY+13,R,evY+13,palette.grid);
 g.save();g.beginPath();g.rect(L,top,R-L,evY+14-top);g.clip();
 const tw=(R-L)*vis.size/range,bw=Math.max(1,Math.min(16,tw*.70));
 for(const a of shown){
  const x=xs(a[0]+vis.size/2),col=a[4]>=a[1]?palette.up:palette.dn;
  if(a[8]){
   g.fillStyle="#89594923";g.fillRect(x-tw*.5,top,tw,volBase-top);
   g.fillStyle="#9f6b6b";g.fillRect(x-tw*.5,top,Math.max(1,tw),2);
  }
  line(x,yc(a[2]),x,yc(a[3]),col,tw>4?1.2:1);
  const y=Math.min(yc(a[1]),yc(a[4])), bh=Math.max(1.6,Math.abs(yc(a[1])-yc(a[4])));
  g.fillStyle=col;g.fillRect(x-bw/2,y,bw,bh);
  const vb=a[5]/maxV*(volBase-volTop-2),vs=a[6]/maxV*(volBase-volTop-2);
  if(vb){g.fillStyle="#338e78";g.fillRect(x-bw/2,volBase-vb,bw,vb);}
  if(vs){g.fillStyle="#9f5863";g.fillRect(x-bw/2,volBase-vb-vs,bw,vs);}
 }
 if(c.cutoff>=vis.lo&&c.cutoff<vis.hi){
  const x=xs(c.cutoff);line(x,top,x,volBase,"#657a94",1,[4,4]);
  const xx=Math.min(R-(narrow?32:91),x+4);
  g.fillStyle="#162638";g.fillRect(xx-1,top+3,narrow?30:82,15);
  label(narrow?"80 с":"срез 80 с",xx+3,top+10,"#a4c4e3",9);
 }
 for(const e of marks){
  const x=xs(e.t),[_,col]=evStyle(e),active=vis.active===e.key;
  line(x,top,x,evY+10,col+(active?"9a":"3c"),active?1.5:1,[3,4]);
  if(e.eff!==null){
   const y=Math.max(top+9,Math.min(bottom-9,yc(e.eff)));
   markShape(e,x,y,active);
  }
 }
 g.restore();
 const layouts=[];
 for(const e of marks){
  let x=xs(e.t);
  if(layouts.length)x=Math.max(x,layouts[layouts.length-1].x+17);
  layouts.push({e,x});
 }
 if(layouts.length){
  let off=Math.max(0,layouts[layouts.length-1].x-(R-9));
  if(layouts[0].x-off<L+9)off=layouts[0].x-(L+9);
  for(const a of layouts){
   const x=Math.max(L+9,Math.min(R-9,a.x-off)),sx=xs(a.e.t);
   line(sx,evY-11,x,evY-4,"#67798f",1);markShape(a.e,x,evY,vis.active===a.e.key);
  }
 }
 const ht=vis.on??vis.t;
 if(ht!==null && vis.lo<=ht&&ht<vis.hi){
  const x=xs(ht);line(x,top,x,evY+11,"#abbed4a9",1,[3,4]);
  const a=Math.max(L,Math.min(x-28,R-55));g.fillStyle="#26374c";g.fillRect(a,utcY-9,55,18);
  label(tm(ht),a+27.5,utcY,"#f2f7fa",10,"center");
 }
 cv.setAttribute("aria-label",c.name+". "+shown.length+" свечей "+vis.size+" с, архивные цены nSOL за токен, объём SOL.");
}
function pos(e){
 const b=cv.getBoundingClientRect();return e.clientX-b.left;
}
function timFor(x){return vis.lo+(x-dims.L)/(dims.R-dims.L)*(vis.hi-vis.lo);}
cv.addEventListener("pointerdown",e=>{
 if(e.button!==0||pos(e)<dims.L||pos(e)>dims.R)return;
 drag={x:pos(e),y:e.clientY,lo:vis.lo,hi:vis.hi,dx:0,canceled:false};
 if(e.pointerType==="mouse")cv.setPointerCapture(e.pointerId);
});
cv.addEventListener("pointermove",e=>{
 const x=pos(e), y=e.clientY;
 if(drag){
  drag.dx=x-drag.x;
  if(Math.abs(y-drag.y)>18&&Math.abs(drag.dx)<8){drag.canceled=true;return;}
  if(Math.abs(drag.dx)>5&&!drag.canceled){
   cv.setPointerCapture(e.pointerId);const dt=-drag.dx*(drag.hi-drag.lo)/(dims.R-dims.L);
   vis.on=null;view(drag.lo+dt,drag.hi+dt);return;
  }
 }
 vis.on=x>=dims.L&&x<=dims.R?timFor(x):null;
 if(e.pointerType==="mouse"){writeStatus(vis.on??vis.t);draw();}
});
cv.addEventListener("pointerup",e=>{
 if(drag&&Math.abs(drag.dx)<6&&!drag.canceled){vis.t=timFor(pos(e));vis.active=null;vis.on=null;
  syncControls();writeStatus(vis.t);draw();
 }
 drag=null;
});
cv.addEventListener("pointercancel",()=>{drag=null;vis.on=null;draw();});
cv.addEventListener("pointerleave",()=>{vis.on=null;writeStatus(vis.t);draw();});
cv.addEventListener("wheel",e=>{
 if(!e.ctrlKey&&!e.metaKey)return;e.preventDefault();
 const x=pos(e);
 if(x<dims.L||x>dims.R)return;z(e.deltaY>0?1.34:.75,timFor(x));
 },{passive:false});
function shift(frac){const t=(vis.hi-vis.lo)*frac;view(vis.lo+t,vis.hi+t);}
cv.addEventListener("keydown",e=>{
 if(e.key==="ArrowLeft")shift(-.23);
 else if(e.key==="ArrowRight")shift(.23);
 else if(e.key==="+")z(.6);
 else if(e.key==="-")z(1.55);
 else if(e.key==="Home")full();
 else return;
 e.preventDefault();
});
for(const b of sizes)b.addEventListener("click",()=>{vis.size=Number(b.dataset.size);syncControls();writeStatus(vis.t);draw();});
$("linear").addEventListener("click",()=>{vis.log=!vis.log;syncControls();draw();});
$("minus").addEventListener("click",()=>z(1.65));
$("plus").addEventListener("click",()=>z(.60,vis.t??(vis.lo+vis.hi)/2));
$("full").addEventListener("click",full);
$("focus").addEventListener("click",centerMarks);
$("prev").addEventListener("click",()=>shift(-.30));
$("next").addEventListener("click",()=>shift(.30));
nav.addEventListener("input",()=>{
 const span=vis.hi-vis.lo,[a,b]=limits(),lo=a+(b-a-span)*Number(nav.value)/1000;
 view(lo,lo+span);
});
$("copy").addEventListener("click",async()=>{
 const b=$("copy"), old="⎘";let ok=false;
 try{await navigator.clipboard.writeText(now().mint);ok=true;}catch(_){
  const r=document.createRange();r.selectNodeContents($("mint"));const s=window.getSelection();s.removeAllRanges();s.addRange(r);
 }
 b.textContent=ok?"✓":"…";setTimeout(()=>{b.textContent=old},1000);
});
for(const [i,c] of d.cases.entries()){
 const b=document.createElement("button");
 b.type="button";b.dataset.case=i;
 htmlText(b,"span",c.name).className="pick-name";
 htmlText(b,"span",dur(c.stats.span)+" · "+f(c.stats.records,0)).className="pick-stat";
 b.addEventListener("click",()=>choose(i));pick.appendChild(b);
}
new ResizeObserver(draw).observe(cv);
choose(0);
})();
