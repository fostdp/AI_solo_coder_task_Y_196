const Activations = {
  relu:     { fn: x => x > 0 ? x : 0,           deriv: a => a > 0 ? 1 : 0,   initScale: n => Math.sqrt(2.0 / n) },
  tanh:     { fn: x => Math.tanh(x),              deriv: a => 1 - a * a,       initScale: n => Math.sqrt(1.0 / n) },
  sigmoid:  { fn: x => 1/(1+Math.exp(-Math.max(-500,Math.min(500,x)))), deriv: a => a*(1-a), initScale: n => Math.sqrt(1.0 / n) },
  get(name) { return this[name] || this.relu; }
};
const Losses = {
  bce: {
    compute(o,t){const e=1e-10;const p=Math.min(Math.max(o[0],e),1-e);return -t[0]*Math.log(p)-(1-t[0])*Math.log(1-p)},
    outputDelta(o,t){return [o[0]-t[0]]},
    batchLoss(nn,d){let s=0;const e=1e-10;for(const x of d){const o=nn.forward(x.input);const p=Math.min(Math.max(o[0],e),1-e);s+=-x.target[0]*Math.log(p)-(1-x.target[0])*Math.log(1-p)}return s/d.length}
  },
  mse: {
    compute(o,t){const d=o[0]-t[0];return d*d},
    outputDelta(o,t){const a=o[0];return [2*(a-t[0])*a*(1-a)]},
    batchLoss(nn,d){let s=0;for(const x of d){const o=nn.forward(x.input);const v=o[0]-x.target[0];s+=v*v}return s/d.length}
  },
  get(n){return this[n]||this.bce}
};
const WeightDist = {
  compute(w){let s=0,sq=0,mn=Infinity,mx=-Infinity,c=0;const v=[];for(let j=0;j<w.length;j++)for(let k=0;k<w[j].length;k++){const x=w[j][k];s+=x;sq+=x*x;c++;if(x<mn)mn=x;if(x>mx)mx=x;v.push(x)}
    const mean=s/c,std=Math.sqrt(sq/c-mean*mean);v.sort((a,b)=>a-b);
    const p25=v[Math.floor(c*.25)]||mn,p50=v[Math.floor(c*.50)]||mean,p75=v[Math.floor(c*.75)]||mx;
    const nb=10,rng=mx-mn||1,bins=new Array(nb).fill(0);for(const x of v){const i=Math.min(Math.floor((x-mn)/rng*nb),nb-1);bins[i]++}
    const be=[];for(let i=0;i<=nb;i++)be.push(mn+rng*i/nb);
    return{mean,std,min:mn,max:mx,count:c,p25,p50,p75,bins,binEdges:be}}
};

class SGDOptimizer{
  constructor(net,lr,mom){this.net=net;this.lr=lr;this.momentum=mom;this.velW=[];this.velB=[];
    for(let l=0;l<net.weights.length;l++){const w=net.weights[l];this.velW.push(w.map(r=>new Float64Array(r.length)));this.velB.push(new Float64Array(w.length))}}
  step(deltas,acts){const mu=this.momentum,lr=this.lr;for(let l=0;l<this.net.weights.length;l++){const d=deltas[l],a=acts[l],w=this.net.weights[l],b=this.net.biases[l],vw=this.velW[l],vb=this.velB[l];
    for(let j=0;j<w.length;j++){for(let k=0;k<w[j].length;k++){const g=d[j]*a[k];vw[j][k]=mu*vw[j][k]+lr*g;w[j][k]-=vw[j][k]}vb[j]=mu*vb[j]+lr*d[j];b[j]-=vb[j]}}}
  setParams(lr,mom){this.lr=lr;this.momentum=mom}
  getState(){return{velW:this.velW.map(wl=>wl.map(r=>Array.from(r))),velB:this.velB.map(bl=>Array.from(bl)),lr:this.lr,momentum:this.momentum}}
  loadState(st){this.lr=st.lr||this.lr;this.momentum=st.momentum||this.momentum;this.velW=[];this.velB=[];
    for(let l=0;l<this.net.weights.length;l++){if(st.velW&&st.velW[l]){this.velW.push(st.velW[l].map(r=>Float64Array.from(r)));this.velB.push(Float64Array.from(st.velB[l]||[]))}else{const w=this.net.weights[l];this.velW.push(w.map(r=>new Float64Array(r.length)));this.velB.push(new Float64Array(w.length))}}}
}

class NeuralNetwork{
  constructor(){this.layerSizes=[];this.weights=[];this.biases=[];this.activations=[];this.deltas=[];this.layerActs=[];this.actFn='relu';this.lossFn='bce';this.gradNorms=[];this.weightStats=[];this.actStats=[];this.optimizer=null}
  init(sizes,actFn,lossFn){this.layerSizes=sizes;this.actFn=actFn||'relu';this.lossFn=lossFn||'bce';this.weights=[];this.biases=[];this.activations=[];this.deltas=[];this.gradNorms=[];this.weightStats=[];this.actStats=[];
    this.layerActs=[];for(let i=0;i<sizes.length-1;i++)this.layerActs.push(i===sizes.length-2?'sigmoid':this.actFn);
    for(let i=0;i<sizes.length-1;i++){const rows=sizes[i+1],cols=sizes[i];const ao=Activations.get(this.layerActs[i]);const s=ao.initScale(cols);const w=[];
      for(let r=0;r<rows;r++){const wr=[];for(let c=0;c<cols;c++)wr.push((Math.random()*2-1)*s);w.push(wr)}this.weights.push(w);this.biases.push(new Float64Array(rows));this.gradNorms.push(0)}
    this.optimizer=new SGDOptimizer(this,0.03,0)}
  forward(input){this.activations=[input.slice()];let cur=input;for(let l=0;l<this.weights.length;l++){const w=this.weights[l],b=this.biases[l];const ao=Activations.get(this.layerActs[l]);const a=[];
    for(let j=0;j<w.length;j++){let s=b[j];for(let k=0;k<cur.length;k++)s+=w[j][k]*cur[k];a.push(ao.fn(s))}this.activations.push(a);cur=a}return cur}
  backward(target){const L=this.weights.length;this.deltas=new Array(L);const lo=Losses.get(this.lossFn);const oA=this.activations[L];this.deltas[L-1]=lo.outputDelta(oA,target);
    for(let l=L-2;l>=0;l--){const d=[],nd=this.deltas[l+1],nw=this.weights[l+1],a=this.activations[l+1];const ao=Activations.get(this.layerActs[l]);
      for(let j=0;j<a.length;j++){let es=0;for(let k=0;k<nd.length;k++)es+=nd[k]*nw[k][j];d.push(es*ao.deriv(a[j]))}this.deltas[l]=d}
    this.optimizer.step(this.deltas,this.activations);
    for(let l=0;l<L;l++){const d=this.deltas[l],a=this.activations[l],w=this.weights[l];let gs=0;for(let j=0;j<w.length;j++){for(let k=0;k<w[j].length;k++)gs+=d[j]*d[j]*a[k]*a[k];gs+=d[j]*d[j]}this.gradNorms[l]=Math.sqrt(gs/(w.length*(w[0].length+1)))}
    this.weightStats=this.weights.map(wl=>WeightDist.compute(wl));this.actStats=[];
    for(let l=1;l<this.activations.length;l++){const a=this.activations[l];let s=0,sq=0,mn=Infinity,mx=-Infinity;for(let j=0;j<a.length;j++){s+=a[j];sq+=a[j]*a[j];if(a[j]<mn)mn=a[j];if(a[j]>mx)mx=a[j]}
      const mean=s/a.length,std=Math.sqrt(sq/a.length-mean*mean);const dead=this.actFn==='relu'&&l<this.activations.length-1?a.filter(v=>v===0).length/a.length:0;
      this.actStats.push({mean,std,min:mn,max:mx,deadRatio:dead})}}
  loss(data){return Losses.get(this.lossFn).batchLoss(this,data)}
  accuracy(data){let c=0;for(const s of data){const o=this.forward(s.input);if((o[0]>.5?1:0)===(s.target[0]>.5?1:0))c++}return c/data.length}
  trainEpoch(data){const sh=data.slice();for(let i=sh.length-1;i>0;i--){const j=Math.random()*(i+1)|0;[sh[i],sh[j]]=[sh[j],sh[i]]}for(const s of sh){this.forward(s.input);this.backward(s.target)}return this.loss(data)}
  predict(input){return this.forward(input)}
  getState(){return{layerSizes:this.layerSizes.slice(),weights:this.weights.map(wl=>wl.map(r=>r.slice())),biases:this.biases.map(bl=>Array.from(bl)),actFn:this.actFn,lossFn:this.lossFn,layerActs:this.layerActs.slice(),gradNorms:this.gradNorms.slice(),weightStats:this.weightStats.map(s=>Object.assign({},s)),actStats:this.actStats.map(s=>Object.assign({},s)),optimizer:this.optimizer?this.optimizer.getState():null}}
  loadState(st){this.layerSizes=st.layerSizes.slice();this.weights=st.weights.map(wl=>wl.map(r=>r.slice()));this.biases=st.biases.map(bl=>Float64Array.from(bl));this.actFn=st.actFn||'relu';this.lossFn=st.lossFn||'bce';this.layerActs=st.layerActs?st.layerActs.slice():[];this.gradNorms=st.gradNorms?st.gradNorms.slice():[];this.weightStats=st.weightStats?st.weightStats.map(s=>Object.assign({},s)):[];this.actStats=st.actStats?st.actStats.map(s=>Object.assign({},s)):[];
    if(!this.layerActs.length){this.layerActs=[];for(let i=0;i<this.weights.length;i++)this.layerActs.push(i===this.weights.length-1?'sigmoid':this.actFn)}
    this.optimizer=new SGDOptimizer(this,0.03,0);if(st.optimizer)this.optimizer.loadState(st.optimizer);for(let i=0;i<this.weights.length;i++)if(this.gradNorms.length<=i)this.gradNorms.push(0)}
}

function genData(type,n){const d=[];
  if(type==='circle')for(let i=0;i<n;i++){const x=Math.random()*2-1,y=Math.random()*2-1;d.push({input:[x,y],target:[Math.sqrt(x*x+y*y)<.55?1:0]})}
  else if(type==='xor')for(let i=0;i<n;i++){const x=Math.random()*2-1,y=Math.random()*2-1;d.push({input:[x,y],target:[x*y>0?1:0]})}
  else if(type==='spiral'){const p=n>>1;for(let c=0;c<2;c++)for(let i=0;i<p;i++){const r=i/p,t=c*Math.PI+r*4*Math.PI+(Math.random()-.5)*.25;d.push({input:[r*Math.cos(t),r*Math.sin(t)],target:[c===0?1:0]})}}
  else if(type==='moon'){const h=n>>1;for(let i=0;i<h;i++){const a=Math.PI*i/h;d.push({input:[Math.cos(a)*.7+(Math.random()-.5)*.12,Math.sin(a)*.7+(Math.random()-.5)*.12],target:[1]})}
    for(let i=0;i<h;i++){const a=Math.PI*i/h;d.push({input:[.5-Math.cos(a)*.7+(Math.random()-.5)*.12,-.2-Math.sin(a)*.7+(Math.random()-.5)*.12],target:[0]})}}
  return d}

let nn=null,trainData=[],lossHist=[],epoch=0,training=false,rafId=null,sessId=null,snapCt=0;
let particles=[];let worker=null;let archLayers=[2,6,6,1];
let compareSelectedIds=new Set();let compareCurves=[];let currentTab='train';
const $=id=>document.getElementById(id);

function switchTab(tab,btn){currentTab=tab;document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));document.querySelectorAll('.tab-content').forEach(c=>c.classList.remove('active'));
  btn.classList.add('active');$('tab-'+tab).classList.add('active');
  if(tab==='compare'){loadCompareList();setTimeout(drawCompare,50)}
  if(tab==='search'){loadSearchHistory();setTimeout(drawSearchResults,50)}}

function initWorker(){if(worker)worker.terminate();worker=new Worker('nn-worker.js');
  worker.onmessage=function(e){const m=e.data;
    if(m.type==='initialized'){nn=new NeuralNetwork();nn.loadState(m.state);updateWorkerBadge(true);drawAll()}
    else if(m.type==='epochComplete'){lossHist.push(m.loss);epoch=m.epoch;if(nn){nn.gradNorms=m.gradNorms;nn.weightStats=m.weightStats;nn.actStats=m.actStats}spawnParticles();updateStats(m.loss,nn?nn.accuracy(trainData):0);drawAll()}
    else if(m.type==='batchComplete'){for(const l of m.losses)lossHist.push(l);epoch=m.epoch;if(nn)nn.loadState(m.state);spawnParticles();updateStats(m.losses[m.losses.length-1],m.accuracy);drawAll();if(snapCt>=50){snapCt=0;autoSnap()}}
  };
  worker.onerror=function(){updateWorkerBadge(false)}}

function updateWorkerBadge(running){const b=$('workerBadge');b.textContent=running?'Worker':'stopped';b.className='worker-badge '+(running?'running':'stopped')}

function getSizes(){return archLayers.slice()}

function renderArchEditor(){const el=$('archEditor');const colors=['#638cff','#a78bfa','#f472b6','#34d399','#fbbf24','#f87171','#818cf8'];
  let html='';for(let i=0;i<archLayers.length;i++){if(i>0)html+='<span class="arch-arrow">→</span>';
    const isI=i===0,isO=i===archLayers.length-1;const c=colors[i%colors.length];
    const cls=isI?'arch-layer input-layer':isO?'arch-layer output-layer':'arch-layer';
    const name=isI?'IN':isO?'OUT':'H'+i;const act=isI?'':isO?'sigmoid':$('selAct').value;
    html+=`<div class="${cls}" style="border-color:${c}30" onclick="editArchLayer(${i})">`;
    html+=`<span class="al-name">${name}</span><span class="al-val" style="color:${c}">${archLayers[i]}</span><span class="al-act">${act}</span>`;
    if(!isI&&!isO)html+=`<span class="al-del" onclick="event.stopPropagation();removeArchLayer(${i})">✕</span>`;
    html+='</div>'}
  html+='<span class="arch-add" onclick="addArchLayer()">+</span>';el.innerHTML=html}

function editArchLayer(idx){const isI=idx===0,isO=idx===archLayers.length-1;const min=isI?2:isO?1:2,max=isI?4:isO?4:32;
  const cur=archLayers[idx];archLayers[idx]=Math.min(Math.max(cur+1,min),max);if(archLayers[idx]===cur&&cur>min)archLayers[idx]=cur-1;renderArchEditor()}
function addArchLayer(){if(archLayers.length>=8)return;const idx=archLayers.length-1;archLayers.splice(idx,0,archLayers[idx-1]||6);renderArchEditor()}
function removeArchLayer(idx){if(archLayers.length<=3)return;archLayers.splice(idx,1);renderArchEditor()}
function applyArch(){resetNet()}

function initNet(){nn=new NeuralNetwork();nn.init(getSizes(),$('selAct').value,$('selLoss').value);nn.optimizer.setParams(+$('sLR').value,+$('sMom').value);
  trainData=genData($('selDS').value,+$('sDS').value);lossHist=[];epoch=0;snapCt=0;particles=[];
  if(typeof Worker!=='undefined'){initWorker();worker.postMessage({type:'init',config:{layerSizes:getSizes(),actFn:$('selAct').value,lossFn:$('selLoss').value,lr:+$('sLR').value,momentum:+$('sMom').value,dataset:$('selDS').value,samples:+$('sDS').value}})}
  updateStats(0,0);renderArchEditor();drawAll()}

function resetNet(){training=false;$('btnTrain').textContent='▶ 训练';$('btnTrain').className='btn btn-go';if(rafId)cancelAnimationFrame(rafId);initNet()}
function toggleTrain(){training=!training;const b=$('btnTrain');if(training){b.textContent='⏸ 暂停';b.className='btn btn-stop';trainLoop()}else{b.textContent='▶ 继续';b.className='btn btn-go';if(rafId)cancelAnimationFrame(rafId)}}

function stepOnce(){if(!nn)return;nn.optimizer.setParams(+$('sLR').value,+$('sMom').value);
  if(worker){worker.postMessage({type:'trainEpoch',lr:+$('sLR').value,momentum:+$('sMom').value})}
  else{const l=nn.trainEpoch(trainData);epoch++;lossHist.push(l);spawnParticles();updateStats(l,nn.accuracy(trainData));drawAll()}}

function trainLoop(){if(!training)return;const lr=+$('sLR').value,mom=+$('sMom').value,sp=+$('sSP').value;
  if(worker){worker.postMessage({type:'trainBatch',steps:sp,lr,momentum:mom});snapCt+=sp;rafId=requestAnimationFrame(trainLoop)}
  else{nn.optimizer.setParams(lr,mom);let loss=0;for(let i=0;i<sp;i++){loss=nn.trainEpoch(trainData);epoch++;lossHist.push(loss);snapCt++}
    spawnParticles();updateStats(loss,nn.accuracy(trainData));drawAll();if(snapCt>=50){snapCt=0;autoSnap()}rafId=requestAnimationFrame(trainLoop)}}

function spawnParticles(){if(!nn||!nn.optimizer)return;const vw=nn.optimizer.velW;
  for(let l=0;l<vw.length;l++)for(let j=0;j<vw[l].length;j++)for(let k=0;k<vw[l][j].length;k++)if(Math.abs(vw[l][j][k])>.005&&Math.random()<.08)particles.push({l,j,k,t:0,maxT:20+Math.random()*15});
  if(particles.length>200)particles=particles.slice(-200)}

function autoSnap(){if(!sessId)return;const st=nn.getState();
  fetch(`/api/sessions/${sessId}/snapshots`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({epoch,loss:lossHist[lossHist.length-1],weights:st.weights,biases:st.biases,grad_norms:st.gradNorms,weight_stats:st.weightStats,activation_stats:st.actStats,optimizer_state:st.optimizer})}).catch(()=>{})}

function updateStats(loss,acc){$('stEp').textContent=epoch;$('stLoss').textContent=loss>0?loss.toFixed(4):'—';$('stAcc').textContent=acc>0?(acc*100).toFixed(1)+'%':'—';$('stMom').textContent=(+$('sMom').value).toFixed(2);
  const d=$('diagInfo');if(!nn||!nn.gradNorms.length){d.innerHTML='';return}
  const mx=Math.max(...nn.gradNorms,1e-10),mn=Math.min(...nn.gradNorms),ratio=mx/(mn||1e-10);let h='';
  if(ratio>100)h+=`<span style="color:#f472b6">⚠ 梯度爆炸</span> ${ratio.toFixed(0)}:1<br>`;else if(mn<.001&&nn.gradNorms.length>2)h+=`<span style="color:#fbbf24">⚠ 梯度消失</span> ${mn.toExponential(1)}<br>`;
  if(nn.actStats.length){const dm=Math.max(...nn.actStats.filter(s=>s.deadRatio>0).map(s=>s.deadRatio),0);if(dm>.5)h+=`<span style="color:#f87171">⚠ 死神经元</span> ${(dm*100).toFixed(0)}%<br>`}
  if(nn.weightStats.length)h+=`<span style="color:#638cff">σ</span> ${nn.weightStats.map((s,i)=>`L${i}:${s.std.toFixed(2)}`).join(' ')}<br>`;
  if(nn.optimizer&&nn.optimizer.momentum>0){let vs=0,vc=0;for(const wl of nn.optimizer.velW)for(const r of wl)for(const v of r){vs+=v*v;vc++}h+=`<span style="color:#818cf8">||v||</span>=${Math.sqrt(vs/(vc||1)).toFixed(4)}`}
  d.innerHTML=h}

function setupCanvas(cv){const r=cv.parentElement.getBoundingClientRect();const dpr=window.devicePixelRatio||1;const w=Math.floor(r.width),h=Math.floor(r.height);
  if(cv.width!==w*dpr||cv.height!==h*dpr){cv.width=w*dpr;cv.height=h*dpr;cv.style.width=w+'px';cv.style.height=h+'px';return true}return false}

function drawAll(){drawNetwork();drawBoundary();drawLoss()}

function drawNetwork(){const cv=$('cvNet'),ctx=cv.getContext('2d');setupCanvas(cv);const dpr=window.devicePixelRatio||1;ctx.setTransform(dpr,0,0,dpr,0,0);
  const r=cv.parentElement.getBoundingClientRect(),W=r.width,H=r.height;ctx.clearRect(0,0,W,H);if(!nn||!nn.layerSizes.length)return;
  const sz=nn.layerSizes,L=sz.length,px=45,py=28,lsp=(W-px*2)/(L-1),mxN=Math.max(...sz),nsp=Math.min(26,(H-py*2)/(mxN-1||1));
  const pos=[];for(let l=0;l<L;l++){const lp=[],n=sz[l],th=(n-1)*nsp,sy=(H-th)/2;for(let i=0;i<n;i++)lp.push({x:px+l*lsp,y:sy+i*nsp});pos.push(lp)}
  if(nn.weights.length){const vw=nn.optimizer?nn.optimizer.velW:null;
    for(let l=0;l<nn.weights.length;l++){const w=nn.weights[l];for(let j=0;j<w.length;j++)for(let k=0;k<w[j].length;k++){const f=pos[l][k],t=pos[l+1][j],wt=w[j][k],aw=Math.min(Math.abs(wt),2),al=.05+.45*(aw/2);
      const v=vw&&vw[l]&&vw[l][j]?Math.min(Math.abs(vw[l][j][k])*50,1):0;let cr,cg,cb;if(wt>0){cr=99+100*v|0;cg=160;cb=255}else{cr=244;cg=114+40*v|0;cb=182}
      ctx.beginPath();ctx.moveTo(f.x,f.y);ctx.lineTo(t.x,t.y);ctx.strokeStyle=`rgba(${cr},${cg},${cb},${al.toFixed(2)})`;ctx.lineWidth=.3+aw*1.2;ctx.stroke()}}}
  for(let pi=particles.length-1;pi>=0;pi--){const p=particles[pi];p.t++;if(p.t>p.maxT||p.l>=pos.length-1){particles.splice(pi,1);continue}
    const pr=p.t/p.maxT,f=pos[p.l][p.k],t=pos[p.l+1]&&pos[p.l+1][p.j];if(!f||!t){particles.splice(pi,1);continue}
    const x=f.x+(t.x-f.x)*pr,y=f.y+(t.y-f.y)*pr,al=Math.sin(pr*Math.PI),hm=nn.optimizer&&nn.optimizer.momentum>0,ps=hm?2.5:2;
    ctx.beginPath();ctx.arc(x,y,ps,0,Math.PI*2);const pc=hm?'129,140,248':'167,139,250';ctx.fillStyle=`rgba(${pc},${(al*.8).toFixed(2)})`;ctx.fill();
    if(hm&&al>.3){ctx.beginPath();ctx.arc(x,y,ps+3,0,Math.PI*2);ctx.fillStyle=`rgba(${pc},${(al*.15).toFixed(2)})`;ctx.fill()}}
  for(let l=0;l<L;l++)for(let i=0;i<sz[l];i++){const p=pos[l][i];let a=0;if(nn.activations[l]&&nn.activations[l][i]!==undefined)a=nn.activations[l][i];
    const isO=l===L-1,isI=l===0,rad=isI||isO?9:7;
    if(isO){const gl=ctx.createRadialGradient(p.x,p.y,0,p.x,p.y,rad+6),v=Math.max(0,Math.min(1,a));gl.addColorStop(0,`rgba(${52+v*200|0},${211-v*100|0},${153+v*50|0},0.5)`);gl.addColorStop(1,`rgba(${52+v*200|0},${211-v*100|0},${153+v*50|0},0)`);ctx.beginPath();ctx.arc(p.x,p.y,rad+6,0,Math.PI*2);ctx.fillStyle=gl;ctx.fill()}
    const g=ctx.createRadialGradient(p.x,p.y,0,p.x,p.y,rad);if(isO){const v=Math.max(0,Math.min(1,a));g.addColorStop(0,`rgba(${99+v*155|0},${200-v*80|0},${255-v*80|0},1)`);g.addColorStop(1,`rgba(${99+v*155|0},${200-v*80|0},${255-v*80|0},0.3)`)}
    else if(isI){g.addColorStop(0,'rgba(99,140,255,0.9)');g.addColorStop(1,'rgba(99,140,255,0.15)')}
    else{const v=Math.min(Math.abs(a),3)/3;const gr=nn.gradNorms&&nn.gradNorms[l-1]!==undefined?Math.min(nn.gradNorms[l-1]/Math.max(...nn.gradNorms,.001),1):1;const br=.2+.8*gr;
      g.addColorStop(0,`rgba(${(167+v*80)*br|0},${(139+v*40)*br|0},${250*br|0},0.9)`);g.addColorStop(1,`rgba(${167*br|0},${139*br|0},${250*br|0},0.1)`)}
    ctx.beginPath();ctx.arc(p.x,p.y,rad,0,Math.PI*2);ctx.fillStyle=g;ctx.fill();ctx.strokeStyle='rgba(99,140,255,0.35)';ctx.lineWidth=.8;ctx.stroke();
    if(isO&&nn.activations[L]){ctx.fillStyle='#c8d6f0';ctx.font='bold 9px monospace';ctx.textAlign='left';ctx.fillText(a.toFixed(3),p.x+rad+4,p.y+3)}}
  const labels=['Input',...sz.slice(1,-1).map((_,i)=>'H'+(i+1)),'Output'];ctx.font='8px sans-serif';ctx.fillStyle='rgba(99,140,255,0.4)';ctx.textAlign='center';
  for(let l=0;l<L;l++)ctx.fillText(labels[l],pos[l][0].x,H-5);
  if(nn.gradNorms&&nn.gradNorms.length){const mg=Math.max(...nn.gradNorms,.001);for(let l=0;l<nn.gradNorms.length;l++){const n=nn.gradNorms[l],r=Math.min(n/mg,1),x=(pos[l][0].x+pos[l+1][0].x)/2,bw=24,bh=3,by=H-16;
    ctx.fillStyle='rgba(20,28,53,0.8)';ctx.fillRect(x-bw/2,by,bw,bh);const cr=r>.5?52+(1-r)*200|0:244,cg=r>.5?211:114;ctx.fillStyle=`rgba(${cr},${cg},${r>.5?153:182},${.3+r*.6})`;ctx.fillRect(x-bw/2,by,bw*r,bh)}}
  if(nn.weightStats&&nn.weightStats.length){ctx.fillStyle='rgba(167,139,250,0.4)';ctx.font='7px monospace';ctx.textAlign='center';
    for(let l=0;l<nn.weightStats.length;l++){const s=nn.weightStats[l],x=(pos[l][0].x+pos[l+1][0].x)/2;ctx.fillText(`μ${s.mean>=0?'+':''}${s.mean.toFixed(2)} σ${s.std.toFixed(2)}`,x,18)}}}

function drawBoundary(){const cv=$('cvBound'),ctx=cv.getContext('2d');setupCanvas(cv);const dpr=window.devicePixelRatio||1;ctx.setTransform(dpr,0,0,dpr,0,0);
  const r=cv.parentElement.getBoundingClientRect(),W=r.width,H=r.height;ctx.clearRect(0,0,W,H);if(!nn)return;
  const res=60,cw=W/res,ch=H/res,rng=1.5;
  for(let i=0;i<res;i++)for(let j=0;j<res;j++){const x=(i/res)*2*rng-rng,y=(j/res)*2*rng-rng,v=Math.max(0,Math.min(1,nn.predict([x,y])[0]));
    let cr,cg,cb;if(v<.5){const t=v/.5;cr=30+t*20|0;cg=15+t*30|0;cb=50+t*40|0}else{const t=(v-.5)/.5;cr=50+t*40|0;cg=45+t*80|0;cb=90+t*70|0}
    ctx.fillStyle=`rgb(${cr},${cg},${cb})`;ctx.fillRect(i*cw,j*ch,cw+.5,ch+.5)}
  const cr2=80,cw2=W/cr2,ch2=H/cr2;const grid=[];for(let i=0;i<=cr2;i++){grid[i]=[];for(let j=0;j<=cr2;j++){const x=(i/cr2)*2*rng-rng,y=(j/cr2)*2*rng-rng;grid[i][j]=nn.predict([x,y])[0]}}
  ctx.beginPath();ctx.strokeStyle='rgba(255,255,255,0.6)';ctx.lineWidth=1.5;
  for(let i=0;i<cr2;i++)for(let j=0;j<cr2;j++){const v00=grid[i][j],v10=grid[i+1][j],v01=grid[i][j+1],v11=grid[i+1][j+1];const edges=[];
    if((v00<.5)!==(v10<.5)){const t=(.5-v00)/(v10-v00);edges.push({x:(i+t)*cw2,y:j*ch2})}
    if((v00<.5)!==(v01<.5)){const t=(.5-v00)/(v01-v00);edges.push({x:i*cw2,y:(j+t)*ch2})}
    if((v10<.5)!==(v11<.5)){const t=(.5-v10)/(v11-v10);edges.push({x:(i+1)*cw2,y:(j+t)*ch2})}
    if((v01<.5)!==(v11<.5)){const t=(.5-v01)/(v11-v01);edges.push({x:(i+t)*cw2,y:(j+1)*ch2})}
    if(edges.length>=2){ctx.moveTo(edges[0].x,edges[0].y);ctx.lineTo(edges[1].x,edges[1].y)}}ctx.stroke();
  const toS=(x,y)=>[((x+rng)/(2*rng))*W,((y+rng)/(2*rng))*H];
  for(const s of trainData){const[sx,sy]=toS(s.input[0],s.input[1]);const c1=s.target[0]>.5;ctx.beginPath();ctx.arc(sx,sy,3.5,0,Math.PI*2);
    if(c1){ctx.fillStyle='rgba(99,180,255,0.95)';ctx.fill();ctx.strokeStyle='rgba(160,210,255,0.7)'}else{ctx.fillStyle='rgba(255,120,180,0.95)';ctx.fill();ctx.strokeStyle='rgba(255,180,210,0.7)'}
    ctx.lineWidth=.8;ctx.stroke()}}

function drawLoss(){const cv=$('cvLoss'),ctx=cv.getContext('2d');setupCanvas(cv);const dpr=window.devicePixelRatio||1;ctx.setTransform(dpr,0,0,dpr,0,0);
  const r=cv.parentElement.getBoundingClientRect(),W=r.width,H=r.height;ctx.clearRect(0,0,W,H);
  const pL=52,pR=16,pT=22,pB=20,pW=W-pL-pR,pH=H-pT-pB;ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.strokeRect(pL,pT,pW,pH);
  if(lossHist.length<2){ctx.fillStyle='rgba(90,106,136,0.5)';ctx.font='11px sans-serif';ctx.textAlign='center';ctx.fillText('点击 "训练" 开始',W/2,H/2);return}
  const maxL=Math.max(...lossHist)*1.1;
  for(let i=0;i<=4;i++){const y=pT+pH*i/4;ctx.beginPath();ctx.moveTo(pL,y);ctx.lineTo(pL+pW,y);ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.stroke();ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px monospace';ctx.textAlign='right';ctx.fillText((maxL-maxL*i/4).toFixed(3),pL-3,y+3)}
  const dl=lossHist.length>400?lossHist.filter((_,i)=>i%Math.ceil(lossHist.length/400)===0||i===lossHist.length-1):lossHist;
  const grad=ctx.createLinearGradient(pL,pT,pL,pT+pH);grad.addColorStop(0,'rgba(244,114,182,0.12)');grad.addColorStop(1,'rgba(99,140,255,0.01)');
  ctx.beginPath();ctx.moveTo(pL,pT+pH);for(let i=0;i<dl.length;i++){ctx.lineTo(pL+(i/(dl.length-1))*pW,pT+(1-dl[i]/maxL)*pH)}ctx.lineTo(pL+pW,pT+pH);ctx.closePath();ctx.fillStyle=grad;ctx.fill();
  ctx.beginPath();for(let i=0;i<dl.length;i++){const x=pL+(i/(dl.length-1))*pW,y=pT+(1-dl[i]/maxL)*pH;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.strokeStyle='#f472b6';ctx.lineWidth=1.5;ctx.stroke();
  const lv=dl[dl.length-1],lx=pL+pW,ly=pT+(1-lv/maxL)*pH;
  const gw=ctx.createRadialGradient(lx,ly,0,lx,ly,8);gw.addColorStop(0,'rgba(244,114,182,0.4)');gw.addColorStop(1,'rgba(244,114,182,0)');ctx.beginPath();ctx.arc(lx,ly,8,0,Math.PI*2);ctx.fillStyle=gw;ctx.fill();
  ctx.beginPath();ctx.arc(lx,ly,2.5,0,Math.PI*2);ctx.fillStyle='#f472b6';ctx.fill();ctx.fillStyle='rgba(244,114,182,0.9)';ctx.font='9px monospace';ctx.textAlign='right';ctx.fillText(lv.toFixed(4),lx-10,ly-6);
  ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px sans-serif';ctx.textAlign='center';ctx.fillText('Epoch: '+epoch,pL+pW/2,H-4)}

function drawCompare(){const cv=$('cvCompare'),ctx=cv.getContext('2d');setupCanvas(cv);const dpr=window.devicePixelRatio||1;ctx.setTransform(dpr,0,0,dpr,0,0);
  const r=cv.parentElement.getBoundingClientRect(),W=r.width,H=r.height;ctx.clearRect(0,0,W,H);
  const pL=52,pR=16,pT=28,pB=24,pW=W-pL-pR,pH=H-pT-pB;ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.strokeRect(pL,pT,pW,pH);
  if(!compareCurves.length){ctx.fillStyle='rgba(90,106,136,0.5)';ctx.font='12px sans-serif';ctx.textAlign='center';ctx.fillText('选择实验并点击 "加载对比曲线"',W/2,H/2);return}
  const colors=['#f472b6','#638cff','#34d399','#fbbf24','#a78bfa','#f87171','#818cf8','#fb923c'];
  let maxL=0,maxEp=0;for(const c of compareCurves){if(c.curve.length){maxL=Math.max(maxL,...c.curve.map(p=>p.loss));maxEp=Math.max(maxEp,c.curve[c.curve.length-1].epoch)}}maxL*=1.1;
  if(maxL===0)maxL=1;
  for(let i=0;i<=4;i++){const y=pT+pH*i/4;ctx.beginPath();ctx.moveTo(pL,y);ctx.lineTo(pL+pW,y);ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.stroke();ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px monospace';ctx.textAlign='right';ctx.fillText((maxL-maxL*i/4).toFixed(3),pL-3,y+3)}
  for(let ci=0;ci<compareCurves.length;ci++){const c=compareCurves[ci],color=colors[ci%colors.length];if(!c.curve.length)continue;
    const dl=c.curve.length>400?c.curve.filter((_,i)=>i%Math.ceil(c.curve.length/400)===0||i===c.curve.length-1):c.curve;
    ctx.beginPath();for(let i=0;i<dl.length;i++){const x=pL+(dl[i].epoch/maxEp)*pW,y=pT+(1-dl[i].loss/maxL)*pH;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();
    const last=dl[dl.length-1];const lx=pL+(last.epoch/maxEp)*pW,ly=pT+(1-last.loss/maxL)*pH;ctx.beginPath();ctx.arc(lx,ly,4,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
    ctx.fillStyle=color;ctx.font='9px sans-serif';ctx.textAlign='left';ctx.fillText(`${c.name} L=${last.loss.toFixed(4)}`,lx+8,ly+3)}
  ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px sans-serif';ctx.textAlign='center';ctx.fillText('Epoch',pL+pW/2,H-6)}

function drawSearchResults(){const cv=$('cvSearch'),ctx=cv.getContext('2d');setupCanvas(cv);const dpr=window.devicePixelRatio||1;ctx.setTransform(dpr,0,0,dpr,0,0);
  const r=cv.parentElement.getBoundingClientRect(),W=r.width,H=r.height;ctx.clearRect(0,0,W,H);
  const pL=52,pR=16,pT=28,pB=24,pW=W-pL-pR,pH=H-pT-pB;ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.strokeRect(pL,pT,pW,pH);
  if(!searchResultsCache||!searchResultsCache.length){ctx.fillStyle='rgba(90,106,136,0.5)';ctx.font='12px sans-serif';ctx.textAlign='center';ctx.fillText('配置搜索参数后点击 "开始搜索"',W/2,H/2);return}
  const results=searchResultsCache;const colors=['#f472b6','#638cff','#34d399','#fbbf24','#a78bfa','#f87171','#818cf8','#fb923c','#e879f9','#22d3ee'];
  let maxL=0,maxEp=0;for(const r of results){if(r.lossCurve&&r.lossCurve.length){maxL=Math.max(maxL,...r.lossCurve);maxEp=Math.max(maxEp,r.lossCurve.length)}}maxL*=1.1;if(maxL===0)maxL=1;
  for(let i=0;i<=4;i++){const y=pT+pH*i/4;ctx.beginPath();ctx.moveTo(pL,y);ctx.lineTo(pL+pW,y);ctx.strokeStyle='rgba(99,140,255,0.06)';ctx.lineWidth=.5;ctx.stroke();ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px monospace';ctx.textAlign='right';ctx.fillText((maxL-maxL*i/4).toFixed(3),pL-3,y+3)}
  const best=results.reduce((a,b)=>a.finalLoss<b.finalLoss?a:b);
  for(let ri=0;ri<results.length;ri++){const r=results[ri];if(!r.lossCurve||!r.lossCurve.length)continue;const isBest=r===best;const color=colors[ri%colors.length];
    const dl=r.lossCurve.length>300?r.lossCurve.filter((_,i)=>i%Math.ceil(r.lossCurve.length/300)===0||i===r.lossCurve.length-1):r.lossCurve;
    ctx.beginPath();for(let i=0;i<dl.length;i++){const x=pL+(i/(dl.length-1))*pW,y=pT+(1-dl[i]/maxL)*pH;if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.strokeStyle=color;ctx.lineWidth=isBest?2.5:1;ctx.stroke()}
  if(best.lossCurve&&best.lossCurve.length){const bl=best.lossCurve;ctx.fillStyle='#34d399';ctx.font='bold 10px sans-serif';ctx.textAlign='left';
    ctx.fillText(`🏆 最优: LR=${best.config.lr} μ=${best.config.momentum} ${best.config.layerSizes.join('-')} L=${best.finalLoss.toFixed(4)}`,pL+8,pT+14)}
  ctx.fillStyle='rgba(90,106,136,0.4)';ctx.font='8px sans-serif';ctx.textAlign='center';ctx.fillText('Epoch',pL+pW/2,H-6)}

let searchResultsCache=null;

async function saveSess(){if(!nn)return;const st=nn.getState();const name=`${$('selDS').value}_${st.layerSizes.join('-')}_lr${$('sLR').value}_m${$('sMom').value}_e${epoch}`;
  try{const res=await fetch('/api/sessions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,learning_rate:+$('sLR').value,layer_sizes:st.layerSizes,dataset_type:$('selDS').value,act_fn:st.actFn,loss_fn:st.lossFn,momentum:+$('sMom').value})});
    const data=await res.json();if(data.success){sessId=data.id;await fetch(`/api/sessions/${data.id}/snapshots`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({epoch,loss:lossHist[lossHist.length-1]||0,weights:st.weights,biases:st.biases,grad_norms:st.gradNorms,weight_stats:st.weightStats,activation_stats:st.actStats,optimizer_state:st.optimizer})});loadSessList()}}catch(e){console.error('Save err',e)}}

async function loadSessList(){try{const res=await fetch('/api/sessions');const data=await res.json();const el=$('sessList');
  if(!data.sessions||!data.sessions.length){el.innerHTML='<div class="empty-msg">暂无保存记录</div>';return}
  el.innerHTML=data.sessions.map(s=>{const checked=compareSelectedIds.has(s.id)?'checked':'';
    return`<div class="sitem" onclick="loadSess(${s.id})"><div class="sc-check ${checked}" onclick="event.stopPropagation();toggleCompare(${s.id},this)">✓</div><div style="flex:1;min-width:0"><div class="sn">${s.name}</div><div class="sm">LR:${s.learning_rate} μ:${s.momentum||0}</div></div><button class="sd" onclick="event.stopPropagation();delSess(${s.id})">✕</button></div>`}).join('')}catch(e){}}

function toggleCompare(id,el){if(compareSelectedIds.has(id)){compareSelectedIds.delete(id);el.classList.remove('checked')}else{compareSelectedIds.add(id);el.classList.add('checked')}}

async function loadSess(id){try{const snapRes=await fetch(`/api/sessions/${id}/snapshots`);const snapData=await snapRes.json();if(!snapData.snapshots||!snapData.snapshots.length)return;
  const last=snapData.snapshots[snapData.snapshots.length-1];const sRes=await fetch(`/api/sessions/${id}`);const sData=await sRes.json();if(!sData.success)return;const s=sData.session;
  $('sLR').value=s.learning_rate;$('vLR').textContent=s.learning_rate.toFixed(3);$('sMom').value=s.momentum||0;$('vMom').textContent=(s.momentum||0).toFixed(2);$('selDS').value=s.dataset_type;
  archLayers=s.layer_sizes;renderArchEditor();if(s.act_fn)$('selAct').value=s.act_fn;if(s.loss_fn)$('selLoss').value=s.loss_fn;
  nn=new NeuralNetwork();nn.loadState({layerSizes:s.layer_sizes,weights:last.weights,biases:last.biases,actFn:s.act_fn,lossFn:s.loss_fn,gradNorms:last.grad_norms||[],weightStats:last.weight_stats||[],actStats:last.activation_stats||[],optimizer:last.optimizer_state||null});
  trainData=genData(s.dataset_type,+$('sDS').value);epoch=last.epoch;sessId=id;lossHist=[];
  nn.forward(trainData[0].input);const loss=nn.loss(trainData),acc=nn.accuracy(trainData);updateStats(loss,acc);drawAll()}catch(e){console.error('Load err',e)}}

async function delSess(id){try{await fetch(`/api/sessions/${id}`,{method:'DELETE'});compareSelectedIds.delete(id);loadSessList()}catch(e){}}

async function loadCompareList(){try{const res=await fetch('/api/sessions');const data=await res.json();const el=$('compareList');
  if(!data.sessions||!data.sessions.length){el.innerHTML='<div class="empty-msg">暂无实验记录</div>';return}
  const colors=['#f472b6','#638cff','#34d399','#fbbf24','#a78bfa','#f87171','#818cf8','#fb923c'];
  el.innerHTML=data.sessions.map((s,ci)=>{const sel=compareSelectedIds.has(s.id)?'selected':'';const c=colors[ci%colors.length];
    return`<div class="cs-item ${sel}" onclick="toggleCompareSel(${s.id},this)"><div class="cs-dot" style="background:${c}"></div><div style="flex:1"><div class="cs-name">${s.name}</div><div class="cs-meta">LR:${s.learning_rate} μ:${s.momentum||0} ${s.layer_sizes.join('-')}</div></div></div>`}).join('')}catch(e){}}

function toggleCompareSel(id,el){if(compareSelectedIds.has(id)){compareSelectedIds.delete(id);el.classList.remove('selected')}else{compareSelectedIds.add(id);el.classList.add('selected')}}

async function loadCompareCurves(){if(!compareSelectedIds.size)return;try{const ids=Array.from(compareSelectedIds).join(',');const res=await fetch(`/api/sessions/compare?ids=${ids}`);const data=await res.json();
  if(data.success){compareCurves=data.comparisons;drawCompare()}}catch(e){}}

async function startSearch(){const lrVals=$('searchLR').value.split(',').map(s=>parseFloat(s.trim())).filter(n=>!isNaN(n));
  const momVals=$('searchMom').value.split(',').map(s=>parseFloat(s.trim())).filter(n=>!isNaN(n));
  const archVals=$('searchArch').value.split(',').map(s=>s.trim().split('-').map(Number).filter(n=>!isNaN(n)));
  const epochs=+$('sSearchEp').value;const dataset=$('searchDS').value;
  $('searchStatus').innerHTML='<span style="color:#fbbf24">⏳ 搜索中...</span>';
  try{const res=await fetch('/api/hyperparam-search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({lr_values:lrVals,momentum_values:momVals,layer_configs:archVals,epochs,dataset,samples:200,loss_fn:$('selLoss').value,act_fns:[$('selAct').value]})});
    const data=await res.json();if(data.success){pollSearch(data.id)}}catch(e){$('searchStatus').innerHTML='<span style="color:#f472b6">搜索失败</span>'}}

async function pollSearch(id){const poll=async()=>{try{const res=await fetch(`/api/hyperparam-search/${id}`);const data=await res.json();
  if(data.search.status==='completed'){searchResultsCache=data.search.results;$('searchStatus').innerHTML=`<span style="color:#34d399">✅ 搜索完成! ${data.search.results.length} 组合</span>`;drawSearchResults();loadSearchHistory()}
  else if(data.search.status==='failed'){$('searchStatus').innerHTML='<span style="color:#f472b6">搜索失败</span>'}
  else{$('searchStatus').innerHTML='<span style="color:#fbbf24">⏳ 搜索中...</span>';setTimeout(poll,1000)}}catch(e){setTimeout(poll,2000)}};poll()}

async function loadSearchHistory(){try{const res=await fetch('/api/hyperparam-searches');const data=await res.json();if(!data.success)return;
  const el=$('searchHistory');const searches=data.searches;
  el.innerHTML=searches.map(s=>`<div class="sr-item ${s.status==='completed'?'':''}" onclick="viewSearchResult(${s.id})" style="cursor:pointer"><div style="display:flex;justify-content:space-between;align-items:center"><div class="sr-config">#${s.id} ${s.status} ${s.result_count}组合</div>${s.best_loss!==null?`<div class="sr-loss">${s.best_loss.toFixed(4)}</div>`:''}</div>${s.best_config?`<div class="sr-label">🏆 LR=${s.best_config.lr} μ=${s.best_config.momentum} ${s.best_config.layerSizes.join('-')}</div>`:''}</div>`).join('')}catch(e){}}

async function viewSearchResult(id){try{const res=await fetch(`/api/hyperparam-search/${id}`);const data=await res.json();if(data.success&&data.search.status==='completed'){searchResultsCache=data.search.results;drawSearchResults()}}catch(e){}}

$('sLR').addEventListener('input',function(){$('vLR').textContent=(+this.value).toFixed(3)});
$('sMom').addEventListener('input',function(){$('vMom').textContent=(+this.value).toFixed(2);if(nn&&nn.optimizer)nn.optimizer.momentum=+this.value});
$('sSP').addEventListener('input',function(){$('vSP').textContent=this.value});
$('sDS').addEventListener('input',function(){$('vDS').textContent=this.value});
$('sSearchEp').addEventListener('input',function(){$('vSearchEp').textContent=this.value});
$('selDS').addEventListener('change',function(){if(!training){trainData=genData(this.value,+$('sDS').value);drawAll()}});
$('selAct').addEventListener('change',function(){if(!training)resetNet()});
$('selLoss').addEventListener('change',function(){if(!training)resetNet()});

let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>{drawAll();if(currentTab==='compare')drawCompare();if(currentTab==='search')drawSearchResults()},100)});

initNet();loadSessList();
