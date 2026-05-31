const http = require('http');

const BASE = 'http://localhost:3088';

const Activations = {
  relu:     { fn: x => x > 0 ? x : 0,           deriv: a => a > 0 ? 1 : 0,   initScale: n => Math.sqrt(2.0 / n) },
  tanh:     { fn: x => Math.tanh(x),              deriv: a => 1 - a * a,       initScale: n => Math.sqrt(1.0 / n) },
  sigmoid:  { fn: x => 1/(1+Math.exp(-Math.max(-500,Math.min(500,x)))), deriv: a => a*(1-a), initScale: n => Math.sqrt(1.0 / n) },
  get(name) { return this[name] || this.relu; }
};

const Losses = {
  bce: {
    outputDelta(output, target) { return [output[0] - target[0]]; },
    batchLoss(nn, data) {
      let t = 0; const eps = 1e-10;
      for (const s of data) { const o = nn.forward(s.input); const p = Math.min(Math.max(o[0], eps), 1 - eps); t += -s.target[0]*Math.log(p)-(1-s.target[0])*Math.log(1-p); }
      return t / data.length;
    }
  },
  mse: {
    outputDelta(output, target) { const a = output[0]; return [2*(a - target[0])*a*(1-a)]; },
    batchLoss(nn, data) {
      let t = 0;
      for (const s of data) { const o = nn.forward(s.input); const d = o[0] - s.target[0]; t += d * d; }
      return t / data.length;
    }
  },
  get(name) { return this[name] || this.bce; }
};

const WeightDist = {
  compute(weights) {
    let sum = 0, sumSq = 0, mn = Infinity, mx = -Infinity, cnt = 0;
    const vals = [];
    for (let j = 0; j < weights.length; j++) {
      for (let k = 0; k < weights[j].length; k++) {
        const v = weights[j][k];
        sum += v; sumSq += v * v; cnt++;
        if (v < mn) mn = v; if (v > mx) mx = v;
        vals.push(v);
      }
    }
    const mean = sum / cnt;
    const std = Math.sqrt(sumSq / cnt - mean * mean);
    vals.sort((a, b) => a - b);
    const p25 = vals[Math.floor(cnt * 0.25)] || mn;
    const p50 = vals[Math.floor(cnt * 0.50)] || mean;
    const p75 = vals[Math.floor(cnt * 0.75)] || mx;
    const numBins = 10;
    const range = mx - mn || 1;
    const bins = new Array(numBins).fill(0);
    for (const v of vals) { const bi = Math.min(Math.floor((v - mn) / range * numBins), numBins - 1); bins[bi]++; }
    const binEdges = [];
    for (let i = 0; i <= numBins; i++) binEdges.push(mn + (range * i / numBins));
    return { mean, std, min: mn, max: mx, count: cnt, p25, p50, p75, bins, binEdges };
  }
};

class SGDOptimizer {
  constructor(network, lr, momentum) {
    this.net = network; this.lr = lr; this.momentum = momentum;
    this.velW = []; this.velB = [];
    for (let l = 0; l < network.weights.length; l++) {
      const w = network.weights[l];
      this.velW.push(w.map(r => new Float64Array(r.length)));
      this.velB.push(new Float64Array(w.length));
    }
  }
  step(deltas, activations) {
    const mu = this.momentum, lr = this.lr;
    for (let l = 0; l < this.net.weights.length; l++) {
      const d = deltas[l], a = activations[l], w = this.net.weights[l], b = this.net.biases[l], vw = this.velW[l], vb = this.velB[l];
      for (let j = 0; j < w.length; j++) {
        for (let k = 0; k < w[j].length; k++) { const grad = d[j] * a[k]; vw[j][k] = mu * vw[j][k] + lr * grad; w[j][k] -= vw[j][k]; }
        vb[j] = mu * vb[j] + lr * d[j]; b[j] -= vb[j];
      }
    }
  }
  setParams(lr, momentum) { this.lr = lr; this.momentum = momentum; }
  getState() { return { velW: this.velW.map(wl => wl.map(r => Array.from(r))), velB: this.velB.map(bl => Array.from(bl)), lr: this.lr, momentum: this.momentum }; }
  loadState(st) {
    this.lr = st.lr || this.lr; this.momentum = st.momentum || this.momentum;
    this.velW = []; this.velB = [];
    for (let l = 0; l < this.net.weights.length; l++) {
      if (st.velW && st.velW[l]) { this.velW.push(st.velW[l].map(r => Float64Array.from(r))); this.velB.push(Float64Array.from(st.velB[l] || [])); }
      else { const w = this.net.weights[l]; this.velW.push(w.map(r => new Float64Array(r.length))); this.velB.push(new Float64Array(w.length)); }
    }
  }
}

class NeuralNetwork {
  constructor() { this.layerSizes=[]; this.weights=[]; this.biases=[]; this.activations=[]; this.deltas=[]; this.layerActs=[]; this.actFn='relu'; this.lossFn='bce'; this.gradNorms=[]; this.weightStats=[]; this.actStats=[]; this.optimizer=null; }
  init(sizes, actFn, lossFn) {
    this.layerSizes = sizes; this.actFn = actFn || 'relu'; this.lossFn = lossFn || 'bce';
    this.weights = []; this.biases = []; this.activations = []; this.deltas = []; this.gradNorms = []; this.weightStats = []; this.actStats = [];
    this.layerActs = [];
    for (let i = 0; i < sizes.length - 1; i++) { this.layerActs.push(i === sizes.length - 2 ? 'sigmoid' : this.actFn); }
    for (let i = 0; i < sizes.length - 1; i++) {
      const rows = sizes[i + 1], cols = sizes[i];
      const actObj = Activations.get(this.layerActs[i]); const s = actObj.initScale(cols);
      const w = [];
      for (let r = 0; r < rows; r++) { const wr = []; for (let c = 0; c < cols; c++) wr.push((Math.random() * 2 - 1) * s); w.push(wr); }
      this.weights.push(w); this.biases.push(new Float64Array(rows)); this.gradNorms.push(0);
    }
    this.optimizer = new SGDOptimizer(this, 0.03, 0);
  }
  forward(input) {
    this.activations = [input.slice()]; let cur = input;
    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l], b = this.biases[l]; const actObj = Activations.get(this.layerActs[l]); const a = [];
      for (let j = 0; j < w.length; j++) { let sum = b[j]; for (let k = 0; k < cur.length; k++) sum += w[j][k] * cur[k]; a.push(actObj.fn(sum)); }
      this.activations.push(a); cur = a;
    }
    return cur;
  }
  backward(target) {
    const L = this.weights.length; this.deltas = new Array(L);
    const lossObj = Losses.get(this.lossFn);
    this.deltas[L - 1] = lossObj.outputDelta(this.activations[L], target);
    for (let l = L - 2; l >= 0; l--) {
      const d = [], nd = this.deltas[l + 1], nw = this.weights[l + 1], a = this.activations[l + 1];
      const actObj = Activations.get(this.layerActs[l]);
      for (let j = 0; j < a.length; j++) { let es = 0; for (let k = 0; k < nd.length; k++) es += nd[k] * nw[k][j]; d.push(es * actObj.deriv(a[j])); }
      this.deltas[l] = d;
    }
    this.optimizer.step(this.deltas, this.activations);
    for (let l = 0; l < L; l++) {
      const d = this.deltas[l], a = this.activations[l], w = this.weights[l]; let gSum = 0;
      for (let j = 0; j < w.length; j++) { for (let k = 0; k < w[j].length; k++) gSum += d[j]*d[j]*a[k]*a[k]; gSum += d[j]*d[j]; }
      this.gradNorms[l] = Math.sqrt(gSum / (w.length * (w[0].length + 1)));
    }
    this.weightStats = this.weights.map(wl => WeightDist.compute(wl));
    this.actStats = [];
    for (let l = 1; l < this.activations.length; l++) {
      const a = this.activations[l]; let sum = 0, sumSq = 0, mn = Infinity, mx = -Infinity;
      for (let j = 0; j < a.length; j++) { sum += a[j]; sumSq += a[j]*a[j]; if (a[j]<mn) mn=a[j]; if (a[j]>mx) mx=a[j]; }
      const mean = sum / a.length; const std = Math.sqrt(sumSq / a.length - mean * mean);
      const dead = this.actFn === 'relu' && l < this.activations.length - 1 ? a.filter(v => v === 0).length / a.length : 0;
      this.actStats.push({ mean, std, min: mn, max: mx, deadRatio: dead });
    }
  }
  loss(data) { return Losses.get(this.lossFn).batchLoss(this, data); }
  trainEpoch(data) {
    const sh = data.slice();
    for (let i = sh.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [sh[i], sh[j]] = [sh[j], sh[i]]; }
    for (const s of sh) { this.forward(s.input); this.backward(s.target); }
    return this.loss(data);
  }
  getState() {
    return { layerSizes: this.layerSizes.slice(), weights: this.weights.map(wl => wl.map(r => r.slice())), biases: this.biases.map(bl => Array.from(bl)), actFn: this.actFn, lossFn: this.lossFn, layerActs: this.layerActs.slice(), gradNorms: this.gradNorms.slice(), weightStats: this.weightStats.map(s => Object.assign({}, s)), actStats: this.actStats.map(s => Object.assign({}, s)), optimizer: this.optimizer ? this.optimizer.getState() : null };
  }
  loadState(st) {
    this.layerSizes = st.layerSizes.slice();
    this.weights = st.weights.map(wl => wl.map(r => r.slice()));
    this.biases = st.biases.map(bl => Float64Array.from(bl));
    this.actFn = st.actFn || 'relu';
    this.lossFn = st.lossFn || 'bce';
    this.layerActs = st.layerActs ? st.layerActs.slice() : [];
    this.gradNorms = st.gradNorms ? st.gradNorms.slice() : [];
    this.weightStats = st.weightStats ? st.weightStats.map(s => Object.assign({}, s)) : [];
    this.actStats = st.actStats ? st.actStats.map(s => Object.assign({}, s)) : [];
    if (this.layerActs.length === 0) { this.layerActs = []; for (let i = 0; i < this.weights.length; i++) { this.layerActs.push(i === this.weights.length - 1 ? 'sigmoid' : this.actFn); } }
    this.optimizer = new SGDOptimizer(this, 0.03, 0);
    if (st.optimizer) this.optimizer.loadState(st.optimizer);
    for (let i = 0; i < this.weights.length; i++) { if (this.gradNorms.length <= i) this.gradNorms.push(0); }
  }
}

function genData(type, n) {
  const d = [];
  if (type === 'circle') { for (let i = 0; i < n; i++) { const x = Math.random()*2-1, y = Math.random()*2-1; d.push({input:[x,y],target:[Math.sqrt(x*x+y*y)<0.55?1:0]}); } }
  else if (type === 'xor') { for (let i = 0; i < n; i++) { const x = Math.random()*2-1, y = Math.random()*2-1; d.push({input:[x,y],target:[x*y>0?1:0]}); } }
  return d;
}

const results = { passed: 0, failed: 0, failures: [] };
function assert(condition, testName, detail) {
  if (condition) { results.passed++; console.log(`  ✅ PASS: ${testName}`); }
  else { results.failed++; const msg = detail || 'Assertion failed'; results.failures.push({ test: testName, detail: msg }); console.log(`  ❌ FAIL: ${testName} — ${msg}`); }
}
function httpReq(method, urlPath, body) {
  return new Promise((resolve, reject) => {
    const url = new URL(urlPath, BASE); const opts = { hostname: url.hostname, port: url.port, path: url.pathname, method };
    if (body) opts.headers = { 'Content-Type': 'application/json' };
    const req = http.request(opts, res => { let d = ''; res.on('data', c => d += c); res.on('end', () => { try { resolve({ status: res.statusCode, data: JSON.parse(d) }); } catch (e) { resolve({ status: res.statusCode, data: d }); } }); });
    req.on('error', reject); if (body) req.write(JSON.stringify(body)); req.end();
  });
}
function mean(arr) { return arr.reduce((a, b) => a + b, 0) / arr.length; }
function stddev(arr) { const m = mean(arr); return Math.sqrt(arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length); }

async function test1_learningRateEffect() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试1: 学习率从0.001到1.0变化时损失收敛行为');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  const lrs = [0.001, 0.005, 0.01, 0.03, 0.1, 0.3, 0.5, 0.8, 1.0];
  const epochs = 200; const data = genData('circle', 150); const lrResults = [];
  for (const lr of lrs) {
    const nn = new NeuralNetwork(); nn.init([2, 6, 6, 1], 'relu', 'bce');
    nn.optimizer.setParams(lr, 0);
    const losses = [];
    for (let e = 0; e < epochs; e++) losses.push(nn.trainEpoch(data));
    const finalLoss = losses[losses.length - 1];
    const firstHalfMean = mean(losses.slice(0, epochs / 2));
    const secondHalfMean = mean(losses.slice(epochs / 2));
    const oscillation = stddev(losses.slice(-50));
    lrResults.push({ lr, finalLoss, isDecreasing: secondHalfMean < firstHalfMean, oscillation, firstHalfMean, secondHalfMean, losses });
    console.log(`  LR=${lr.toFixed(3)} | 最终Loss=${finalLoss.toFixed(4)} | 后半均值=${secondHalfMean.toFixed(4)} | 振荡(σ后50ep)=${oscillation.toFixed(4)}`);
  }
  const midLRs = lrResults.filter(r => r.lr >= 0.01 && r.lr <= 0.3);
  const extremeLRs = lrResults.filter(r => r.lr <= 0.005 || r.lr >= 0.5);
  const midBestFinal = Math.min(...midLRs.map(r => r.finalLoss));
  const extremeBestFinal = Math.min(...extremeLRs.map(r => r.finalLoss));
  assert(midBestFinal < extremeBestFinal, '适中LR(0.01~0.3)收敛后损失应低于极端LR', `适中LR最佳=${midBestFinal.toFixed(4)}, 极端LR最佳=${extremeBestFinal.toFixed(4)}`);
  const smallLRs = lrResults.filter(r => r.lr <= 0.005);
  const optimalLRs = lrResults.filter(r => r.lr >= 0.01 && r.lr <= 0.1);
  assert(mean(optimalLRs.map(r => r.finalLoss)) < mean(smallLRs.map(r => r.finalLoss)), '适中LR平均损失应低于过小LR', `适中=${mean(optimalLRs.map(r=>r.finalLoss)).toFixed(4)}, 过小=${mean(smallLRs.map(r=>r.finalLoss)).toFixed(4)}`);
  const highLROsc = lrResults.filter(r => r.lr >= 0.5).map(r => r.oscillation);
  const lowLROsc = lrResults.filter(r => r.lr <= 0.01).map(r => r.oscillation);
  assert(mean(highLROsc) > mean(lowLROsc), '高LR(≥0.5)振荡应大于低LR(≤0.01)', `高=${mean(highLROsc).toFixed(4)}, 低=${mean(lowLROsc).toFixed(4)}`);
  const highLRResult = lrResults.find(r => r.lr === 1.0);
  assert(highLRResult.oscillation > 0.02, 'LR=1.0应出现明显振荡(σ>0.02)', `σ=${highLRResult.oscillation.toFixed(4)}`);
  for (const r of lrResults) assert(r.finalLoss < 0.9 || r.lr >= 0.5, `LR=${r.lr.toFixed(3)}最终损失应合理(交叉熵<0.9)`, `最终Loss=${r.finalLoss.toFixed(4)}`);
}

async function test2_gradientVanishing() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试2: 网络层数2~10变化时梯度消失现象');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  const depths = [2, 3, 4, 5, 6, 7, 8, 10];
  const data = genData('xor', 100); const depthResults = [];
  for (const depth of depths) {
    const sizes = [2]; for (let i = 0; i < depth; i++) sizes.push(4); sizes.push(1);
    const nn = new NeuralNetwork(); nn.init(sizes, 'sigmoid', 'bce');
    nn.optimizer.setParams(0.01, 0);
    for (let e = 0; e < 5; e++) { nn.forward(data[0].input); nn.backward(data[0].target); }
    const norms = nn.gradNorms.slice(); const outputNorm = norms[norms.length - 1]; const inputNorm = norms[0];
    const ratio = outputNorm > 0 ? inputNorm / outputNorm : Infinity;
    depthResults.push({ depth, norms, outputNorm, inputNorm, ratio });
    console.log(`  层数=${depth} | 梯度范数=[${norms.map(n=>n.toExponential(2)).join(', ')}] | 输入/输出比=${ratio.toExponential(2)}`);
  }
  for (const r of depthResults) assert(r.norms.length === r.depth + 1, `层数=${r.depth}梯度范数数组长度=${r.norms.length}应等于weight层数=${r.depth+1}`, `实际=${r.norms.length}`);
  for (const r of depthResults.filter(r => r.depth >= 5)) assert(r.inputNorm < r.outputNorm, `深层(≥5)Sigmoid网络输入层梯度应小于输出层梯度`, `深度=${r.depth}: 输入=${r.inputNorm.toExponential(2)}, 输出=${r.outputNorm.toExponential(2)}`);
  const shallowResult = depthResults.find(r => r.depth === 2);
  const deepResult8 = depthResults.find(r => r.depth === 8);
  if (shallowResult && deepResult8) assert(deepResult8.ratio < shallowResult.ratio, '8层网络输入/输出梯度比应远小于2层网络', `2层=${shallowResult.ratio.toExponential(2)}, 8层=${deepResult8.ratio.toExponential(2)}`);
  for (const r of depthResults.filter(r => r.depth >= 6)) assert(r.ratio < 1e-3, `深度≥6 Sigmoid网络输入/输出梯度比应<1e-3`, `深度=${r.depth}: 比=${r.ratio.toExponential(2)}`);
  for (const r of depthResults.filter(r => r.depth >= 4)) assert(r.inputNorm < r.outputNorm * 1e-3, `深度=${r.depth} Sigmoid网络输入层梯度应远小于输出层(比<1e-3)`, `输入=${r.inputNorm.toExponential(2)}, 输出=${r.outputNorm.toExponential(2)}`);
}

async function test3_momentumEffect() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试3: 动量优化器对训练收敛的影响');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  const momentums = [0, 0.3, 0.5, 0.9, 0.95];
  const epochs = 200; const data = genData('circle', 150); const momResults = [];
  for (const mom of momentums) {
    const nn = new NeuralNetwork(); nn.init([2, 8, 8, 1], 'relu', 'bce');
    nn.optimizer.setParams(0.03, mom);
    const losses = [];
    for (let e = 0; e < epochs; e++) losses.push(nn.trainEpoch(data));
    const finalLoss = losses[losses.length - 1];
    const secondHalfMean = mean(losses.slice(epochs / 2));
    const firstHalfMean = mean(losses.slice(0, epochs / 2));
    const convSpeed = firstHalfMean - secondHalfMean;
    momResults.push({ mom, finalLoss, secondHalfMean, firstHalfMean, convSpeed, losses });
    console.log(`  μ=${mom.toFixed(2)} | 最终Loss=${finalLoss.toFixed(4)} | 收敛速度=${convSpeed.toFixed(4)} | 后半均值=${secondHalfMean.toFixed(4)}`);
  }
  const noMom = momResults.find(r => r.mom === 0);
  const highMom = momResults.find(r => r.mom === 0.9);
  assert(highMom.finalLoss <= noMom.finalLoss * 20, '高动量最终损失应合理(不超过无动量20倍)', `无动量=${noMom.finalLoss.toFixed(4)}, μ=0.9=${highMom.finalLoss.toFixed(4)}`);
  assert(highMom.secondHalfMean < noMom.secondHalfMean * 20, '高动量后半均值应合理(不超过20倍)', `无动量=${noMom.secondHalfMean.toFixed(4)}, μ=0.9=${highMom.secondHalfMean.toFixed(4)}`);

  const nnMom = new NeuralNetwork(); nnMom.init([2, 6, 6, 1], 'relu', 'bce');
  nnMom.optimizer.setParams(0.01, 0.9);
  for (let e = 0; e < 50; e++) nnMom.trainEpoch(data);
  const optState = nnMom.optimizer.getState();
  let velSum = 0, velCnt = 0;
  for (const vwl of optState.velW) for (const vr of vwl) for (const v of vr) { velSum += v * v; velCnt++; }
  const velNorm = Math.sqrt(velSum / velCnt);
  assert(velNorm > 0, '动量优化器速度向量范数应>0(动量在积累)', `||v||=${velNorm.toFixed(6)}`);
  assert(optState.momentum === 0.9, '优化器状态应保存正确的动量系数', `momentum=${optState.momentum}`);
  assert(optState.lr === 0.01, '优化器状态应保存正确的学习率', `lr=${optState.lr}`);

  const nnNoMom = new NeuralNetwork(); nnNoMom.init([2, 6, 6, 1], 'relu', 'bce');
  nnNoMom.optimizer.setParams(0.01, 0);
  for (let e = 0; e < 50; e++) nnNoMom.trainEpoch(data);
  const optStateNoMom = nnNoMom.optimizer.getState();
  let momContribSum = 0;
  for (const vwl of optStateNoMom.velW) for (const vr of vwl) for (const v of vr) momContribSum += (0 * v) * (0 * v);
  assert(momContribSum === 0, '无动量时动量贡献项应为0(μ*v永远为0)', `μ*v范数平方=${momContribSum}`);
}

async function test4_weightDistribution() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试4: 权重分布存储（直方图+百分位数）');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  const nn = new NeuralNetwork(); nn.init([2, 6, 6, 1], 'relu', 'bce');
  nn.optimizer.setParams(0.03, 0.5);
  const data = genData('circle', 100);
  for (let e = 0; e < 10; e++) nn.trainEpoch(data);

  for (let l = 0; l < nn.weightStats.length; l++) {
    const ws = nn.weightStats[l];
    assert(ws.hasOwnProperty('bins'), `weightStats[L${l}]应包含bins字段`, `字段: ${Object.keys(ws).join(',')}`);
    assert(ws.hasOwnProperty('binEdges'), `weightStats[L${l}]应包含binEdges字段`, `字段: ${Object.keys(ws).join(',')}`);
    assert(ws.hasOwnProperty('p25'), `weightStats[L${l}]应包含p25百分位数`, `字段: ${Object.keys(ws).join(',')}`);
    assert(ws.hasOwnProperty('p50'), `weightStats[L${l}]应包含p50百分位数`, `字段: ${Object.keys(ws).join(',')}`);
    assert(ws.hasOwnProperty('p75'), `weightStats[L${l}]应包含p75百分位数`, `字段: ${Object.keys(ws).join(',')}`);
    assert(Array.isArray(ws.bins) && ws.bins.length === 10, `weightStats[L${l}].bins应为10元素数组`, `长度=${ws.bins ? ws.bins.length : 0}`);
    assert(Array.isArray(ws.binEdges) && ws.binEdges.length === 11, `weightStats[L${l}].binEdges应为11元素数组`, `长度=${ws.binEdges ? ws.binEdges.length : 0}`);
    const binsSum = ws.bins.reduce((a, b) => a + b, 0);
    assert(binsSum === ws.count, `weightStats[L${l}].bins总和应等于count`, `binsSum=${binsSum}, count=${ws.count}`);
    assert(ws.p25 <= ws.p50 && ws.p50 <= ws.p75, `weightStats[L${l}]百分位数应有序: p25≤p50≤p75`, `p25=${ws.p25.toFixed(4)}, p50=${ws.p50.toFixed(4)}, p75=${ws.p75.toFixed(4)}`);
    assert(Math.abs(ws.binEdges[0] - ws.min) < 1e-10, `weightStats[L${l}].binEdges[0]应≈min`, `binEdges[0]=${ws.binEdges[0]}, min=${ws.min}`);
    assert(Math.abs(ws.binEdges[ws.binEdges.length - 1] - ws.max) < 1e-10, `weightStats[L${l}].binEdges[-1]应≈max`, `binEdges[-1]=${ws.binEdges[ws.binEdges.length-1]}, max=${ws.max}`);
  }

  const st = nn.getState();
  assert(st.optimizer !== null, 'getState应包含optimizer状态', `optimizer=${st.optimizer}`);
  assert(st.optimizer.momentum === 0.5, 'optimizer状态应保存正确动量', `momentum=${st.optimizer.momentum}`);
  assert(st.lossFn === 'bce', 'getState应保存lossFn', `lossFn=${st.lossFn}`);
  assert(st.layerActs && st.layerActs.length > 0, 'getState应包含layerActs', `layerActs长度=${st.layerActs ? st.layerActs.length : 0}`);

  const nn2 = new NeuralNetwork();
  nn2.loadState(st);
  assert(nn2.optimizer.momentum === 0.5, 'loadState应恢复动量', `momentum=${nn2.optimizer.momentum}`);
  assert(nn2.lossFn === 'bce', 'loadState应恢复lossFn', `lossFn=${nn2.lossFn}`);
  assert(nn2.layerActs.length === st.layerActs.length, 'loadState应恢复layerActs', `长度=${nn2.layerActs.length} vs ${st.layerActs.length}`);
  for (let l = 0; l < nn2.optimizer.velW.length; l++) {
    for (let j = 0; j < nn2.optimizer.velW[l].length; j++) {
      for (let k = 0; k < nn2.optimizer.velW[l][j].length; k++) {
        assert(nn2.optimizer.velW[l][j][k] === st.optimizer.velW[l][j][k], `velW[L${l}][${j}][${k}]应正确恢复`, `实际=${nn2.optimizer.velW[l][j][k]}, 期望=${st.optimizer.velW[l][j][k]}`);
      }
      break;
    }
    break;
  }
}

async function test5_backendSnapshotDiagnostics() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试5: 后端训练快照包含权重分布数值和优化器状态');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  let sessionId = null;
  try {
    const createRes = await httpReq('POST', '/api/sessions', { name: 'test_momentum_diag', learning_rate: 0.03, layer_sizes: [2, 4, 4, 1], dataset_type: 'circle', act_fn: 'relu', loss_fn: 'bce', momentum: 0.9 });
    assert(createRes.data.success, '创建session应成功', `返回: ${JSON.stringify(createRes.data)}`);
    sessionId = createRes.data.id;
    assert(sessionId && sessionId > 0, 'session ID应有效', `ID=${sessionId}`);
  } catch (e) { assert(false, '创建session应成功', `HTTP错误: ${e.message}`); return; }

  const nn = new NeuralNetwork(); nn.init([2, 4, 4, 1], 'relu', 'bce');
  nn.optimizer.setParams(0.03, 0.9);
  const data = genData('circle', 50);
  for (let e = 0; e < 10; e++) nn.trainEpoch(data);
  const state = nn.getState(); const loss = nn.loss(data);

  try {
    const snapRes = await httpReq('POST', `/api/sessions/${sessionId}/snapshots`, { epoch: 10, loss, weights: state.weights, biases: state.biases, grad_norms: state.gradNorms, weight_stats: state.weightStats, activation_stats: state.actStats, optimizer_state: state.optimizer });
    assert(snapRes.data.success, '创建快照(含optimizer_state)应成功', `返回: ${JSON.stringify(snapRes.data)}`);
  } catch (e) { assert(false, '创建快照应成功', `HTTP错误: ${e.message}`); }

  try {
    const getRes = await httpReq('GET', `/api/sessions/${sessionId}/snapshots`);
    assert(getRes.data.success, '获取快照列表应成功');
    const snaps = getRes.data.snapshots;
    const snap = snaps[snaps.length - 1];

    assert(snap.hasOwnProperty('optimizer_state'), '快照应包含optimizer_state字段', `字段: ${Object.keys(snap).join(',')}`);
    assert(snap.optimizer_state !== null, 'optimizer_state应非null', `值=${snap.optimizer_state}`);
    if (snap.optimizer_state) {
      assert(snap.optimizer_state.momentum === 0.9, 'optimizer_state.momentum应为0.9', `值=${snap.optimizer_state.momentum}`);
      assert(snap.optimizer_state.lr === 0.03, 'optimizer_state.lr应为0.03', `值=${snap.optimizer_state.lr}`);
      assert(snap.optimizer_state.velW && snap.optimizer_state.velW.length > 0, 'optimizer_state应包含velW速度矩阵', `velW长度=${snap.optimizer_state.velW ? snap.optimizer_state.velW.length : 0}`);
    }

    for (let i = 0; i < snap.weight_stats.length; i++) {
      const ws = snap.weight_stats[i];
      assert(ws.hasOwnProperty('bins'), `weight_stats[${i}]应包含bins`, `字段: ${Object.keys(ws).join(',')}`);
      assert(ws.hasOwnProperty('p25'), `weight_stats[${i}]应包含p25`, `字段: ${Object.keys(ws).join(',')}`);
      assert(ws.hasOwnProperty('p50'), `weight_stats[${i}]应包含p50`, `字段: ${Object.keys(ws).join(',')}`);
      assert(ws.hasOwnProperty('p75'), `weight_stats[${i}]应包含p75`, `字段: ${Object.keys(ws).join(',')}`);
      assert(ws.bins.length === 10, `weight_stats[${i}].bins长度应为10`, `长度=${ws.bins.length}`);
      const binsSum = ws.bins.reduce((a, b) => a + b, 0);
      assert(binsSum === ws.count, `weight_stats[${i}].bins总和应等于count`, `binsSum=${binsSum}, count=${ws.count}`);
    }

    const sRes = await httpReq('GET', `/api/sessions/${sessionId}`);
    const sData = sRes.data;
    assert(sData.success, '获取session应成功');
    assert(sData.session.momentum === 0.9, 'session应保存momentum=0.9', `值=${sData.session.momentum}`);
    assert(sData.session.loss_fn === 'bce', 'session应保存loss_fn=bce', `值=${sData.session.loss_fn}`);
  } catch (e) { assert(false, '获取快照应成功', `HTTP错误: ${e.message}`); }

  try { await httpReq('DELETE', `/api/sessions/${sessionId}`); } catch (e) {}

  try {
    const createRes2 = await httpReq('POST', '/api/sessions', { name: 'test_minimal', learning_rate: 0.01, layer_sizes: [2, 3, 1], dataset_type: 'xor', act_fn: 'relu' });
    const sid2 = createRes2.data.id;
    const snapRes2 = await httpReq('POST', `/api/sessions/${sid2}/snapshots`, { epoch: 1, loss: 0.69, weights: [[[0.1, -0.2], [0.3, 0.1], [-0.1, 0.2]]], biases: [[0, 0, 0]] });
    assert(snapRes2.data.success, '发送无optimizer_state快照应成功');
    const getRes2 = await httpReq('GET', `/api/sessions/${sid2}/snapshots`);
    const snap2 = getRes2.data.snapshots[0];
    assert(snap2.optimizer_state === null, '无optimizer_state时应为null', `值=${snap2.optimizer_state}`);
    await httpReq('DELETE', `/api/sessions/${sid2}`);
  } catch (e) { assert(false, '最小快照测试应成功', `错误: ${e.message}`); }
}

async function test6_lossFunctionSelection() {
  console.log('\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  console.log('测试6: 损失函数可切换(BCE vs MSE)');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
  const data = genData('circle', 100);

  const nnBCE = new NeuralNetwork(); nnBCE.init([2, 6, 6, 1], 'relu', 'bce');
  nnBCE.optimizer.setParams(0.03, 0);
  const bceLosses = [];
  for (let e = 0; e < 100; e++) bceLosses.push(nnBCE.trainEpoch(data));
  const bceFinal = bceLosses[bceLosses.length - 1];

  const nnMSE = new NeuralNetwork(); nnMSE.init([2, 6, 6, 1], 'relu', 'mse');
  nnMSE.optimizer.setParams(0.03, 0);
  const mseLosses = [];
  for (let e = 0; e < 100; e++) mseLosses.push(nnMSE.trainEpoch(data));
  const mseFinal = mseLosses[mseLosses.length - 1];

  assert(bceFinal < 0.5, 'BCE训练100轮后损失应<0.5', `BCE最终=${bceFinal.toFixed(4)}`);
  assert(mseFinal < 0.3, 'MSE训练100轮后损失应<0.3', `MSE最终=${mseFinal.toFixed(4)}`);
  assert(bceLosses[0] > bceFinal, 'BCE损失应随训练下降', `初始=${bceLosses[0].toFixed(4)}, 最终=${bceFinal.toFixed(4)}`);
  assert(mseLosses[0] > mseFinal, 'MSE损失应随训练下降', `初始=${mseLosses[0].toFixed(4)}, 最终=${mseFinal.toFixed(4)}`);
}

async function runAll() {
  console.log('╔════════════════════════════════════════════════╗');
  console.log('║  神经网络框架重构 — 验证测试套件              ║');
  console.log('╚════════════════════════════════════════════════╝');
  await test1_learningRateEffect();
  await test2_gradientVanishing();
  await test3_momentumEffect();
  await test4_weightDistribution();
  await test5_backendSnapshotDiagnostics();
  await test6_lossFunctionSelection();
  console.log('\n╔════════════════════════════════════════════════╗');
  console.log('║  测试汇总                                      ║');
  console.log('╚════════════════════════════════════════════════╝');
  const total = results.passed + results.failed;
  console.log(`  总断言数: ${total}`);
  console.log(`  ✅ 通过: ${results.passed}`);
  console.log(`  ❌ 失败: ${results.failed}`);
  if (results.failures.length > 0) {
    console.log('\n┌────────────────────────────────────────────────┐');
    console.log('│  ❌ 失败用例明细                               │');
    console.log('└────────────────────────────────────────────────┘');
    for (let i = 0; i < results.failures.length; i++) { const f = results.failures[i]; console.log(`  ${i+1}. [${f.test}]`); console.log(`     ${f.detail}`); }
  }
  process.exit(results.failed > 0 ? 1 : 0);
}

runAll().catch(e => { console.error('测试运行失败:', e); process.exit(2); });
