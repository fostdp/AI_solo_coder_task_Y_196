const Activations = {
  relu:     { fn: x => x > 0 ? x : 0,           deriv: a => a > 0 ? 1 : 0,   initScale: n => Math.sqrt(2.0 / n) },
  tanh:     { fn: x => Math.tanh(x),              deriv: a => 1 - a * a,       initScale: n => Math.sqrt(1.0 / n) },
  sigmoid:  { fn: x => 1/(1+Math.exp(-Math.max(-500,Math.min(500,x)))), deriv: a => a*(1-a), initScale: n => Math.sqrt(1.0 / n) },
  get(name) { return this[name] || this.relu; }
};

const Losses = {
  bce: {
    compute(output, target) {
      const eps = 1e-10;
      const p = Math.min(Math.max(output[0], eps), 1 - eps);
      return -target[0] * Math.log(p) - (1 - target[0]) * Math.log(1 - p);
    },
    outputDelta(output, target) { return [output[0] - target[0]]; },
    batchLoss(nn, data) {
      let t = 0; const eps = 1e-10;
      for (const s of data) {
        const o = nn.forward(s.input);
        const p = Math.min(Math.max(o[0], eps), 1 - eps);
        t += -s.target[0] * Math.log(p) - (1 - s.target[0]) * Math.log(1 - p);
      }
      return t / data.length;
    }
  },
  mse: {
    compute(output, target) { const d = output[0] - target[0]; return d * d; },
    outputDelta(output, target) { const a = output[0]; return [2 * (a - target[0]) * a * (1 - a)]; },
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
    const mu = this.momentum, lr = this.lr, L = this.net.weights.length;
    for (let l = 0; l < L; l++) {
      const d = deltas[l], a = activations[l], w = this.net.weights[l], b = this.net.biases[l];
      const vw = this.velW[l], vb = this.velB[l];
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
  constructor() {
    this.layerSizes = []; this.weights = []; this.biases = []; this.activations = [];
    this.deltas = []; this.layerActs = []; this.actFn = 'relu'; this.lossFn = 'bce';
    this.gradNorms = []; this.weightStats = []; this.actStats = []; this.optimizer = null;
  }
  init(sizes, actFn, lossFn) {
    this.layerSizes = sizes; this.actFn = actFn || 'relu'; this.lossFn = lossFn || 'bce';
    this.weights = []; this.biases = []; this.activations = []; this.deltas = [];
    this.gradNorms = []; this.weightStats = []; this.actStats = [];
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
    const lossObj = Losses.get(this.lossFn); const oA = this.activations[L];
    this.deltas[L - 1] = lossObj.outputDelta(oA, target);
    for (let l = L - 2; l >= 0; l--) {
      const d = [], nd = this.deltas[l + 1], nw = this.weights[l + 1], a = this.activations[l + 1];
      const actObj = Activations.get(this.layerActs[l]);
      for (let j = 0; j < a.length; j++) { let es = 0; for (let k = 0; k < nd.length; k++) es += nd[k] * nw[k][j]; d.push(es * actObj.deriv(a[j])); }
      this.deltas[l] = d;
    }
    this.optimizer.step(this.deltas, this.activations);
    for (let l = 0; l < L; l++) {
      const d = this.deltas[l], a = this.activations[l], w = this.weights[l]; let gSum = 0;
      for (let j = 0; j < w.length; j++) { for (let k = 0; k < w[j].length; k++) { gSum += d[j] * d[j] * a[k] * a[k]; } gSum += d[j] * d[j]; }
      this.gradNorms[l] = Math.sqrt(gSum / (w.length * (w[0].length + 1)));
    }
    this.weightStats = this.weights.map(wl => WeightDist.compute(wl));
    this.actStats = [];
    for (let l = 1; l < this.activations.length; l++) {
      const a = this.activations[l]; let sum = 0, sumSq = 0, mn = Infinity, mx = -Infinity;
      for (let j = 0; j < a.length; j++) { sum += a[j]; sumSq += a[j] * a[j]; if (a[j] < mn) mn = a[j]; if (a[j] > mx) mx = a[j]; }
      const mean = sum / a.length; const std = Math.sqrt(sumSq / a.length - mean * mean);
      const dead = this.actFn === 'relu' && l < this.activations.length - 1 ? a.filter(v => v === 0).length / a.length : 0;
      this.actStats.push({ mean, std, min: mn, max: mx, deadRatio: dead });
    }
  }
  loss(data) { return Losses.get(this.lossFn).batchLoss(this, data); }
  accuracy(data) { let c = 0; for (const s of data) { const o = this.forward(s.input); if ((o[0] > 0.5 ? 1 : 0) === (s.target[0] > 0.5 ? 1 : 0)) c++; } return c / data.length; }
  trainEpoch(data) {
    const sh = data.slice();
    for (let i = sh.length - 1; i > 0; i--) { const j = Math.random() * (i + 1) | 0; [sh[i], sh[j]] = [sh[j], sh[i]]; }
    for (const s of sh) { this.forward(s.input); this.backward(s.target); }
    return this.loss(data);
  }
  predict(input) { return this.forward(input); }
  getState() {
    return { layerSizes: this.layerSizes.slice(), weights: this.weights.map(wl => wl.map(r => r.slice())), biases: this.biases.map(bl => Array.from(bl)), actFn: this.actFn, lossFn: this.lossFn, layerActs: this.layerActs.slice(), gradNorms: this.gradNorms.slice(), weightStats: this.weightStats.map(s => Object.assign({}, s)), actStats: this.actStats.map(s => Object.assign({}, s)), optimizer: this.optimizer ? this.optimizer.getState() : null };
  }
  loadState(st) {
    this.layerSizes = st.layerSizes.slice(); this.weights = st.weights.map(wl => wl.map(r => r.slice())); this.biases = st.biases.map(bl => Float64Array.from(bl));
    this.actFn = st.actFn || 'relu'; this.lossFn = st.lossFn || 'bce';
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
  if (type === 'circle') { for (let i = 0; i < n; i++) { const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1; d.push({ input: [x, y], target: [Math.sqrt(x * x + y * y) < 0.55 ? 1 : 0] }); } }
  else if (type === 'xor') { for (let i = 0; i < n; i++) { const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1; d.push({ input: [x, y], target: [x * y > 0 ? 1 : 0] }); } }
  else if (type === 'spiral') { const ppc = n >> 1; for (let c = 0; c < 2; c++) { for (let i = 0; i < ppc; i++) { const r = i / ppc; const t = c * Math.PI + r * 4 * Math.PI + (Math.random() - 0.5) * 0.25; d.push({ input: [r * Math.cos(t), r * Math.sin(t)], target: [c === 0 ? 1 : 0] }); } } }
  else if (type === 'moon') { const h = n >> 1; for (let i = 0; i < h; i++) { const a = Math.PI * i / h; d.push({ input: [Math.cos(a) * 0.7 + (Math.random() - 0.5) * 0.12, Math.sin(a) * 0.7 + (Math.random() - 0.5) * 0.12], target: [1] }); } for (let i = 0; i < h; i++) { const a = Math.PI * i / h; d.push({ input: [0.5 - Math.cos(a) * 0.7 + (Math.random() - 0.5) * 0.12, -0.2 - Math.sin(a) * 0.7 + (Math.random() - 0.5) * 0.12], target: [0] }); } }
  return d;
}

let nn = null, trainData = [], epoch = 0;

self.onmessage = function(e) {
  const msg = e.data;
  switch (msg.type) {
    case 'init': {
      nn = new NeuralNetwork();
      nn.init(msg.config.layerSizes, msg.config.actFn, msg.config.lossFn);
      nn.optimizer.setParams(msg.config.lr, msg.config.momentum);
      trainData = genData(msg.config.dataset, msg.config.samples);
      epoch = 0;
      self.postMessage({ type: 'initialized', state: nn.getState() });
      break;
    }
    case 'trainEpoch': {
      if (!nn) return;
      nn.optimizer.setParams(msg.lr, msg.momentum);
      const loss = nn.trainEpoch(trainData);
      epoch++;
      self.postMessage({ type: 'epochComplete', epoch, loss, gradNorms: nn.gradNorms.slice(), weightStats: nn.weightStats.map(s => Object.assign({}, s)), actStats: nn.actStats.map(s => Object.assign({}, s)) });
      break;
    }
    case 'trainBatch': {
      if (!nn) return;
      nn.optimizer.setParams(msg.lr, msg.momentum);
      const losses = [];
      for (let i = 0; i < msg.steps; i++) {
        const loss = nn.trainEpoch(trainData);
        epoch++;
        losses.push(loss);
      }
      const acc = nn.accuracy(trainData);
      self.postMessage({ type: 'batchComplete', epoch, losses, accuracy: acc, state: nn.getState(), gradNorms: nn.gradNorms.slice(), weightStats: nn.weightStats.map(s => Object.assign({}, s)), actStats: nn.actStats.map(s => Object.assign({}, s)) });
      break;
    }
    case 'predict': {
      if (!nn) return;
      const outputs = msg.inputs.map(inp => nn.predict(inp));
      self.postMessage({ type: 'predictions', outputs });
      break;
    }
    case 'getState': {
      if (!nn) return;
      self.postMessage({ type: 'state', state: nn.getState() });
      break;
    }
    case 'loadState': {
      if (!nn) { nn = new NeuralNetwork(); }
      nn.loadState(msg.state);
      epoch = msg.epoch || 0;
      self.postMessage({ type: 'stateLoaded', state: nn.getState() });
      break;
    }
    case 'setParams': {
      if (nn && nn.optimizer) nn.optimizer.setParams(msg.lr, msg.momentum);
      break;
    }
    case 'genData': {
      trainData = genData(msg.dataset, msg.samples);
      self.postMessage({ type: 'dataReady', size: trainData.length });
      break;
    }
    case 'accuracy': {
      if (!nn) return;
      const acc = nn.accuracy(trainData);
      self.postMessage({ type: 'accuracy', accuracy: acc });
      break;
    }
  }
};
