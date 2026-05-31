class NeuralNetwork {
  constructor(layerSizes) {
    this.layerSizes = layerSizes;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    this.zValues = [];
    this.deltas = [];
    this.initializeWeights();
  }

  initializeWeights() {
    this.weights = [];
    this.biases = [];
    for (let i = 0; i < this.layerSizes.length - 1; i++) {
      const rows = this.layerSizes[i + 1];
      const cols = this.layerSizes[i];
      const scale = Math.sqrt(2.0 / (cols + rows));
      const w = [];
      for (let r = 0; r < rows; r++) {
        const row = [];
        for (let c = 0; c < cols; c++) {
          row.push((Math.random() * 2 - 1) * scale);
        }
        w.push(row);
      }
      this.weights.push(w);
      const b = [];
      for (let r = 0; r < rows; r++) {
        b.push(0);
      }
      this.biases.push(b);
    }
  }

  sigmoid(x) {
    if (x > 500) return 1;
    if (x < -500) return 0;
    return 1 / (1 + Math.exp(-x));
  }

  sigmoidDerivative(a) {
    return a * (1 - a);
  }

  relu(x) {
    return x > 0 ? x : 0;
  }

  reluDerivative(a) {
    return a > 0 ? 1 : 0;
  }

  activate(x, isOutput) {
    return isOutput ? this.sigmoid(x) : this.relu(x);
  }

  activateDerivative(a, isOutput) {
    return isOutput ? this.sigmoidDerivative(a) : this.reluDerivative(a);
  }

  forward(input) {
    this.activations = [input.slice()];
    this.zValues = [];
    let current = input.slice();
    for (let l = 0; l < this.weights.length; l++) {
      const isOutput = l === this.weights.length - 1;
      const w = this.weights[l];
      const b = this.biases[l];
      const z = [];
      const a = [];
      for (let j = 0; j < w.length; j++) {
        let sum = b[j];
        for (let k = 0; k < current.length; k++) {
          sum += w[j][k] * current[k];
        }
        z.push(sum);
        a.push(this.activate(sum, isOutput));
      }
      this.zValues.push(z);
      this.activations.push(a);
      current = a;
    }
    return current;
  }

  backward(target, learningRate) {
    const L = this.weights.length;
    this.deltas = new Array(L);

    const outputActivation = this.activations[L];
    const outputDelta = [];
    for (let j = 0; j < outputActivation.length; j++) {
      const error = outputActivation[j] - target[j];
      const deriv = this.activateDerivative(outputActivation[j], true);
      outputDelta.push(error * deriv);
    }
    this.deltas[L - 1] = outputDelta;

    for (let l = L - 2; l >= 0; l--) {
      const delta = [];
      const nextDelta = this.deltas[l + 1];
      const nextW = this.weights[l + 1];
      const a = this.activations[l + 1];
      for (let j = 0; j < a.length; j++) {
        let errorSum = 0;
        for (let k = 0; k < nextDelta.length; k++) {
          errorSum += nextDelta[k] * nextW[k][j];
        }
        const deriv = this.activateDerivative(a[j], false);
        delta.push(errorSum * deriv);
      }
      this.deltas[l] = delta;
    }

    for (let l = 0; l < L; l++) {
      const a = this.activations[l];
      const delta = this.deltas[l];
      for (let j = 0; j < this.weights[l].length; j++) {
        for (let k = 0; k < this.weights[l][j].length; k++) {
          this.weights[l][j][k] -= learningRate * delta[j] * a[k];
        }
        this.biases[l][j] -= learningRate * delta[j];
      }
    }
  }

  computeLoss(data) {
    let totalLoss = 0;
    for (const sample of data) {
      const output = this.forward(sample.input);
      for (let j = 0; j < output.length; j++) {
        const diff = output[j] - sample.target[j];
        totalLoss += diff * diff;
      }
    }
    return totalLoss / data.length;
  }

  trainEpoch(data, learningRate) {
    const shuffled = data.slice().sort(() => Math.random() - 0.5);
    for (const sample of shuffled) {
      this.forward(sample.input);
      this.backward(sample.target, learningRate);
    }
    return this.computeLoss(data);
  }

  predict(input) {
    return this.forward(input);
  }

  getState() {
    return {
      layerSizes: this.layerSizes.slice(),
      weights: this.weights.map(wl => wl.map(row => row.slice())),
      biases: this.biases.map(bl => bl.slice()),
    };
  }

  loadState(state) {
    this.layerSizes = state.layerSizes.slice();
    this.weights = state.weights.map(wl => wl.map(row => row.slice()));
    this.biases = state.biases.map(bl => bl.slice());
  }
}

function generateCircleData(n, noise) {
  const data = [];
  for (let i = 0; i < n; i++) {
    const x = Math.random() * 2 - 1;
    const y = Math.random() * 2 - 1;
    const dist = Math.sqrt(x * x + y * y);
    const label = dist < 0.6 ? 1 : 0;
    if (noise && Math.random() < noise) {
      data.push({ input: [x, y], target: [1 - label] });
    } else {
      data.push({ input: [x, y], target: [label] });
    }
  }
  return data;
}

function generateXORData(n) {
  const data = [];
  for (let i = 0; i < n; i++) {
    const x = Math.random() * 2 - 1;
    const y = Math.random() * 2 - 1;
    const label = (x * y > 0) ? 1 : 0;
    data.push({ input: [x, y], target: [label] });
  }
  return data;
}

function generateSpiralData(n, classes) {
  const data = [];
  const pointsPerClass = Math.floor(n / classes);
  for (let c = 0; c < classes; c++) {
    for (let i = 0; i < pointsPerClass; i++) {
      const r = i / pointsPerClass;
      const t = c * 2 * Math.PI / classes + r * 4 * Math.PI + (Math.random() - 0.5) * 0.3;
      const x = r * Math.cos(t);
      const y = r * Math.sin(t);
      const label = c === 0 ? 1 : 0;
      data.push({ input: [x, y], target: [label] });
    }
  }
  return data;
}

function generateMoonData(n) {
  const data = [];
  const half = Math.floor(n / 2);
  for (let i = 0; i < half; i++) {
    const angle = Math.PI * i / half;
    const x = Math.cos(angle) + (Math.random() - 0.5) * 0.2;
    const y = Math.sin(angle) + (Math.random() - 0.5) * 0.2;
    data.push({ input: [x, y], target: [1] });
  }
  for (let i = 0; i < half; i++) {
    const angle = Math.PI * i / half;
    const x = 1 - Math.cos(angle) + (Math.random() - 0.5) * 0.2;
    const y = 0.5 - Math.sin(angle) + (Math.random() - 0.5) * 0.2;
    data.push({ input: [x, y], target: [0] });
  }
  return data;
}

module.exports = { NeuralNetwork, generateCircleData, generateXORData, generateSpiralData, generateMoonData };
