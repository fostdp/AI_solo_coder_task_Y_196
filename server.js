const express = require('express');
const path = require('path');
const fs = require('fs');
const initSqlJs = require('sql.js');

const app = express();
app.use(express.json({ limit: '10mb' }));
app.use(express.static(path.join(__dirname, 'public')));

let db = null;
const DB_PATH = path.join(__dirname, 'data', 'nn_visualizer.db');
const searchJobs = new Map();

async function initDB() {
  const SQL = await initSqlJs();
  const dir = path.dirname(DB_PATH);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  if (fs.existsSync(DB_PATH)) {
    const buf = fs.readFileSync(DB_PATH);
    db = new SQL.Database(buf);
  } else {
    db = new SQL.Database();
  }
  db.run(`CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    learning_rate REAL NOT NULL,
    layer_sizes TEXT NOT NULL,
    dataset_type TEXT NOT NULL DEFAULT 'circle',
    act_fn TEXT NOT NULL DEFAULT 'relu',
    loss_fn TEXT NOT NULL DEFAULT 'bce',
    momentum REAL NOT NULL DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
  )`);
  db.run(`CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    epoch INTEGER NOT NULL,
    loss REAL NOT NULL,
    weights TEXT NOT NULL,
    biases TEXT NOT NULL,
    grad_norms TEXT NOT NULL DEFAULT '[]',
    weight_stats TEXT NOT NULL DEFAULT '[]',
    activation_stats TEXT NOT NULL DEFAULT '[]',
    optimizer_state TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (session_id) REFERENCES sessions(id)
  )`);
  db.run(`CREATE TABLE IF NOT EXISTS hyperparam_searches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    status TEXT NOT NULL DEFAULT 'running',
    config TEXT NOT NULL,
    results TEXT NOT NULL DEFAULT '[]',
    best_config TEXT,
    best_loss REAL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    completed_at DATETIME
  )`);
  try { db.run('ALTER TABLE sessions ADD COLUMN loss_fn TEXT NOT NULL DEFAULT \'bce\''); } catch (e) {}
  try { db.run('ALTER TABLE sessions ADD COLUMN momentum REAL NOT NULL DEFAULT 0'); } catch (e) {}
  try { db.run('ALTER TABLE snapshots ADD COLUMN grad_norms TEXT NOT NULL DEFAULT \'[]\''); } catch (e) {}
  try { db.run('ALTER TABLE snapshots ADD COLUMN weight_stats TEXT NOT NULL DEFAULT \'[]\''); } catch (e) {}
  try { db.run('ALTER TABLE snapshots ADD COLUMN activation_stats TEXT NOT NULL DEFAULT \'[]\''); } catch (e) {}
  try { db.run('ALTER TABLE snapshots ADD COLUMN optimizer_state TEXT'); } catch (e) {}
  saveDB();
}

function saveDB() {
  try {
    const data = db.export();
    const buf = Buffer.from(data);
    fs.writeFileSync(DB_PATH, buf);
  } catch (e) {
    console.error('DB save error:', e.message);
  }
}

function queryAll(sql, params) {
  try {
    const stmt = db.prepare(sql);
    if (params) stmt.bind(params);
    const rows = [];
    while (stmt.step()) {
      rows.push(stmt.getAsObject());
    }
    stmt.free();
    return rows;
  } catch (e) {
    console.error('Query error:', e.message);
    return [];
  }
}

function runSql(sql, params) {
  try {
    if (params) {
      db.run(sql, params);
    } else {
      db.run(sql);
    }
    return true;
  } catch (e) {
    console.error('Run error:', e.message);
    return false;
  }
}

app.get('/api/sessions', (req, res) => {
  const rows = queryAll('SELECT * FROM sessions ORDER BY id DESC');
  const sessions = rows.map(row => ({
    id: row.id,
    name: row.name,
    learning_rate: row.learning_rate,
    layer_sizes: JSON.parse(row.layer_sizes),
    dataset_type: row.dataset_type,
    act_fn: row.act_fn || 'relu',
    loss_fn: row.loss_fn || 'bce',
    momentum: row.momentum || 0,
    created_at: row.created_at
  }));
  res.json({ success: true, sessions });
});

app.post('/api/sessions', (req, res) => {
  const { name, learning_rate, layer_sizes, dataset_type, act_fn, loss_fn, momentum } = req.body;
  runSql(
    'INSERT INTO sessions (name, learning_rate, layer_sizes, dataset_type, act_fn, loss_fn, momentum) VALUES (?, ?, ?, ?, ?, ?, ?)',
    [name || 'Untitled', learning_rate, JSON.stringify(layer_sizes), dataset_type || 'circle', act_fn || 'relu', loss_fn || 'bce', momentum || 0]
  );
  const rows = queryAll('SELECT last_insert_rowid() as id');
  const id = rows.length > 0 ? rows[0].id : null;
  saveDB();
  res.json({ success: true, id });
});

app.get('/api/sessions/compare', (req, res) => {
  const idsParam = req.query.ids;
  if (!idsParam) {
    return res.json({ success: false, error: 'ids parameter required (comma-separated)' });
  }
  const ids = idsParam.split(',').map(id => parseInt(id)).filter(id => !isNaN(id));
  if (!ids.length) {
    return res.json({ success: false, error: 'no valid ids' });
  }
  const comparisons = [];
  for (const sid of ids) {
    const sessRows = queryAll('SELECT * FROM sessions WHERE id = ?', [sid]);
    if (!sessRows.length) continue;
    const sess = sessRows[0];
    const snapRows = queryAll('SELECT epoch, loss FROM snapshots WHERE session_id = ? ORDER BY epoch ASC', [sid]);
    const curve = snapRows.map(r => ({ epoch: r.epoch, loss: r.loss }));
    comparisons.push({
      session_id: sess.id,
      name: sess.name,
      learning_rate: sess.learning_rate,
      layer_sizes: JSON.parse(sess.layer_sizes),
      dataset_type: sess.dataset_type,
      act_fn: sess.act_fn || 'relu',
      loss_fn: sess.loss_fn || 'bce',
      momentum: sess.momentum || 0,
      curve
    });
  }
  res.json({ success: true, comparisons });
});

app.get('/api/sessions/:id', (req, res) => {
  const rows = queryAll('SELECT * FROM sessions WHERE id = ?', [req.params.id]);
  if (rows.length > 0) {
    const row = rows[0];
    res.json({
      success: true,
      session: {
        id: row.id,
        name: row.name,
        learning_rate: row.learning_rate,
        layer_sizes: JSON.parse(row.layer_sizes),
        dataset_type: row.dataset_type,
        act_fn: row.act_fn || 'relu',
        loss_fn: row.loss_fn || 'bce',
        momentum: row.momentum || 0,
        created_at: row.created_at
      }
    });
  } else {
    res.json({ success: false, error: 'Session not found' });
  }
});

app.delete('/api/sessions/:id', (req, res) => {
  runSql('DELETE FROM snapshots WHERE session_id = ?', [req.params.id]);
  runSql('DELETE FROM sessions WHERE id = ?', [req.params.id]);
  saveDB();
  res.json({ success: true });
});

app.get('/api/sessions/:id/snapshots', (req, res) => {
  const rows = queryAll('SELECT * FROM snapshots WHERE session_id = ? ORDER BY epoch ASC', [req.params.id]);
  const snapshots = rows.map(row => ({
    id: row.id,
    session_id: row.session_id,
    epoch: row.epoch,
    loss: row.loss,
    weights: JSON.parse(row.weights),
    biases: JSON.parse(row.biases),
    grad_norms: row.grad_norms ? JSON.parse(row.grad_norms) : [],
    weight_stats: row.weight_stats ? JSON.parse(row.weight_stats) : [],
    activation_stats: row.activation_stats ? JSON.parse(row.activation_stats) : [],
    optimizer_state: row.optimizer_state ? JSON.parse(row.optimizer_state) : null,
    created_at: row.created_at
  }));
  res.json({ success: true, snapshots });
});

app.post('/api/sessions/:id/snapshots', (req, res) => {
  const { epoch, loss, weights, biases, grad_norms, weight_stats, activation_stats, optimizer_state } = req.body;
  runSql(
    'INSERT INTO snapshots (session_id, epoch, loss, weights, biases, grad_norms, weight_stats, activation_stats, optimizer_state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
    [
      req.params.id, epoch, loss,
      JSON.stringify(weights), JSON.stringify(biases),
      JSON.stringify(grad_norms || []),
      JSON.stringify(weight_stats || []),
      JSON.stringify(activation_stats || []),
      optimizer_state ? JSON.stringify(optimizer_state) : null
    ]
  );
  const rows = queryAll('SELECT last_insert_rowid() as id');
  const id = rows.length > 0 ? rows[0].id : null;
  saveDB();
  res.json({ success: true, id });
});

app.get('/api/sessions/:id/diagnostics', (req, res) => {
  const rows = queryAll(
    'SELECT epoch, loss, grad_norms, weight_stats, activation_stats, optimizer_state FROM snapshots WHERE session_id = ? ORDER BY epoch ASC',
    [req.params.id]
  );
  const diagnostics = rows.map(row => ({
    epoch: row.epoch,
    loss: row.loss,
    grad_norms: row.grad_norms ? JSON.parse(row.grad_norms) : [],
    weight_stats: row.weight_stats ? JSON.parse(row.weight_stats) : [],
    activation_stats: row.activation_stats ? JSON.parse(row.activation_stats) : [],
    optimizer_state: row.optimizer_state ? JSON.parse(row.optimizer_state) : null
  }));
  res.json({ success: true, diagnostics });
});

app.post('/api/hyperparam-search', (req, res) => {
  const config = req.body;
  const searchId = Date.now();
  const rowId = insertSearchJob(config);
  if (!rowId) {
    return res.json({ success: false, error: 'failed to create search job' });
  }
  runSearchAsync(rowId, config);
  res.json({ success: true, id: rowId, status: 'running' });
});

app.get('/api/hyperparam-search/:id', (req, res) => {
  const rows = queryAll('SELECT * FROM hyperparam_searches WHERE id = ?', [req.params.id]);
  if (!rows.length) {
    return res.json({ success: false, error: 'search not found' });
  }
  const row = rows[0];
  res.json({
    success: true,
    search: {
      id: row.id,
      status: row.status,
      config: JSON.parse(row.config),
      results: JSON.parse(row.results),
      best_config: row.best_config ? JSON.parse(row.best_config) : null,
      best_loss: row.best_loss,
      created_at: row.created_at,
      completed_at: row.completed_at
    }
  });
});

app.get('/api/hyperparam-searches', (req, res) => {
  const rows = queryAll('SELECT * FROM hyperparam_searches ORDER BY id DESC LIMIT 20');
  const searches = rows.map(row => ({
    id: row.id,
    status: row.status,
    config: JSON.parse(row.config),
    best_config: row.best_config ? JSON.parse(row.best_config) : null,
    best_loss: row.best_loss,
    result_count: JSON.parse(row.results).length,
    created_at: row.created_at,
    completed_at: row.completed_at
  }));
  res.json({ success: true, searches });
});

function insertSearchJob(config) {
  runSql(
    'INSERT INTO hyperparam_searches (status, config, results) VALUES (?, ?, ?)',
    ['running', JSON.stringify(config), '[]']
  );
  const rows = queryAll('SELECT last_insert_rowid() as id');
  saveDB();
  return rows.length > 0 ? rows[0].id : null;
}

function runSearchAsync(searchId, config) {
  setImmediate(() => {
    try {
      const results = executeGridSearch(config);
      let best = null;
      for (const r of results) {
        if (!best || r.finalLoss < best.finalLoss) best = r;
      }
      runSql(
        'UPDATE hyperparam_searches SET status = ?, results = ?, best_config = ?, best_loss = ?, completed_at = CURRENT_TIMESTAMP WHERE id = ?',
        ['completed', JSON.stringify(results), best ? JSON.stringify(best.config) : null, best ? best.finalLoss : null, searchId]
      );
      saveDB();
    } catch (e) {
      runSql(
        'UPDATE hyperparam_searches SET status = ?, results = ? WHERE id = ?',
        ['failed', JSON.stringify({ error: e.message }), searchId]
      );
      saveDB();
    }
  });
}

function executeGridSearch(config) {
  const lrValues = config.lr_values || [0.001, 0.01, 0.03, 0.1];
  const momentumValues = config.momentum_values || [0, 0.3, 0.5, 0.9];
  const layerConfigs = config.layer_configs || [[2, 6, 6, 1], [2, 8, 8, 1], [2, 6, 6, 6, 1]];
  const actFns = config.act_fns || ['relu'];
  const dataset = config.dataset || 'circle';
  const samples = config.samples || 200;
  const epochs = config.epochs || 100;
  const lossFn = config.loss_fn || 'bce';

  const results = [];
  for (const lr of lrValues) {
    for (const mom of momentumValues) {
      for (const layers of layerConfigs) {
        for (const actFn of actFns) {
          const result = trainEval({ lr, momentum: mom, layerSizes: layers, actFn, lossFn, dataset, samples, epochs });
          results.push(result);
        }
      }
    }
  }
  return results;
}

function trainEval(params) {
  const { NeuralNetwork: NN } = require('./nn');
  const nn = new NN(params.layerSizes);

  const dataMap = {
    circle: (n) => {
      const d = [];
      for (let i = 0; i < n; i++) { const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1; d.push({ input: [x, y], target: [Math.sqrt(x * x + y * y) < 0.55 ? 1 : 0] }); }
      return d;
    },
    xor: (n) => {
      const d = [];
      for (let i = 0; i < n; i++) { const x = Math.random() * 2 - 1, y = Math.random() * 2 - 1; d.push({ input: [x, y], target: [x * y > 0 ? 1 : 0] }); }
      return d;
    },
    spiral: (n) => {
      const d = []; const ppc = n >> 1;
      for (let c = 0; c < 2; c++) { for (let i = 0; i < ppc; i++) { const r = i / ppc; const t = c * Math.PI + r * 4 * Math.PI + (Math.random() - 0.5) * 0.25; d.push({ input: [r * Math.cos(t), r * Math.sin(t)], target: [c === 0 ? 1 : 0] }); } }
      return d;
    },
    moon: (n) => {
      const d = []; const h = n >> 1;
      for (let i = 0; i < h; i++) { const a = Math.PI * i / h; d.push({ input: [Math.cos(a) * 0.7 + (Math.random() - 0.5) * 0.12, Math.sin(a) * 0.7 + (Math.random() - 0.5) * 0.12], target: [1] }); }
      for (let i = 0; i < h; i++) { const a = Math.PI * i / h; d.push({ input: [0.5 - Math.cos(a) * 0.7 + (Math.random() - 0.5) * 0.12, -0.2 - Math.sin(a) * 0.7 + (Math.random() - 0.5) * 0.12], target: [0] }); }
      return d;
    }
  };
  const genFn = dataMap[params.dataset] || dataMap.circle;
  const data = genFn(params.samples);
  const losses = [];
  for (let e = 0; e < params.epochs; e++) {
    const loss = nn.trainEpoch(data, params.lr);
    losses.push(loss);
  }
  const finalLoss = losses[losses.length - 1];
  const minLoss = Math.min(...losses);
  const last10 = losses.slice(-10);
  const last10Mean = last10.reduce((a, b) => a + b, 0) / last10.length;
  return {
    config: { lr: params.lr, momentum: params.momentum, layerSizes: params.layerSizes, actFn: params.actFn, lossFn: params.lossFn },
    finalLoss,
    minLoss,
    last10Mean,
    lossCurve: losses,
    epochs: params.epochs
  };
}

const PORT = 3088;
initDB().then(() => {
  app.listen(PORT, () => {
    console.log(`NN Visualizer server running at http://localhost:${PORT}`);
  });
}).catch(err => {
  console.error('Failed to initialize database:', err);
  process.exit(1);
});
