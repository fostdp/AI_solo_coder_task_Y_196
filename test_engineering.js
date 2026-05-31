const http = require('http');
function api(method, path, body) {
  return new Promise((resolve, reject) => {
    const opts = { hostname: 'localhost', port: 3088, path, method, headers: { 'Content-Type': 'application/json' } };
    const req = http.request(opts, res => { let d = ''; res.on('data', c => d += c); res.on('end', () => { try { resolve(JSON.parse(d)); } catch(e) { resolve({raw:d}); } }); });
    if (body) req.write(JSON.stringify(body)); req.end();
  });
}

let passCount = 0, failCount = 0;
function assert(cond, msg) {
  if (cond) { passCount++; console.log('  ✅ ' + msg); }
  else { failCount++; console.log('  ❌ ' + msg); }
}

async function test() {
  console.log('╔════════════════════════════════════════════════╗');
  console.log('║  工程化落地 — 端到端验证测试                   ║');
  console.log('╚════════════════════════════════════════════════╝');

  console.log('\n━━ 测试1: 基础Session和Snapshot API ━━');
  const s1 = await api('POST', '/api/sessions', { name: 'test1', learning_rate: 0.03, layer_sizes: [2, 6, 6, 1], dataset_type: 'circle', act_fn: 'relu', loss_fn: 'bce', momentum: 0.5 });
  assert(s1.success, '创建session应成功');
  assert(s1.id > 0, 'session ID应有效');

  const snap = await api('POST', '/api/sessions/' + s1.id + '/snapshots', {
    epoch: 10, loss: 0.5, weights: [[[0.1, 0.2], [0.3, 0.4]]], biases: [[0.1, 0.2]],
    grad_norms: [0.01, 0.02], weight_stats: [{ mean: 0.1, std: 0.05, bins: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], binEdges: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], p25: 0.25, p50: 0.5, p75: 0.75 }],
    activation_stats: [{ mean: 0.5, std: 0.3 }],
    optimizer_state: { lr: 0.03, momentum: 0.5, velW: [[[0.01, 0.02]]], velB: [[0.01]] }
  });
  assert(snap.success, '创建snapshot应成功');

  const snap2 = await api('POST', '/api/sessions/' + s1.id + '/snapshots', {
    epoch: 20, loss: 0.3, weights: [[[0.15, 0.25], [0.35, 0.45]]], biases: [[0.15, 0.25]],
    grad_norms: [0.005, 0.01], weight_stats: [{ mean: 0.15, std: 0.06, bins: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11], binEdges: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], p25: 0.3, p50: 0.55, p75: 0.8 }],
    activation_stats: [{ mean: 0.55, std: 0.28 }]
  });
  assert(snap2.success, '创建第二个snapshot应成功');

  console.log('\n━━ 测试2: 训练曲线对比 API ━━');
  const cmp = await api('GET', '/api/sessions/compare?ids=' + s1.id);
  assert(cmp.success, '对比API应成功');
  assert(cmp.comparisons.length === 1, '对比结果应包含1个session');
  assert(cmp.comparisons[0].curve.length === 2, '曲线应有2个数据点');
  assert(cmp.comparisons[0].curve[0].epoch === 10, '第一个点epoch=10');
  assert(cmp.comparisons[0].curve[1].loss === 0.3, '第二个点loss=0.3');
  assert(cmp.comparisons[0].momentum === 0.5, '对比应包含momentum=0.5');

  console.log('\n━━ 测试3: 超参数自动搜索 API ━━');
  const search = await api('POST', '/api/hyperparam-search', {
    lr_values: [0.01, 0.03],
    momentum_values: [0, 0.5],
    layer_configs: [[2, 4, 4, 1]],
    epochs: 20,
    dataset: 'circle',
    samples: 100,
    loss_fn: 'bce',
    act_fns: ['relu']
  });
  assert(search.success, '搜索启动应成功');
  assert(search.status === 'running', '搜索初始状态应为running');

  console.log('  ⏳ 等待搜索完成...');
  await new Promise(r => setTimeout(r, 8000));

  const sr = await api('GET', '/api/hyperparam-search/' + search.id);
  assert(sr.success, '获取搜索结果应成功');
  assert(sr.search.status === 'completed', '搜索状态应为completed');
  assert(sr.search.results.length === 4, '应有4组搜索结果(2LR x 2Mom x 1Arch)');
  assert(sr.search.best_config !== null, '应有最佳配置');
  assert(sr.search.best_loss !== null, '应有最佳损失');
  if (sr.search.best_config) {
    console.log('  🏆 最佳配置: LR=' + sr.search.best_config.lr + ' μ=' + sr.search.best_config.momentum + ' ' + sr.search.best_config.layerSizes.join('-'));
    console.log('  🏆 最佳损失: ' + sr.search.best_loss.toFixed(4));
  }

  for (let i = 0; i < sr.search.results.length; i++) {
    const r = sr.search.results[i];
    assert(r.finalLoss > 0, '结果' + i + '应有finalLoss');
    assert(r.lossCurve && r.lossCurve.length === 20, '结果' + i + '应有20个loss点');
  }

  console.log('\n━━ 测试4: 搜索历史列表 API ━━');
  const sl = await api('GET', '/api/hyperparam-searches');
  assert(sl.success, '搜索列表应成功');
  assert(sl.searches.length >= 1, '应至少有1条搜索记录');

  console.log('\n━━ 测试5: 多Session对比 ━━');
  const s2 = await api('POST', '/api/sessions', { name: 'test2', learning_rate: 0.1, layer_sizes: [2, 8, 8, 1], dataset_type: 'xor', act_fn: 'relu', loss_fn: 'bce', momentum: 0.9 });
  await api('POST', '/api/sessions/' + s2.id + '/snapshots', { epoch: 5, loss: 0.7, weights: [[[0.2]]], biases: [[0.1]] });
  await api('POST', '/api/sessions/' + s2.id + '/snapshots', { epoch: 15, loss: 0.4, weights: [[[0.3]]], biases: [[0.2]] });

  const cmp2 = await api('GET', '/api/sessions/compare?ids=' + s1.id + ',' + s2.id);
  assert(cmp2.success, '多Session对比应成功');
  assert(cmp2.comparisons.length === 2, '对比应包含2个session');
  assert(cmp2.comparisons[1].learning_rate === 0.1, '第二个session LR=0.1');
  assert(cmp2.comparisons[1].momentum === 0.9, '第二个session μ=0.9');

  console.log('\n━━ 测试6: 静态文件可访问性 ━━');
  const indexRes = await new Promise((resolve) => {
    http.get('http://localhost:3088/', res => { let d = ''; res.on('data', c => d += c); res.on('end', () => resolve(d)); });
  });
  assert(indexRes.includes('神经网络训练可视化'), '首页应包含标题');
  assert(indexRes.includes('app.js'), '首页应引用app.js');
  assert(indexRes.includes('nn-worker.js') === false, '首页不应直接引用worker');

  const workerRes = await new Promise((resolve) => {
    http.get('http://localhost:3088/nn-worker.js', res => { let d = ''; res.on('data', c => d += c); res.on('end', () => resolve(d)); });
  });
  assert(workerRes.includes('self.onmessage'), 'Worker文件应包含onmessage');
  assert(workerRes.includes('trainBatch'), 'Worker应支持trainBatch');

  const appJsRes = await new Promise((resolve) => {
    http.get('http://localhost:3088/app.js', res => { let d = ''; res.on('data', c => d += c); res.on('end', () => resolve(d)); });
  });
  assert(appJsRes.includes('initWorker'), 'app.js应包含initWorker');
  assert(appJsRes.includes('startSearch'), 'app.js应包含startSearch');
  assert(appJsRes.includes('loadCompareCurves'), 'app.js应包含loadCompareCurves');
  assert(appJsRes.includes('addArchLayer'), 'app.js应包含addArchLayer');

  console.log('\n╔════════════════════════════════════════════════╗');
  console.log('║  测试汇总                                      ║');
  console.log('╚════════════════════════════════════════════════╝');
  console.log('  总断言数: ' + (passCount + failCount));
  console.log('  ✅ 通过: ' + passCount);
  console.log('  ❌ 失败: ' + failCount);
  if (failCount === 0) console.log('\n  🎉 所有端到端测试通过！');
  else console.log('\n  ⚠️ 有 ' + failCount + ' 个测试失败，请检查！');
  process.exit(failCount > 0 ? 1 : 0);
}

test().catch(e => { console.error('Test error:', e); process.exit(1); });
