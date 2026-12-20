{
  const { esc } = window.T;
  const $ = id => document.getElementById(id);

  // 圖譜：取自 kag/data（虛構資料），座標是手排的版面
  const nodes = {
    '星河科技': { type: '公司', x: 330, y: 190, attrs: { 成立年份: '2012', 總部: '台中', 員工數: '850' }, chunks: [0, 1, 2, 3] },
    '林志明': { type: '人物', x: 130, y: 110, attrs: { 職稱: '執行長', 出生年份: '1978' }, chunks: [0] },
    '雲端事業部': { type: '部門', x: 520, y: 90, attrs: { 人數: '320' }, chunks: [1, 3] },
    '邊緣運算事業部': { type: '部門', x: 150, y: 300, attrs: { 人數: '210' }, chunks: [1, 2] },
    '陳美玲': { type: '人物', x: 600, y: 190, attrs: { 出生年份: '1985' }, chunks: [1] },
    '北辰創投': { type: '公司', x: 450, y: 330, attrs: { 總部: '新竹' }, chunks: [1] },
    '周雅婷': { type: '人物', x: 600, y: 360, attrs: {}, chunks: [1] },
    '繁星 AI 閘道器': { type: '產品', x: 70, y: 210, attrs: { 發布年份: '2015', 價格: '1200 美元' }, chunks: [2] },
    '銀河推論平台': { type: '產品', x: 400, y: 40, attrs: { 發布年份: '2021', 價格: '每月 499 美元' }, chunks: [3] },
    '流星邊緣模組': { type: '產品', x: 300, y: 365, attrs: { 發布年份: '2024', 價格: '450 美元' }, chunks: [3] },
  };
  const edges = [
    ['林志明', '擔任執行長', '星河科技'], ['星河科技', '旗下', '雲端事業部'], ['星河科技', '旗下', '邊緣運算事業部'],
    ['陳美玲', '領導', '雲端事業部'], ['北辰創投', '領投 B 輪', '星河科技'], ['周雅婷', '創辦', '北辰創投'],
    ['邊緣運算事業部', '開發', '繁星 AI 閘道器'], ['雲端事業部', '發布', '銀河推論平台'],
    ['流星邊緣模組', '取代', '繁星 AI 閘道器'], ['星河科技', '發布', '流星邊緣模組'],
  ];
  const chunkText = [
    '星河科技成立於 2012 年，總部位於台中，員工數約 850 人。創辦人兼執行長是林志明，出生於 1978 年。',
    '雲端事業部由陳美玲領導，約 320 人。2019 年完成 B 輪募資 1.2 億美元，領投者為北辰創投，創辦人是周雅婷。',
    '第一個產品「繁星 AI 閘道器」2015 年發布，售價 1,200 美元，由邊緣運算事業部開發。',
    '2021 年雲端事業部發布「銀河推論平台」，月費 499 美元。2024 年發布「流星邊緣模組」，售價 450 美元。',
  ];

  // 邏輯形式：retrieve 用 attr 查屬性、rel 沿關係找鄰居（dir: in 表示找指向它的實體）
  const presets = [
    { q: '星河科技成立時，執行長幾歲？', rag: '一般 RAG 要剛好同時抓到成立年份、執行長、出生年份三個事實，還要模型自己減法。',
      steps: [
        { op: 'retrieve', s: '星河科技', rel: '擔任執行長', dir: 'in', q: '星河科技的執行長是誰？' },
        { op: 'retrieve', s: '{1}', attr: '出生年份', q: '{1}哪一年出生？' },
        { op: 'retrieve', s: '星河科技', attr: '成立年份', q: '星河科技哪一年成立？' },
        { op: 'math', expr: '{3} - {2}', q: '成立時執行長幾歲？' },
      ], final: a => `${a[4]} 歲。星河科技 ${a[3]} 年成立，執行長${a[1]}生於 ${a[2]} 年。` },
    { q: '銀河推論平台比繁星 AI 閘道器晚幾年發布？', rag: '兩個產品寫在不同段落，向量檢索可能只抓到其中一段。',
      steps: [
        { op: 'retrieve', s: '銀河推論平台', attr: '發布年份', q: '銀河推論平台哪一年發布？' },
        { op: 'retrieve', s: '繁星 AI 閘道器', attr: '發布年份', q: '繁星 AI 閘道器哪一年發布？' },
        { op: 'math', expr: '{1} - {2}', q: '相差幾年？' },
      ], final: a => `晚 ${a[3]} 年。銀河推論平台 ${a[1]} 年發布，繁星 AI 閘道器 ${a[2]} 年發布。` },
    { q: '領投星河科技的創投，創辦人是誰、總部在哪？', rag: '問題沒提到創投的名字，RAG 很難直接找到創辦人那句話。',
      steps: [
        { op: 'retrieve', s: '星河科技', rel: '領投 B 輪', dir: 'in', q: '誰領投了星河科技？' },
        { op: 'retrieve', s: '{1}', rel: '創辦', dir: 'in', q: '{1}的創辦人是誰？' },
        { op: 'retrieve', s: '{1}', attr: '總部', q: '{1}的總部在哪？' },
      ], final: a => `領投的是${a[1]}，創辦人是${a[2]}，總部在${a[3]}。` },
    { q: '流星邊緣模組比被它取代的產品便宜多少？是否便宜一半以上？', rag: '「被它取代的產品」要先查關係才知道是誰，再查兩個價格相減，最後還要判斷。',
      steps: [
        { op: 'retrieve', s: '流星邊緣模組', rel: '取代', dir: 'out', q: '流星邊緣模組取代了哪個產品？' },
        { op: 'retrieve', s: '{1}', attr: '價格', q: '{1}多少錢？' },
        { op: 'retrieve', s: '流星邊緣模組', attr: '價格', q: '流星邊緣模組多少錢？' },
        { op: 'math', expr: '{2} - {3}', q: '便宜多少美元？' },
        { op: 'deduce', test: a => +a[4] >= +num(a[2]) / 2, q: '{4} 是否達到 {2} 的一半？' },
      ], final: a => `便宜 ${a[4]} 美元，${a[5].startsWith('是') ? '超過' : '不到'}原價一半。它取代的是${a[1]}（${a[2]}），自己售價 ${a[3]}。` },
  ];

  const num = v => (String(v).replace(/,/g, '').match(/-?\d+(\.\d+)?/) || [v])[0];
  const fill = (t, a) => t.replace(/\{(\d+)\}/g, (_, i) => a[i] ?? `{${i}}`);
  // 只允許數字與四則運算，和 kag_solver.safe_eval 同樣的限制
  const calc = expr => { if (!/^[\d\s+\-*/().]+$/.test(expr)) throw new Error('不允許的算式'); return Function(`"use strict";return (${expr})`)(); };

  let cur = 0, pos = 0, answers = {}, lit = { n: new Set(), e: new Set() }, trace = [];

  function drawGraph() {
    const E = edges.map(([u, r, v], i) => {
      const a = nodes[u], b = nodes[v];
      return `<g class="eg${lit.e.has(i) ? ' on' : ''}"><line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/><text x="${(a.x + b.x) / 2}" y="${(a.y + b.y) / 2 - 4}" text-anchor="middle">${esc(r)}</text></g>`;
    }).join('');
    const N = Object.entries(nodes).map(([n, d]) =>
      `<g class="nd${lit.n.has(n) ? ' on' : ''}"><circle cx="${d.x}" cy="${d.y}" r="9"/><text x="${d.x}" y="${d.y + 24}" text-anchor="middle">${esc(n)}</text></g>`).join('');
    $('graph').innerHTML = E + N;
  }

  function facts(n) {
    const d = nodes[n];
    return [`${n}（${d.type}）`, ...Object.entries(d.attrs).map(([k, v]) => `${n} 的${k}：${v}`),
      ...edges.filter(e => e[0] === n || e[2] === n).map(e => `${e[0]} —${e[1]}→ ${e[2]}`)];
  }

  function exec(st, i) {
    const q = fill(st.q, answers);
    if (st.op === 'retrieve') {
      const s = fill(st.s, answers), node = nodes[s];
      lit.n.add(s);
      let ans;
      if (st.attr) ans = node.attrs[st.attr];
      else {
        const k = edges.findIndex(e => e[1] === st.rel && (st.dir === 'in' ? e[2] === s : e[0] === s));
        lit.e.add(k);
        ans = st.dir === 'in' ? edges[k][0] : edges[k][2];
        lit.n.add(ans);
      }
      const ev = node.chunks.slice(0, 2).map(c => chunkText[c]);
      return { q, ans, ev: node.chunks.slice(0, 2), detail: `連結實體：${s}\n圖譜事實：\n  ${facts(s).join('\n  ')}\n互索引帶出的原文：\n  ${ev.join('\n  ')}` };
    }
    if (st.op === 'math') {
      const filled = fill(st.expr, Object.fromEntries(Object.entries(answers).map(([k, v]) => [k, num(v)])));
      const v = calc(filled);
      return { q, ans: String(Number.isInteger(v) ? v : +v.toFixed(4)), detail: `從前面答案取出數字：${filled}\n安全計算器算出：${v}` };
    }
    const yes = st.test(answers);
    return { q, ans: yes ? '是' : '否', detail: `依據前面步驟的答案判斷：${yes ? '成立' : '不成立'}` };
  }

  function render() {
    const p = presets[cur];
    $('presets').querySelectorAll('button').forEach((b, i) => b.classList.toggle('on', i === cur));
    $('pipe').innerHTML = p.steps.map((s, i) => `<li class="${i < pos - 1 ? 'done' : ''}${i === pos - 1 ? ' now' : ''}">${i + 1} ${s.op}</li>`).join('') + `<li class="${pos > p.steps.length ? 'now' : ''}">生成</li>`;
    drawGraph();
    if (pos === 0) $('step').textContent = `問題：${p.q}\n\n拆成 ${p.steps.length} 個步驟：\n` + p.steps.map((s, i) => `${i + 1}. ${s.op}：${s.q}`).join('\n') + `\n\n為什麼 RAG 容易錯：${p.rag}`;
    else if (pos <= p.steps.length) { const t = trace[pos - 1]; $('step').textContent = `步驟 ${pos}（${p.steps[pos - 1].op}）${t.q}\n\n${t.detail}\n\n→ 答案：${t.ans}`; }
    else $('step').textContent = trace.map((t, i) => `步驟 ${i + 1}：${t.q} → ${t.ans}`).join('\n');
    $('ans').hidden = pos <= p.steps.length;
    if (pos > p.steps.length) { const ev = [...new Set(trace.flatMap(t => t.ev || []))]; $('ans').textContent = `答案：${p.final(answers)}\n\n證據段落：\n` + ev.map((c, i) => `[${i + 1}] ${chunkText[c]}`).join('\n'); }
    $('prev').disabled = pos === 0;
    $('next').disabled = $('all').disabled = pos > p.steps.length;
  }

  function goTo(n) {
    const p = presets[cur];
    pos = 0; answers = {}; lit = { n: new Set(), e: new Set() }; trace = [];
    while (pos < n) {
      if (pos < p.steps.length) { lit = { n: new Set(), e: new Set() }; const t = exec(p.steps[pos], pos); answers[pos + 1] = t.ans; trace.push(t); }
      else lit = { n: new Set(), e: new Set() };
      pos++;
    }
    render();
  }

  $('presets').innerHTML = presets.map((p, i) => `<button type="button" data-i="${i}">${esc(p.q)}</button>`).join('');
  $('presets').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; cur = +b.dataset.i; goTo(0); });
  $('next').addEventListener('click', () => goTo(pos + 1));
  $('prev').addEventListener('click', () => goTo(Math.max(0, pos - 1)));
  $('all').addEventListener('click', () => goTo(presets[cur].steps.length + 1));

  // 建構示範
  const build = [
    `依綱要抽取：LLM 只能抽「公司、人物、產品、部門、地點、事件」，每類有固定屬性。\n\n段落 0 抽出：\n  星河科技（公司）成立年份 2012、總部 台中\n  林志明（人物）出生年份 1978\n  林志明 —擔任執行長→ 星河科技\n段落 1 抽出：\n  星河科技公司（公司）員工數 850\n  北辰創投（公司）總部 新竹\n  北辰創投 —領投 B 輪→ 星河科技公司`,
    `知識對齊：嵌入 NIM 比對同類型實體的名稱。\n\n  「星河科技」vs「星河科技公司」同為公司，相似度 0.95 ≥ 0.9 → 合併成「星河科技」\n  「星河科技」vs「北辰創投」相似度 0.31 → 不合併\n\n合併後，員工數 850 和「北辰創投 —領投 B 輪→」都掛到同一個節點上，查星河科技時一次拿得到。`,
    `互索引：實體和段落互相記住對方。\n\n  實體 → 段落\n    星河科技 → 段落 0、1、2、3\n    林志明 → 段落 0\n    北辰創投 → 段落 1\n  段落 → 實體\n    段落 1 → 雲端事業部、陳美玲、北辰創投、周雅婷、星河科技\n\n查詢時從實體拿到精確屬性，再沿著索引帶出原文當證據。`,
  ];
  $('bsteps').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $('bsteps').querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
    $('bout').textContent = build[b.dataset.s];
  });
  $('bout').textContent = build[0];

  goTo(2);
}
