// 三個頁面共用的小工具：文字相似度、複製按鈕、測驗
{
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  // 中文以「字的二元組」當特徵，模擬嵌入向量的語意相似度（教學用的近似）
  const grams = s => {
    const t = s.toLowerCase().replace(/[\s，。、？！?,.：:（）()「」]/g, '');
    const m = new Map();
    for (let i = 0; i < t.length - 1; i++) { const g = t.slice(i, i + 2); m.set(g, (m.get(g) || 0) + 1); }
    for (const ch of t) m.set(ch, (m.get(ch) || 0) + 0.3);
    return m;
  };
  const cosine = (a, b) => {
    const A = grams(a), B = grams(b);
    let dot = 0, na = 0, nb = 0;
    for (const [k, v] of A) { na += v * v; if (B.has(k)) dot += v * B.get(k); }
    for (const v of B.values()) nb += v * v;
    return na && nb ? dot / Math.sqrt(na * nb) : 0;
  };

  // BM25：關鍵字比對，中文以字為單位（和 rag.py 的 preprocess_func=list 相同）
  const bm25 = (query, docs, k1 = 1.5, b = 0.75) => {
    const toks = s => [...s.toLowerCase().replace(/[\s，。、？！?,.：:（）()「」]/g, '')];
    const D = docs.map(toks), avg = D.reduce((s, d) => s + d.length, 0) / D.length;
    const df = new Map();
    D.forEach(d => new Set(d).forEach(t => df.set(t, (df.get(t) || 0) + 1)));
    const q = [...new Set(toks(query))];
    return D.map(d => q.reduce((s, t) => {
      const f = d.filter(x => x === t).length;
      if (!f) return s;
      const idf = Math.log(1 + (D.length - df.get(t) + 0.5) / (df.get(t) + 0.5));
      return s + idf * f * (k1 + 1) / (f + k1 * (1 - b + b * d.length / avg));
    }, 0));
  };

  const sleep = ms => new Promise(r => setTimeout(r, matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : ms));

  // 複製按鈕：<pre data-copy>
  document.querySelectorAll('pre[data-copy]').forEach(pre => {
    const b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.textContent = '複製';
    b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.querySelector('code').textContent); b.textContent = '已複製'; }
      catch { b.textContent = '請手動選取'; }
      setTimeout(() => b.textContent = '複製', 1500);
    });
    pre.prepend(b);
  });

  // 測驗：<div class="quiz" data-quiz='[{"q":"","a":["",""],"c":0,"why":""}]'>
  document.querySelectorAll('.quiz').forEach(box => {
    const qs = JSON.parse(box.dataset.quiz);
    box.innerHTML = qs.map((q, i) => `<div class="q"><h3>${i + 1}. ${esc(q.q)}</h3><div class="row">${
      q.a.map((a, j) => `<button type="button" data-i="${i}" data-j="${j}">${esc(a)}</button>`).join('')
    }</div><p class="why" hidden>${esc(q.why)}</p></div>`).join('');
    box.addEventListener('click', e => {
      const btn = e.target.closest('button[data-j]');
      if (!btn) return;
      const q = qs[btn.dataset.i], card = btn.closest('.q');
      card.querySelectorAll('button').forEach(x => x.classList.remove('ok', 'no'));
      btn.classList.add(+btn.dataset.j === q.c ? 'ok' : 'no');
      const why = card.querySelector('.why');
      why.hidden = false;
      why.textContent = (+btn.dataset.j === q.c ? '答對了。' : '再想想。') + q.why;
    });
  });

  window.T = { esc, cosine, bm25, sleep };
}
