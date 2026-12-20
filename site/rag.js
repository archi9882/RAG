{
  const { esc, cosine, bm25, sleep } = window.T;

  // 知識庫：前 6 段取自 data/sample.txt，後 4 段為補充說明
  const chunks = [
    'NVIDIA NIM 是一組預先打包好的推論微服務，以容器形式提供，內建最佳化的推論引擎，並提供與 OpenAI 相容的 API。',
    'NIM 可以部署在雲端、資料中心或工作站上，只要有 NVIDIA GPU 即可執行。開發者也可以先透過 build.nvidia.com 上的託管 API 免費試用。',
    '檢索增強生成（RAG）先從知識庫檢索相關文件，再把文件放進提示詞讓 LLM 回答，藉此降低幻覺並引用最新資料。',
    'NeMo Retriever 是 NVIDIA 提供的檢索相關微服務，包含文字嵌入（embedding）與重排序（reranking）模型。',
    '混合檢索結合關鍵字檢索（BM25）與向量檢索，兼顧精確詞彙比對與語意相似度。',
    '假想性文件嵌入（HyDE）先讓 LLM 針對問題寫出一段假想答案，再用這段答案的向量去檢索，常能改善短問題的召回率。',
    'FAISS 是 Meta 開源的向量相似度搜尋函式庫，本專案用它在本機儲存段落向量。',
    '重排序模型會同時讀問題與段落，逐段給出相關分數，比向量相似度更準，但速度較慢，所以只用在少量候選上。',
    'RRF（Reciprocal Rank Fusion）把多份排名合併：每段的分數是各排名中 1/(60+名次) 的總和。',
    '用 NIM 打造 RAG 時，LLM、嵌入、重排序三個微服務都可以用雲端 API，也可以改成本機 Docker 容器。',
  ];

  const presets = [
    { q: '什麼是混合檢索？', hyde: '混合檢索是把關鍵字搜尋和語意向量搜尋結合起來的檢索方法，兩種結果合併排序，能同時抓到精確詞彙與意思相近的內容。',
      a: [['混合檢索結合 BM25 關鍵字檢索與向量檢索，兼顧精確詞彙比對與語意相似度', 4], ['兩份排名通常用 RRF 合併，每段分數是 1/(60+名次) 的總和', 8]] },
    { q: 'HyDE 有什麼好處？', hyde: 'HyDE 讓模型先寫出假設的答案文件，再用這份文件做向量檢索，因為假答案和真文件的寫法接近，短問題也能找到相關內容。',
      a: [['HyDE 先讓 LLM 寫一段假想答案，再用答案的向量檢索，常能改善短問題的召回率', 5]] },
    { q: 'NIM 跟 RAG 有什麼關係？', hyde: '在 RAG 系統中，NIM 微服務負責 LLM 生成、文字嵌入和重排序，讓檢索增強生成可以部署在雲端或本機 GPU 上。',
      a: [['RAG 先檢索文件再交給 LLM 回答，以降低幻覺', 2], ['用 NIM 打造 RAG 時，LLM、嵌入、重排序三個微服務都可走雲端 API 或本機 Docker', 9], ['NIM 本身是提供 OpenAI 相容 API 的推論微服務', 0]] },
    { q: '沒有 GPU 能用 NIM 嗎？', hyde: '沒有 GPU 時可以使用 NVIDIA 託管的雲端 API 來呼叫 NIM 模型，不需要在本機部署容器。',
      a: [['可以。build.nvidia.com 提供託管 API 可免費試用，自己部署 NIM 才需要 NVIDIA GPU', 1]] },
  ];

  const $ = id => document.getElementById(id);
  let mode = 'vector', rerank = false, busy = false;

  $('presets').innerHTML = presets.map((p, i) => `<button type="button" data-i="${i}">${esc(p.q)}</button>`).join('');
  $('presets').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $('q').value = presets[b.dataset.i].q; run();
  });
  $('modes').addEventListener('click', e => {
    const b = e.target.closest('button[data-m]'); if (!b) return;
    mode = b.dataset.m;
    $('modes').querySelectorAll('[data-m]').forEach(x => x.classList.toggle('on', x === b));
    $('p2').textContent = mode === 'hyde' ? '寫假想答案' : '向量化';
    run();
  });
  $('rr').addEventListener('click', () => { rerank = !rerank; $('rr').setAttribute('aria-pressed', rerank); run(); });
  $('run').addEventListener('click', run);
  $('q').addEventListener('keydown', e => { if (e.key === 'Enter') run(); });

  const rankOf = scores => { const order = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]); const r = []; order.forEach((i, k) => r[i] = k); return r; };

  function score(q) {
    const preset = presets.find(p => p.q === q.trim());
    const hydeText = preset ? preset.hyde : `${q.replace(/[？?]$/, '')}是一個與 NVIDIA 微服務和檢索增強生成相關的概念，通常用於讓模型根據資料回答。`;
    const probe = mode === 'hyde' ? hydeText : q;
    const vec = chunks.map(c => cosine(probe, c));
    let s = vec;
    if (mode === 'hybrid') {
      const kw = bm25(q, chunks), rv = rankOf(vec), rk = rankOf(kw);
      s = chunks.map((_, i) => 1 / (61 + rv[i]) + 1 / (61 + rk[i]));
    }
    let picked = rankOf(s).map((r, i) => [r, i]).filter(([r]) => r < 4).map(([, i]) => i);
    let shown = s;
    if (rerank) { // 模擬重排序：同時看語意與關鍵字，比單一分數穩
      const kw = bm25(q, chunks), mx = Math.max(...kw) || 1;
      shown = chunks.map((c, i) => 0.6 * cosine(q, c) + 0.4 * kw[i] / mx);
      picked = rankOf(shown).map((r, i) => [r, i]).filter(([r]) => r < 4).map(([, i]) => i);
    }
    picked.sort((a, b) => shown[b] - shown[a]);
    return { shown, picked, hydeText, preset };
  }

  // 答案的每個重點都綁著它出處的段落；段落沒被選中，LLM 就答不出這一點
  function answerFor(preset, picked) {
    const have = preset.a.filter(([, id]) => picked.includes(id));
    const miss = preset.a.length - have.length;
    let t = have.length ? have.map(([txt, id]) => `${txt} [${picked.indexOf(id) + 1}]。`).join('') : '資料中沒有相關資訊。';
    if (miss) t += `\n\n注意：有 ${miss} 個重點所在的段落沒被選進前 4 段，所以答案少了這部分。換個檢索方式或開重排序試試。`;
    return t + '\n\n參考資料：\n' + picked.map((i, k) => `[${k + 1}] ${chunks[i].slice(0, 32)}…`).join('\n');
  }

  async function run() {
    if (busy) return;
    busy = true; $('run').disabled = true;
    const q = $('q').value.trim() || '什麼是混合檢索？';
    const { shown, picked, hydeText, preset } = score(q);
    const li = [...$('pipe').children];
    const mark = n => li.forEach((x, i) => { x.classList.toggle('now', i === n); x.classList.toggle('done', i < n); });
    mark(0); await sleep(250);
    mark(1);
    $('hyde').hidden = mode !== 'hyde';
    if (mode === 'hyde') $('hyde').textContent = '假想答案：' + hydeText;
    await sleep(350);
    mark(2);
    const mx = Math.max(...shown) || 1;
    const order = shown.map((s, i) => i).sort((a, b) => shown[b] - shown[a]);
    $('bars').innerHTML = order.map(i => `<div class="bar" data-i="${i}"><div class="t">${esc(chunks[i])}<i style="width:${(shown[i] / mx * 100).toFixed(0)}%"></i></div><div class="n">${shown[i].toFixed(3)}</div></div>`).join('');
    await sleep(350);
    mark(3);
    if (rerank) await sleep(350);
    $('bars').querySelectorAll('.bar').forEach(b => b.classList.toggle('pick', picked.includes(+b.dataset.i)));
    mark(4);
    const ctx = picked.map((i, k) => `[${k + 1}] ${chunks[i]}`).join('\n\n');
    $('ptext').textContent = `系統：你是嚴謹的助理。只能根據<context>中的資料回答，並在句尾標註引用編號。資料不足時直接說「資料中沒有相關資訊」。\n\n<context>\n${ctx}\n</context>\n\n問題：${q}`;
    await sleep(300);
    mark(5);
    $('ans').textContent = preset
      ? answerFor(preset, picked)
      : `（示範模式：這裡沒有連真的 LLM。真正執行時，LLM NIM 會只根據下面 4 段回答，找不到就說資料中沒有。）\n\n` + picked.map((i, k) => `[${k + 1}] ${chunks[i]}`).join('\n');
    li.forEach(x => { x.classList.remove('now'); x.classList.add('done'); });
    busy = false; $('run').disabled = false;
  }

  run();
}
