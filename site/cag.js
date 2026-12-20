{
  const { esc, cosine, sleep } = window.T;
  const $ = id => document.getElementById(id);

  // 知識庫：取自 cag/data（虛構公司），token 數是示意的完整手冊規模
  const docs0 = [
    { n: '出勤', tok: 9000, t: '上班時間為週一至週五 9:00 至 18:00，可彈性上班，最晚 10:00 到班。每月遲到超過三次需與主管面談。' },
    { n: '請假', tok: 14000, t: '特休需在三個工作天前於人資系統申請；臨時事故可事後兩天內補請。連續病假三天以上須附醫師證明。' },
    { n: '遠端工作', tok: 8000, t: '每週最多可遠端工作兩天，需在前一天下班前告知主管。試用期（到職三個月內）不適用遠端工作。' },
    { n: '帳號密碼', tok: 7000, t: '忘記密碼到 sso.example.com 點「忘記密碼」，用公司手機收驗證碼重設。三次失敗會鎖定 30 分鐘。' },
    { n: 'VPN', tok: 7000, t: 'VPN 連不上先確認 GlobalConnect 版本在 6.2 以上再重新登入，仍無法連線請開 IT 工單，分類選「網路」。' },
    { n: '筆電', tok: 8000, t: '新進同仁到職當天配發筆電。舊筆電使用滿三年可申請更換，主管核准後約五個工作天到貨。' },
    { n: '軟體安裝', tok: 7000, t: '白名單內的軟體可從「軟體中心」自行安裝；白名單外需開工單由資安組審核，約三個工作天。' },
  ];
  const extraDoc = { n: '新增：差旅', tok: 6000, t: '國內出差需在三天前申請，住宿上限每晚 3,000 元，憑發票實報實銷。' };

  const presets = [
    { q: '特休要提前幾天申請？', a: '特休需在三個工作天前於人資系統申請，臨時事故可在事後兩天內補請 [文件 2]。' },
    { q: '特休假要提前幾天請？', a: '特休需在三個工作天前於人資系統申請，臨時事故可在事後兩天內補請 [文件 2]。' },
    { q: '試用期可以遠端工作嗎？', a: '不行。到職三個月內的試用期不適用遠端工作 [文件 3]。' },
    { q: 'VPN 連不上怎麼辦？', a: '先確認 GlobalConnect 用戶端版本在 6.2 以上並重新登入；仍無法連線請開 IT 工單，分類選「網路」[文件 5]。' },
    { q: '筆電用了四年可以換嗎？', a: '可以。舊筆電使用滿三年就能申請更換，主管核准後約五個工作天到貨 [文件 6]。' },
  ];

  const PREFILL = 12000, BASE = 0.25, Q_TOK = 40, AC_THRESHOLD = 0.6; // 每秒 tokens、固定延遲、問題長度、答案快取門檻
  let docs = docs0.slice(), kvWarm = false, kvOn = true, acOn = true, cache = [], log = [], busy = false;

  const total = () => docs.reduce((s, d) => s + d.tok, 0);

  function drawCtx(qPart) {
    const K = total(), W = 128000;
    $('cK').style.width = (K / W * 100) + '%';
    $('cK').classList.toggle('hot', kvWarm);
    $('cK').textContent = `知識前綴 ${Math.round(K / 1000)}K${kvWarm ? '（已快取）' : ''}`;
    $('cQ').style.width = qPart ? '6%' : '0';
    $('cQ').textContent = qPart ? '問題' : '';
    $('ctxNote').textContent = `${docs.length} 份文件：${docs.map(d => d.n).join('、')}。剩餘 ${Math.round((W - K) / 1000)}K 給對話與回答。`;
  }

  function drawLog() {
    const mx = Math.max(6, ...log.map(r => r.s));
    $('lat').innerHTML = log.length ? log.map(r =>
      `<div class="r ${r.kind}"><div>${esc(r.q)}</div><span style="width:${Math.max(2, r.s / mx * 100)}%"></span><em>${r.s.toFixed(2)} 秒</em></div>`
    ).join('') : '<p class="note">還沒有提問。</p>';
  }

  $('presets').innerHTML = presets.map((p, i) => `<button type="button" data-i="${i}">${esc(p.q)}</button>`).join('');
  $('presets').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $('q').value = presets[b.dataset.i].q; ask();
  });
  const toggle = (id, get, set) => $(id).addEventListener('click', () => { set(!get()); $(id).setAttribute('aria-pressed', get()); });
  toggle('kv', () => kvOn, v => { kvOn = v; if (!v) { kvWarm = false; drawCtx(false); } });
  toggle('ac', () => acOn, v => acOn = v);
  $('edit').addEventListener('click', () => {
    docs = docs.includes(extraDoc) ? docs0.slice() : [...docs0, extraDoc];
    kvWarm = false; cache = [];
    $('edit').textContent = docs.includes(extraDoc) ? '還原知識庫' : '修改知識庫';
    $('ans').textContent = '知識庫內容變了：前綴不同，KV cache 失效；答案快取也已清空。';
    drawCtx(false);
  });
  $('reset').addEventListener('click', () => { log = []; cache = []; kvWarm = false; drawCtx(false); drawLog(); });
  $('ask').addEventListener('click', ask);
  $('q').addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });

  function answerFor(q) {
    const p = presets.find(x => x.q === q);
    if (p && p.a) return p.a;
    if (/差旅|出差|住宿/.test(q) && docs.includes(extraDoc)) return `國內出差需在三天前申請，住宿上限每晚 3,000 元，憑發票實報實銷 [文件 ${docs.length}]。`;
    const best = docs.map((d, i) => [cosine(q, d.n + d.t), i]).sort((a, b) => b[0] - a[0])[0];
    if (best[0] < 0.12) return '資料中沒有相關資訊。';
    return `（示範模式：這裡沒有連真的 LLM。整份知識都在上下文裡，模型會從最相關的段落回答。）\n${docs[best[1]].t} [文件 ${best[1] + 1}]`;
  }

  async function ask() {
    if (busy) return;
    busy = true; $('ask').disabled = true;
    const q = $('q').value.trim() || '特休要提前幾天申請？';
    drawCtx(true);

    if (acOn && cache.length) {
      const [sim, hit] = cache.map(c => [cosine(q, c.q), c]).sort((a, b) => b[0] - a[0])[0];
      if (sim >= AC_THRESHOLD) {
        $('ans').textContent = `答案快取命中（相似度 ${sim.toFixed(2)} ≥ ${AC_THRESHOLD}，原問題「${hit.q}」），沒有呼叫 LLM：\n\n${hit.a}`;
        log.push({ q, s: 0.08, kind: 'ac' }); drawLog();
        busy = false; $('ask').disabled = false; return;
      }
    }

    const reuse = kvOn && kvWarm;
    const secs = BASE + (reuse ? Q_TOK : total() + Q_TOK) / PREFILL;
    $('ans').textContent = reuse ? '知識前綴的 KV cache 命中，只計算問題部分…' : `計算整段知識前綴（約 ${Math.round(total() / 1000)}K tokens）…`;
    await sleep(Math.min(secs * 300, 1500));
    if (kvOn) kvWarm = true;
    drawCtx(true);
    const a = answerFor(q);
    $('ans').textContent = `${reuse ? 'KV cache 命中' : '重算整段前綴'}，首字延遲約 ${secs.toFixed(2)} 秒。\n\n${a}`;
    log.push({ q, s: secs, kind: reuse ? 'hit' : '' });
    if (acOn && !a.startsWith('（示範')) cache.push({ q, a });
    drawLog();
    busy = false; $('ask').disabled = false;
  }

  drawCtx(false); drawLog();
}
