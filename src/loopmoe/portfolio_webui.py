"""Self-contained HTML for the LoopMoE s10 portfolio web UI (no CDN, offline)."""

PORTFOLIO_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoopMoE s10 — Neuro-Symbolic Agent System</title>
<style>
  :root {
    --bg:#0b1017; --panel:#111823; --panel2:#17212e; --line:#253244;
    --text:#e7eef7; --muted:#8ea0b5; --accent:#5aa9ff; --accent2:#7ee787;
    --good:#3fb950; --warn:#e3b341; --bad:#f85149; --violet:#bc8cff;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:radial-gradient(1200px 500px at 20% -10%, #16263a 0%, var(--bg) 60%);
         color:var(--text); font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { padding:26px 30px 18px; border-bottom:1px solid var(--line);
           background:linear-gradient(180deg, rgba(20,30,44,.9), rgba(11,16,23,.4)); }
  .brand { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
  h1 { margin:0; font-size:25px; letter-spacing:.2px; }
  h1 span { color:var(--accent); }
  .tag { font-size:11.5px; text-transform:uppercase; letter-spacing:1px; color:var(--accent2);
         border:1px solid #2d5a3a; background:#12241a; padding:2px 8px; border-radius:999px; }
  .sub { color:var(--muted); margin-top:5px; font-size:13.5px; max-width:980px; }
  .badges { margin-top:14px; display:flex; flex-wrap:wrap; gap:8px; }
  .badge { background:var(--panel2); border:1px solid var(--line); color:var(--muted);
           border-radius:999px; padding:4px 11px; font-size:12.5px; }
  .badge b { color:var(--text); font-weight:600; }
  main { max-width:1240px; margin:0 auto; padding:22px 20px 70px; display:grid;
         grid-template-columns:minmax(0,1fr) 390px; gap:18px; }
  @media (max-width: 980px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; }
  .card + .card { margin-top:16px; }
  .card h2 { margin:0 0 10px; font-size:12px; text-transform:uppercase; letter-spacing:1px; color:var(--muted); }
  .chat { min-height:430px; display:flex; flex-direction:column; gap:12px; overflow-y:auto;
          max-height:62vh; padding-right:4px; }
  .msg { max-width:92%; }
  .msg.user { align-self:flex-end; }
  .bubble { border-radius:13px; padding:10px 13px; white-space:pre-wrap; word-break:break-word; }
  .msg.user .bubble { background:#1c3554; border:1px solid #2b4d78; }
  .msg.bot .bubble { background:var(--panel2); border:1px solid var(--line); }
  .answer-big { font-size:20px; font-weight:700; color:var(--accent2); margin-bottom:6px; word-break:break-word; }
  .meta { color:var(--muted); font-size:12px; margin-top:7px; display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
  .pill { display:inline-block; border-radius:999px; padding:1px 8px; font-size:11.5px;
          border:1px solid var(--line); background:#101722; color:var(--muted); }
  .pill.core { border-color:#264f7a; color:var(--accent); }
  .pill.lora { border-color:#5a3f7a; color:var(--violet); }
  .pill.tool { border-color:#2f6f3f; color:var(--good); }
  .pill.solver { border-color:#6b5520; color:var(--warn); }
  details.trace { margin-top:8px; }
  details.trace summary { cursor:pointer; color:var(--muted); font-size:12px; }
  .tool { border-left:2px solid var(--line); padding:5px 9px; margin:6px 0; background:#0f1621;
          border-radius:0 8px 8px 0; font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace; white-space:pre-wrap; }
  .composer { margin-top:12px; }
  textarea { width:100%; min-height:78px; resize:vertical; background:var(--panel2); color:var(--text);
             border:1px solid var(--line); border-radius:10px; padding:11px 12px; font:inherit; }
  textarea:focus { outline:none; border-color:var(--accent); }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:9px; }
  button.go { background:var(--accent); color:#06121f; border:0; border-radius:9px; padding:9px 18px;
              font-weight:700; font-size:14.5px; cursor:pointer; }
  button.go:disabled { opacity:.5; cursor:wait; }
  #status { font-size:12.5px; color:var(--muted); }
  .examples { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }
  .example { background:var(--panel2); border:1px solid var(--line); color:var(--text);
             border-radius:999px; padding:5px 11px; font-size:12px; cursor:pointer; }
  .example:hover { border-color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  td { padding:5px 4px; border-bottom:1px solid #1b2635; vertical-align:top; }
  td.r { text-align:right; white-space:nowrap; color:var(--accent2); font-weight:600; }
  td.mut { color:var(--muted); }
  .note { color:var(--muted); font-size:12px; margin-top:8px; }
  .kv { display:grid; grid-template-columns:118px 1fr; gap:4px 8px; font-size:12.5px; }
  .kv div:nth-child(odd) { color:var(--muted); }
  code { background:#0f1621; border:1px solid var(--line); border-radius:5px; padding:1px 5px; font-size:12px; }
  .err { color:var(--bad); }
  a { color:var(--accent); text-decoration:none; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Loop<span>MoE</span> s10</h1>
    <span class="tag">Neuro-Symbolic Agent System</span>
    <span class="tag" style="color:var(--accent);border-color:#264f7a;background:#0f1d2e">144.7M · from scratch</span>
  </div>
  <div class="sub">A from-scratch looped Mixture-of-Experts (2 blocks × 3 loops, 20 experts) behind a rule-based Dispatcher:
    core reasoning model, tool specialist with gated passkey adapter, switchable LoRA adapters (calc_logic, run_py_multihop),
    deterministic symbolic solvers, 22.4M-document offline knowledge base + TinyBERT reranker, sandboxed Python execution and FSM-guided decoding.</div>
  <div class="badges" id="badges"><span class="badge">loading status…</span></div>
</header>
<main>
  <section>
    <div class="card">
      <h2>Chat with the Dispatcher</h2>
      <div class="chat" id="chat">
        <div class="msg bot"><div class="bubble">
          <div class="answer-big">Ready.</div>
          Ask a math/logic question, a knights puzzle, a Wikipedia/code/science/books question, or a symbolic expression.
          Every request is routed to the best component automatically.
        </div></div>
      </div>
      <div class="composer">
        <textarea id="prompt" placeholder="Ask anything… (Ctrl+Enter to send)"></textarea>
        <div class="examples" id="examples"></div>
        <div class="row">
          <button class="go" id="send">Send</button>
          <label style="color:var(--muted);font-size:12.5px">Max tokens
            <input id="maxNew" type="number" value="256" min="16" max="1024" style="width:72px;background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:5px 7px">
          </label>
          <span id="status"></span>
        </div>
      </div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>System status</h2>
      <div class="kv" id="sysinfo"><div>status</div><div>loading…</div></div>
    </div>
    <div class="card">
      <h2>Benchmarks (measured, honest)</h2>
      <table id="bench"></table>
      <div class="note">BBH is solved by deterministic symbolic solvers in the tool layer (0 VRAM, exact); the 144M model handles the rest.
        GSM8K/MBPP remain the known limits of the 144M model — see README for the full evaluation log.</div>
    </div>
    <div class="card">
      <h2>Winning components</h2>
      <table>
        <tr><td><b>Core</b></td><td class="mut">s10_ntk_contpretrain_500m_sft2 — official 93.9% (338/360), 390M-token continued pretraining + SFT replay, no LoRA</td></tr>
        <tr><td><b>Tool model</b></td><td class="mut">s10_ntk_500m_tools_la_lora_v3 — new base + search-tools SFT + gated passkey (32/36 standalone, 9/9 dispatcher) + calc_logic (43/45) + run_py_multihop (30/30)</td></tr>
        <tr><td><b>Solvers</b></td><td class="mut">boolean / arithmetic / ordering / counting — exact, 0 VRAM</td></tr>
        <tr><td><b>Knowledge</b></td><td class="mut">wiki, code, science, books, general_qa — 22,393,495 docs, 49.69 GB + TinyBERT reranker</td></tr>
        <tr><td><b>Tools</b></td><td class="mut">CALC, RUN_PY, NOTE, 5 search_*, WRITE_FILE, READ_SYMBOL, REPO_MAP, RUN_TESTS, word_count, unit_convert, date, lookup</td></tr>
      </table>
      <div class="note">Discarded adapters (no gain on held-out tasks): math2, mathcot, code2, code3, tdd_code, architect, gsm8k, mbpp_code.</div>
    </div>
  </aside>
</main>
<script>
const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  ["Math (core)", "What is 17 + 4 × 5?"],
  ["Mod (calc_logic)", "What is the remainder when 41 is divided by 2?"],
  ["Bool (calc_logic)", "Evaluate the Boolean expression ~A & B when A = 1, B = 0."],
  ["Truth table (ToT)", "Make a truth table for F = A ^ B with variables A, B."],
  ["BBH boolean (solver)", "False and not True and True and False is"],
  ["BBH arith (solver)", "((5 * 6 + -6 - 8) * (-5 - 6 - 5 - -4)) ="],
  ["Counting (solver)", "I have a flute, a piano, a trombone, four stoves, a violin, an accordion, a clarinet, a drum, two lamps, and a trumpet. How many musical instruments do I have?"],
  ["Knights (run_py)", "On an island, knights always tell the truth and knaves always lie. Alice says: \"Bob is a knave.\" Bob says: \"Alice and Bob are the same type.\" Who is a knight and who is a knave?"],
  ["Multi-hop (run_py)", "Compute the sum of squares from 1 to 12."],
  ["Search (wiki + rerank)", "Search Wikipedia for black holes."]
];
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
async function loadStatus() {
  try {
    const r = await fetch('/api/status'); const j = await r.json();
    const b = $('badges'); b.innerHTML = '';
    const items = [
      ['params', (j.params_total/1e6).toFixed(1) + 'M total / ' + (j.params_active/1e6).toFixed(1) + 'M active'],
      ['official', j.benchmarks.dispatcher_official],
      ['BBH', j.benchmarks.bbh],
      ['VRAM', j.vram_mb ? (j.vram_mb/1024).toFixed(2) + ' GB' : j.device],
      ['knowledge', (j.knowledge_docs/1e6).toFixed(1) + 'M docs'],
      ['device', j.device]
    ];
    for (const [k,v] of items) { const s = document.createElement('span'); s.className='badge'; s.innerHTML = k + ': <b>' + escapeHtml(v) + '</b>'; b.appendChild(s); }
    const kv = $('sysinfo'); kv.innerHTML = '';
    const rows = [
      ['device', j.device], ['params', (j.params_total/1e6).toFixed(1) + 'M total / ~' + (j.params_active/1e6).toFixed(1) + 'M active/token'],
      ['architecture', '2 blocks × 3 loops · 20 experts top-2 + shared · d=512'],
      ['context', 'dynamic NTK α=8 · 8k–16k · gated passkey adapter'],
      ['adapters', (j.adapters||[]).join(', ') || '—'], ['VRAM (reserved)', j.vram_mb ? (j.vram_mb/1024).toFixed(2) + ' GB' : '—'],
      ['uptime', j.uptime_s + 's'], ['requests', j.requests]
    ];
    for (const [k,v] of rows) { kv.innerHTML += '<div>' + escapeHtml(k) + '</div><div>' + escapeHtml(String(v)) + '</div>'; }
    const tb = $('bench'); tb.innerHTML = '';
    for (const [k,v] of Object.entries(j.benchmarks)) { tb.innerHTML += '<tr><td class="mut">' + escapeHtml(k.replace(/_/g,' ')) + '</td><td class="r">' + escapeHtml(String(v)) + '</td></tr>'; }
  } catch(e) { $('badges').innerHTML = '<span class="badge err">server unreachable</span>'; }
}
function addMsg(role, html) {
  const d = document.createElement('div'); d.className = 'msg ' + role;
  d.innerHTML = '<div class="bubble">' + html + '</div>';
  $('chat').appendChild(d); $('chat').scrollTop = $('chat').scrollHeight; return d;
}
function pillClass(route) {
  if (route.mode === 'solver') return 'solver';
  if (route.lora) return 'lora';
  if (route.model_key === 'core') return 'core';
  return 'tool';
}
function routeHtml(j) {
  const r = j.route || {};
  let h = '<div class="meta">';
  h += '<span class="pill ' + pillClass(r) + '">' + escapeHtml(r.model_key || '?') + '</span>';
  if (r.lora) h += '<span class="pill lora">' + escapeHtml(r.lora) + '</span>';
  h += '<span class="pill">' + escapeHtml(r.mode || '') + '</span>';
  h += '<span class="pill">' + escapeHtml(r.reason || '') + '</span>';
  h += '<span>' + (j.elapsed_s != null ? j.elapsed_s + 's' : '') + '</span>';
  h += '</div>';
  return h;
}
async function ask() {
  const text = $('prompt').value.trim(); if (!text) return;
  addMsg('user', escapeHtml(text));
  $('prompt').value = ''; $('send').disabled = true; $('status').textContent = 'thinking…';
  const t0 = performance.now();
  try {
    const r = await fetch('/api/chat', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({message:text, max_new_tokens: parseInt($('maxNew').value || '256')})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
    const dt = ((performance.now() - t0)/1000).toFixed(2);
    $('status').textContent = dt + 's';
    let h = '<div class="answer-big">' + escapeHtml(j.answer || '(no answer)') + '</div>';
    h += routeHtml(j);
    if (j.text && j.text.trim() && j.text.trim() !== String(j.answer || '').trim()) {
      h += '<details class="trace"><summary>raw model output</summary><div class="tool">' + escapeHtml(j.text.slice(0, 1200)) + '</div></details>';
    }
    const tcs = j.tool_calls || [];
    if (tcs.length) {
      let th = '';
      for (const tc of tcs) {
        th += '<div class="tool">TOOL: ' + escapeHtml(tc.tool) + '(' + escapeHtml(String(tc.arg || '').slice(0, 400)) + ')\nOBSERVATION: ' + escapeHtml(String(tc.observation || '').slice(0, 500)) + '</div>';
      }
      h += '<details class="trace" open><summary>' + tcs.length + ' tool call' + (tcs.length>1?'s':'') + '</summary>' + th + '</details>';
    }
    if (j.vote) h += '<div class="meta">ToT vote: ' + escapeHtml(j.vote.winner || '') + ' (' + escapeHtml(j.vote.votes) + '/' + escapeHtml(j.vote.k || '?') + ')</div>';
    addMsg('bot', h);
    loadStatus();
  } catch(e) {
    $('status').textContent = 'error';
    addMsg('bot', '<span class="err">' + escapeHtml(e.message || String(e)) + '</span>');
  } finally { $('send').disabled = false; }
}
$('examples').innerHTML = EXAMPLES.map((e,i) => '<button class="example" data-i="' + i + '" title="' + escapeHtml(e[0]) + '">' + escapeHtml(e[0]) + '</button>').join('');
$('examples').addEventListener('click', (ev) => {
  const i = ev.target.getAttribute('data-i'); if (i === null) return;
  $('prompt').value = EXAMPLES[parseInt(i)][1]; ask();
});
$('send').addEventListener('click', ask);
$('prompt').addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') ask(); });
loadStatus();
</script>
</body>
</html>
"""
