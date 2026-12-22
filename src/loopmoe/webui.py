"""Single-file mini web playground served by ``scripts/serve.py``."""

PLAYGROUND_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LoopMoE Playground</title>
<style>
  :root { --bg:#0e1117; --panel:#161b22; --panel2:#1c2430; --line:#2b3644;
          --text:#e6edf3; --muted:#8b98a9; --accent:#58a6ff; --good:#3fb950; --warn:#d29922; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:15px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
  header { padding:20px 28px 14px; border-bottom:1px solid var(--line);
           background:linear-gradient(180deg,#141a22,#0e1117); }
  header h1 { margin:0 0 4px; font-size:22px; letter-spacing:.2px; }
  header h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:13px; }
  .badges { margin-top:10px; display:flex; flex-wrap:wrap; gap:8px; }
  .badge { background:var(--panel2); border:1px solid var(--line); color:var(--muted);
           border-radius:999px; padding:3px 10px; font-size:12px; }
  .badge b { color:var(--text); font-weight:600; }
  main { max-width:1000px; margin:0 auto; padding:22px 20px 60px; display:grid;
         grid-template-columns:1fr 360px; gap:18px; }
  @media (max-width: 860px) { main { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 10px; font-size:13px; text-transform:uppercase; letter-spacing:.8px; color:var(--muted); }
  textarea { width:100%; min-height:92px; resize:vertical; background:var(--panel2); color:var(--text);
             border:1px solid var(--line); border-radius:10px; padding:11px 12px; font:inherit; }
  textarea:focus { outline:none; border-color:var(--accent); }
  .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-top:10px; }
  select, input[type=number] { background:var(--panel2); color:var(--text); border:1px solid var(--line);
             border-radius:8px; padding:7px 9px; font:inherit; }
  input[type=number] { width:76px; }
  button.go { background:var(--accent); color:#06121f; border:0; border-radius:9px; padding:9px 18px;
              font-weight:700; font-size:15px; cursor:pointer; }
  button.go:disabled { opacity:.5; cursor:wait; }
  button.ghost { background:transparent; color:var(--muted); border:1px solid var(--line);
                 border-radius:8px; padding:5px 10px; cursor:pointer; font-size:12px; }
  button.ghost:hover { color:var(--text); border-color:var(--accent); }
  .examples { display:flex; flex-wrap:wrap; gap:7px; margin-top:10px; }
  .example { background:var(--panel2); border:1px solid var(--line); color:var(--text);
             border-radius:999px; padding:5px 11px; font-size:12.5px; cursor:pointer; }
  .example:hover { border-color:var(--accent); }
  .answer { margin-top:16px; min-height:52px; font-size:17px; }
  .answer .big { font-size:26px; font-weight:700; color:var(--good); word-break:break-word; }
  .answer pre { white-space:pre-wrap; word-break:break-word; background:var(--panel2);
                border:1px solid var(--line); border-radius:10px; padding:12px; margin:8px 0 0;
                font:13.5px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; max-height:320px; overflow:auto; }
  .meta { color:var(--muted); font-size:12.5px; margin-top:6px; }
  .pill { display:inline-block; border-radius:999px; padding:1px 8px; font-size:12px; margin-right:5px;
          border:1px solid var(--line); background:var(--panel2); margin-top:6px; }
  .pill.tool { border-color:#2f6f3f; color:var(--good); }
  .pill.warn { border-color:#6b5520; color:var(--warn); }
  .pill.blue { border-color:#264f7a; color:var(--accent); }
  .step { border-left:2px solid var(--line); padding:6px 10px; margin:8px 0; background:#121821; border-radius:0 8px 8px 0; }
  .step .k { font-size:11px; text-transform:uppercase; letter-spacing:.6px; color:var(--muted); }
  .step pre { margin:4px 0 0; white-space:pre-wrap; word-break:break-word; font:12.5px/1.45 ui-monospace,Consolas,monospace; }
  .cand { border:1px solid var(--line); border-radius:8px; padding:8px; margin:7px 0; background:#121821; }
  .cand.win { border-color:var(--good); }
  .cand .score { font-size:11.5px; color:var(--muted); }
  .cand pre { margin:4px 0 0; white-space:pre-wrap; word-break:break-word; font:12.5px/1.45 ui-monospace,Consolas,monospace; max-height:120px; overflow:auto; }
  .toolbox { display:flex; flex-direction:column; gap:5px; font-size:12.5px; color:var(--muted); }
  .toolbox code { color:var(--text); background:var(--panel2); padding:2px 5px; border-radius:5px; }
  #status { font-size:12.5px; color:var(--muted); margin-left:8px; }
  .err { color:#f85149; }
</style>
</head>
<body>
<header>
  <h1>Loop<span>MoE</span> Playground</h1>
  <div class="sub">From-scratch looped Mixture-of-Experts language model &mdash; agent loop with tools, FSM-guided decoding and self-consistency voting.</div>
  <div class="badges" id="badges"><span class="badge">loading model info&hellip;</span></div>
</header>
<main>
  <section>
    <div class="card">
      <h2>Ask the model</h2>
      <textarea id="prompt" placeholder="e.g. Compute (17 + 25) * 4 and give the final number.">Compute (17 + 25) * 4.</textarea>
      <div class="examples" id="examples"></div>
      <div class="row">
        <label>Mode
          <select id="mode">
            <option value="agent">Agent + tools + guided</option>
            <option value="greedy">Greedy (no tools)</option>
            <option value="majority">Agent + majority vote (k=3)</option>
            <option value="bestof">Agent + best-of-N verifier (N=3)</option>
          </select>
        </label>
        <label>Max tokens <input type="number" id="maxNew" value="200" min="16" max="700"></label>
        <button class="go" id="send">Run</button>
        <span id="status"></span>
      </div>
      <div class="answer" id="answer"></div>
    </div>
  </section>
  <aside>
    <div class="card">
      <h2>Agent trace</h2>
      <div id="trace"><div class="meta">Run a prompt to see the tool loop, grammar-guided steps and candidates here.</div></div>
    </div>
    <div class="card" style="margin-top:18px">
      <h2>Tools in the loop</h2>
      <div class="toolbox">
        <div><code>CALC(expr)</code> &mdash; arithmetic evaluator</div>
        <div><code>word_count(text)</code> &mdash; words / chars / vowels</div>
        <div><code>unit_convert(v src dst)</code> &mdash; length, mass, time, volume, temperature</div>
        <div><code>date(YYYY-MM-DD[, YYYY-MM-DD])</code> &mdash; weekday or day gap</div>
        <div><code>lookup(topic)</code> &mdash; local knowledge table</div>
      </div>
    </div>
  </aside>
</main>
<script>
const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "Compute (17 + 25) * 4.",
  "What is 148 * 37 - 19?",
  "What weekday is 2026-12-19?",
  "Convert 42 km to mi.",
  "How many days are between 2024-02-28 and 2024-03-05?",
  "What is the speed of light?",
  "Count the words in this sentence: \"a quick brown fox jumps\"",
  "Write a short story about a curious robot.",
  "What is the output of this C program?\n```c\n#include <stdio.h>\nint main(){int a[]={1,2,3,4}; int s=0; for(int i=0;i<4;i++) s+=a[i]; printf(\"%d\\n\", s);}\n```",
  "Is the sentiment of this sentence positive, negative, or neutral? \"The food was cold and awful.\""
];
async function loadInfo() {
  try {
    const r = await fetch('/health'); const j = await r.json();
    const b = $('badges'); b.innerHTML = '';
    const items = [
      ['checkpoint', j.checkpoint_name || j.checkpoint],
      ['params', (j.params_total/1e6).toFixed(1) + 'M total / ' + (j.params_active/1e6).toFixed(1) + 'M active'],
      ['loops', j.n_loops + ' x ' + j.n_layers_per_loop + ' blocks'],
      ['experts', j.n_experts + ' routed + ' + j.n_shared + ' shared, top-' + j.top_k],
      ['device', j.device],
    ];
    for (const [k,v] of items) {
      const s = document.createElement('span'); s.className = 'badge';
      s.innerHTML = k + ': <b>' + String(v) + '</b>'; b.appendChild(s);
    }
  } catch(e) { $('badges').innerHTML = '<span class="badge err">server unreachable</span>'; }
}
function renderTrace(tr) {
  if (!tr) return;
  let h = '';
  h += '<div>';
  h += '<span class="pill blue">loops ' + tr.loops + '</span>';
  h += '<span class="pill ' + (tr.guided ? 'tool' : '') + '">' + (tr.guided ? 'FSM guided' : 'unguided') + '</span>';
  if (tr.tool_calls && tr.tool_calls.length) h += '<span class="pill tool">' + tr.tool_calls.length + ' tool call' + (tr.tool_calls.length>1?'s':'') + '</span>';
  if (tr.observation_override) h += '<span class="pill warn">observation override</span>';
  h += '</div>';
  for (const tc of (tr.tool_calls || [])) {
    h += '<div class="step"><div class="k">tool call &middot; ' + tc.source + '</div><pre>TOOL: ' + tc.tool + '(' + tc.arg + ')\nOBSERVATION: ' + tc.observation + '</pre></div>';
  }
  if (tr.vote) {
    h += '<div class="step"><div class="k">self-consistency vote (k=' + tr.vote.k + ')</div><pre>' + tr.vote.answers.map(a => '• ' + a).join('\n') + '\nwinner: ' + tr.vote.winner + ' (' + tr.vote.votes + ' votes)</pre></div>';
  }
  if (tr.candidates && tr.candidates.length) {
    h += '<div class="step"><div class="k">candidates' + (tr.best_of_n ? ' &middot; picked score ' + tr.best_of_n.picked_score : '') + '</div>';
    tr.candidates.forEach((c, i) => {
      h += '<div class="cand' + (c.text === tr.final_text ? ' win' : '') + '">' + (c.score !== undefined ? '<div class="score">score ' + c.score + '</div>' : '') + '<pre>' + escapeHtml((c.text || '').slice(0, 320)) + '</pre></div>';
    });
    h += '</div>';
  }
  for (const st of (tr.steps || [])) {
    if (st.kind === 'generate') {
      h += '<div class="step"><div class="k">model turn</div><pre>' + escapeHtml((st.text || '(empty)').slice(0, 600)) + '</pre></div>';
    }
  }
  if (!h) h = '<div class="meta">No trace data.</div>';
  $('trace').innerHTML = h;
}
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
async function run() {
  const prompt = $('prompt').value.trim(); if (!prompt) return;
  const mode = $('mode').value; const maxNew = parseInt($('maxNew').value || '200');
  const extra = { max_new_tokens: maxNew };
  let body;
  if (mode === 'agent') body = { messages: [{role:'user', content:prompt}], loopmoe: Object.assign({tools:true, guided:true}, extra) };
  else if (mode === 'greedy') body = { messages: [{role:'user', content:prompt}], loopmoe: Object.assign({tools:false, guided:false}, extra) };
  else if (mode === 'majority') body = { messages: [{role:'user', content:prompt}], loopmoe: Object.assign({tools:true, guided:true, self_consistency:3, temperature:0.7}, extra) };
  else body = { messages: [{role:'user', content:prompt}], loopmoe: Object.assign({tools:true, guided:true, best_of_n:3, temperature:0.7}, extra) };
  $('send').disabled = true; $('status').textContent = 'thinking…';
  const t0 = performance.now();
  try {
    const r = await fetch('/v1/chat/completions', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error && j.error.message ? j.error.message : ('HTTP ' + r.status));
    const x = j.x_loopmoe || {};
    const dt = ((performance.now() - t0)/1000).toFixed(2);
    $('status').textContent = dt + 's · ' + (j.usage ? j.usage.completion_tokens : '?') + ' gen tokens';
    $('answer').innerHTML = '<div class="big">' + escapeHtml(x.answer || '(no answer)') + '</div>' +
      '<pre>' + escapeHtml((j.choices[0].message.content || '').trim() || '(empty response)') + '</pre>' +
      '<div class="meta">final text shown above · raw answer: ' + escapeHtml(x.answer_raw || '') + '</div>';
    renderTrace(x.trace);
  } catch(e) {
    $('status').textContent = 'error';
    $('answer').innerHTML = '<div class="err">' + escapeHtml(e.message || String(e)) + '</div>';
  } finally { $('send').disabled = false; }
}
$('examples').innerHTML = EXAMPLES.map((e,i) => '<button class="example" data-i="' + i + '">' + escapeHtml(e.split('\n')[0].slice(0, 46)) + '</button>').join('');
$('examples').addEventListener('click', (ev) => {
  const i = ev.target.getAttribute('data-i'); if (i === null) return;
  $('prompt').value = EXAMPLES[parseInt(i)]; run();
});
$('send').addEventListener('click', run);
$('prompt').addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') run(); });
loadInfo();
</script>
</body>
</html>
"""
