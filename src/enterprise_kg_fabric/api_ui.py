from __future__ import annotations

GOVERNANCE_UI_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Enterprise KG Ontology Fabric — Governance Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    h1 { color: #38bdf8; margin-bottom: 4px; }
    .sub { color: #94a3b8; margin-bottom: 20px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    input, button { padding: 8px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; }
    button { background: #0284c7; border-color: #0284c7; cursor: pointer; font-weight: 600; }
    pre { background: #020617; padding: 12px; border-radius: 6px; overflow: auto; max-height: 320px; font-size: 12px; }
    .tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 12px; }
    .tabs button { background: #0f172a; border-color: #475569; }
    .tabs button[aria-selected="true"] { background: #0284c7; border-color: #0284c7; }
    .item { border: 1px solid #334155; border-radius: 8px; padding: 12px; margin-bottom: 10px; background: #0f172a; }
    .item h4 { margin: 0 0 4px; font-size: 15px; }
    .item p { margin: 6px 0; line-height: 1.45; }
    .item blockquote { margin: 4px 0 8px; padding: 4px 10px; border-left: 3px solid #38bdf8; color: #cbd5e1; }
    .item .row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
    .item .row input { flex: 1; min-width: 180px; }
    .item a { color: #7dd3fc; }
    .muted { color: #94a3b8; font-size: 13px; }
    .said { color: #fcd34d; font-size: 13px; }
    button.no { background: #b91c1c; border-color: #b91c1c; }
    button:disabled { opacity: .5; cursor: default; }
    :focus-visible { outline: 2px solid #f8fafc; outline-offset: 2px; }
  </style>
</head>
<body>
  <h1>Enterprise KG Ontology Fabric</h1>
  <div class="sub">Ontology TBox, Telemetry, DLQ &amp; Hybrid GraphRAG Governance Console</div>
  <div style="margin-bottom:16px; display:flex; gap:8px; flex-wrap:wrap;">
    <input id="tenant" value="enterprise_default" placeholder="tenant_id" />
    <input id="token" type="password" placeholder="Optional Bearer JWT or X-API-Key" style="width:280px;" />
    <button onclick="refreshAll()">Refresh Dashboard</button>
  </div>
  <div class="card" style="margin-bottom:16px;">
    <h3 style="margin-top:0;">Waiting for a decision</h3>
    <div class="tabs" role="tablist" id="workTabs"></div>
    <div id="workList" role="tabpanel" aria-live="polite" class="muted">Enter your tenant and token, then press Refresh.</div>
  </div>
  <div class="grid">
    <div class="card"><h3>Health &amp; Worker</h3><pre id="health">Loading...</pre></div>
    <div class="card"><h3>KG &amp; Ontology Quality Scorecard</h3><pre id="quality">Click Refresh</pre></div>
    <div class="card"><h3>Tenant Telemetry</h3><pre id="telemetry">Click Refresh</pre></div>
    <div class="card">
      <h3>Per-Concept Ontology Review</h3>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
        <select id="revKind" style="padding:8px;border-radius:6px;background:#0f172a;color:#f8fafc;border:1px solid #475569;">
          <option value="CLASS">CLASS</option>
          <option value="RELATION">RELATION</option>
        </select>
        <input id="revConcept" placeholder="Concept name" style="width:140px;" />
        <input id="revTarget" placeholder="Target (for merge)" style="width:140px;" />
        <input id="revReason" placeholder="Reason" style="width:140px;" />
      </div>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
        <button onclick="checkBlastRadius()" style="background:#d97706;border-color:#d97706;">Blast Radius</button>
        <button onclick="submitReview('approve')">Approve</button>
        <button onclick="submitReview('reject')" style="background:#dc2626;border-color:#dc2626;">Reject</button>
        <button onclick="submitReview('merge')" style="background:#7c3aed;border-color:#7c3aed;">Merge</button>
      </div>
      <pre id="revResult">Ready for review actions</pre>
    </div>
    <div class="card">
      <h3>Ontology Draft Proposals &amp; Visual Diff</h3>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
        <select id="propSelect" onchange="loadProposalDiff()" style="padding:8px;border-radius:6px;background:#0f172a;color:#f8fafc;border:1px solid #475569;min-width:190px;">
          <option value="">(Click Refresh to load proposals)</option>
        </select>
        <button onclick="loadProposals()">Reload</button>
      </div>
      <div id="propVisualDiff" style="background:#020617;padding:10px;border-radius:6px;max-height:220px;overflow:auto;font-size:12px;margin-bottom:8px;color:#94a3b8;">Select a proposal to inspect visual diff</div>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
        <input id="propTarget" placeholder="Target concept (opt)" style="width:130px;" />
        <input id="propComment" placeholder="Comment or directive (e.g. description: ...)" style="flex:1;min-width:160px;" />
        <button onclick="submitProposalComment()">Comment / Revise</button>
      </div>
      <div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px;">
        <input id="propRelink" placeholder='Optional relink JSON e.g. {"OldClass":"NewClass"}' style="flex:1;min-width:180px;" />
        <button onclick="mergeSelectedProposal()" style="background:#16a34a;border-color:#16a34a;">Merge Proposal</button>
      </div>
      <pre id="propResult">Proposal actions ready</pre>
    </div>
    <div class="card"><h3>Compiled TBox Ontology</h3><pre id="tbox">Click Refresh</pre></div>
    <div class="card"><h3>Ontology Audit Trail</h3><pre id="audit">Click Refresh</pre></div>
    <div class="card"><h3>Build Jobs</h3><pre id="jobs">Click Refresh</pre></div>
    <div class="card"><h3>Dead-Letter Queue (DLQ)</h3><pre id="dlq">Click Refresh</pre></div>
  </div>
  <script>
    function authHeaders() {
      const t = document.getElementById('token').value.trim();
      if (!t) return {};
      return t.includes('.') ? {'Authorization': 'Bearer ' + t} : {'X-API-Key': t};
    }
    async function loadJson(url, elId) {
      try {
        const res = await fetch(url, {headers: authHeaders()});
        document.getElementById(elId).textContent = JSON.stringify(await res.json(), null, 2);
      } catch (e) { document.getElementById(elId).textContent = String(e); }
    }
    async function checkBlastRadius() {
      const tid = document.getElementById('tenant').value || 'enterprise_default';
      const body = {
        tenant_id: tid,
        concept_kind: document.getElementById('revKind').value,
        concept_name: document.getElementById('revConcept').value.trim(),
        proposed_action: document.getElementById('revTarget').value.trim() ? 'merge' : 'deprecate',
        target_name: document.getElementById('revTarget').value.trim() || null,
      };
      try {
        const res = await fetch('/v1/ontology/blast-radius', {
          method: 'POST',
          headers: {'Content-Type': 'application/json', ...authHeaders()},
          body: JSON.stringify(body),
        });
        document.getElementById('revResult').textContent = JSON.stringify(await res.json(), null, 2);
      } catch (e) { document.getElementById('revResult').textContent = String(e); }
    }
    function renderDiffItemsDom(container, diff) {
      container.replaceChildren();
      if (!diff || !Array.isArray(diff.items) || diff.items.length === 0) {
        container.textContent = 'No TBox differences against current live ontology.';
        return;
      }
      const colors = {
        ADDED: ['#064e3b', '#6ee7b7', '+ ADDED'],
        MODIFIED: ['#78350f', '#fcd34d', '~ MODIFIED'],
        DEPRECATED: ['#7f1d1d', '#fca5a5', '- DEPRECATED'],
        MERGED: ['#4c1d95', '#c4b5fd', 'MERGED'],
      };
      for (const it of diff.items) {
        const row = document.createElement('div');
        row.style.cssText = 'border:1px solid #334155;border-radius:6px;padding:8px;margin-bottom:6px;background:#0f172a;';
        const [bg, fg, lbl] = colors[it.change_type] || ['#1e293b', '#e2e8f0', it.change_type];
        const badge = document.createElement('span');
        badge.style.cssText = `background:${bg};color:${fg};padding:2px 6px;border-radius:4px;font-size:11px;font-weight:600;`;
        badge.textContent = lbl;
        row.appendChild(badge);
        const kindSpan = document.createElement('span');
        kindSpan.style.cssText = 'color:#94a3b8;font-size:11px;margin-left:6px;';
        kindSpan.textContent = `[${it.concept_kind}] `;
        row.appendChild(kindSpan);
        if (it.change_type === 'DEPRECATED' || it.change_type === 'MERGED') {
          const delName = document.createElement('del');
          delName.style.color = '#fca5a5';
          delName.textContent = it.name;
          row.appendChild(delName);
          if (it.target_name) {
            const arr = document.createElement('strong');
            arr.style.color = '#f8fafc';
            arr.textContent = ' -> ' + it.target_name;
            row.appendChild(arr);
          }
        } else {
          const nm = document.createElement('strong');
          nm.style.color = '#f8fafc';
          nm.textContent = it.name;
          row.appendChild(nm);
        }
        if (it.old_description && it.old_description !== it.new_description) {
          const dOld = document.createElement('div');
          const delEl = document.createElement('del');
          delEl.style.color = '#fca5a5';
          delEl.textContent = it.old_description;
          dOld.appendChild(delEl);
          row.appendChild(dOld);
        }
        if (it.new_description && it.old_description !== it.new_description) {
          const dNew = document.createElement('div');
          const insEl = document.createElement('ins');
          insEl.style.cssText = 'color:#86efac;text-decoration:none;';
          insEl.textContent = '+ ' + it.new_description;
          dNew.appendChild(insEl);
          row.appendChild(dNew);
        }
        container.appendChild(row);
      }
    }
    async function loadProposals() {
      const tid = encodeURIComponent(document.getElementById('tenant').value || 'enterprise_default');
      const sel = document.getElementById('propSelect');
      try {
        const res = await fetch('/v1/ontology/proposals?tenant_id=' + tid, {headers: authHeaders()});
        const list = await res.json();
        const prev = sel.value;
        sel.replaceChildren();
        if (!Array.isArray(list) || list.length === 0) {
          const opt = document.createElement('option');
          opt.value = '';
          opt.textContent = '(No proposals for tenant)';
          sel.appendChild(opt);
          document.getElementById('propVisualDiff').textContent = 'No proposals found.';
          return;
        }
        for (const p of list) {
          const opt = document.createElement('option');
          opt.value = p.proposal_id;
          opt.textContent = `[${p.status}] ${p.title} (${p.proposal_id})`;
          sel.appendChild(opt);
        }
        if (prev && list.some(p => p.proposal_id === prev)) sel.value = prev;
        await loadProposalDiff();
      } catch (e) { document.getElementById('propResult').textContent = String(e); }
    }
    async function loadProposalDiff() {
      const pid = document.getElementById('propSelect').value;
      const tid = encodeURIComponent(document.getElementById('tenant').value || 'enterprise_default');
      const box = document.getElementById('propVisualDiff');
      if (!pid) { box.textContent = 'Select a proposal to inspect visual diff'; return; }
      try {
        const res = await fetch(`/v1/ontology/proposals/${encodeURIComponent(pid)}/diff?tenant_id=${tid}`, {headers: authHeaders()});
        const diff = await res.json();
        renderDiffItemsDom(box, diff);
      } catch (e) { box.textContent = String(e); }
    }
    async function submitProposalComment() {
      const pid = document.getElementById('propSelect').value;
      if (!pid) return;
      const tid = document.getElementById('tenant').value || 'enterprise_default';
      const body = {
        tenant_id: tid,
        comment: document.getElementById('propComment').value.trim(),
        target_concept: document.getElementById('propTarget').value.trim() || null,
        auto_apply_comment: true,
      };
      try {
        const res = await fetch(`/v1/ontology/proposals/${encodeURIComponent(pid)}/comments`, {
          method: 'POST',
          headers: {'Content-Type': 'application/json', ...authHeaders()},
          body: JSON.stringify(body),
        });
        const out = await res.json();
        document.getElementById('propResult').textContent = JSON.stringify(out.comment || out, null, 2);
        if (out.diff) renderDiffItemsDom(document.getElementById('propVisualDiff'), out.diff);
      } catch (e) { document.getElementById('propResult').textContent = String(e); }
    }
    async function mergeSelectedProposal() {
      const pid = document.getElementById('propSelect').value;
      if (!pid) return;
      const tid = document.getElementById('tenant').value || 'enterprise_default';
      let relinkClasses = {};
      const rawRelink = document.getElementById('propRelink').value.trim();
      if (rawRelink) {
        try { relinkClasses = JSON.parse(rawRelink); }
        catch (err) { document.getElementById('propResult').textContent = 'Invalid relink JSON: ' + err; return; }
      }
      try {
        const res = await fetch(`/v1/ontology/proposals/${encodeURIComponent(pid)}/merge`, {
          method: 'POST',
          headers: {'Content-Type': 'application/json', ...authHeaders()},
          body: JSON.stringify({tenant_id: tid, relink_classes: relinkClasses}),
        });
        document.getElementById('propResult').textContent = JSON.stringify(await res.json(), null, 2);
        refreshAll();
      } catch (e) { document.getElementById('propResult').textContent = String(e); }
    }
    async function submitReview(action) {
      const tid = document.getElementById('tenant').value || 'enterprise_default';
      const body = {
        tenant_id: tid,
        concept_kind: document.getElementById('revKind').value,
        concept_name: document.getElementById('revConcept').value.trim(),
        action: action,
        target_name: document.getElementById('revTarget').value.trim() || null,
        reason: document.getElementById('revReason').value.trim(),
      };
      try {
        const res = await fetch('/v1/ontology/review', {
          method: 'POST',
          headers: {'Content-Type': 'application/json', ...authHeaders()},
          body: JSON.stringify(body),
        });
        document.getElementById('revResult').textContent = JSON.stringify(await res.json(), null, 2);
        refreshAll();
      } catch (e) { document.getElementById('revResult').textContent = String(e); }
    }
    // ---- Waiting for a decision. Texts come from documents, so they are only ever set as text. ----
    const tenantId = () => document.getElementById('tenant').value || 'enterprise_default';
    function el(tag, text, cls) {
      const e = document.createElement(tag);
      if (text !== undefined && text !== null) e.textContent = text;
      if (cls) e.className = cls;
      return e;
    }
    async function call(url, body, method) {
      const res = await fetch(url, {
        method: method || (body ? 'POST' : 'GET'),
        headers: {...(body ? {'Content-Type': 'application/json'} : {}), ...authHeaders()},
        body: body ? JSON.stringify(body) : undefined,
      });
      const out = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(typeof out.detail === 'string' ? out.detail : 'The server answered ' + res.status);
      return out;
    }
    function link(url, text) {
      const web = /^https?:[/][/]/i.test(url || '');
      const e = el(web ? 'a' : 'span', text || url || '');
      if (web) { e.href = url; e.target = '_blank'; e.rel = 'noopener noreferrer'; }
      return e;
    }
    // `choices`: [label, css class, (note) => request]
    function decision(box, choices, notePlaceholder) {
      const row = el('div', null, 'row'), said = el('div', '', 'said');
      const note = el('input');
      note.placeholder = notePlaceholder || 'Reason (kept in the audit trail)';
      note.setAttribute('aria-label', 'Reason');
      row.appendChild(note);
      for (const [label, cls, send] of choices) {
        const b = el('button', label, cls);
        b.onclick = async () => {
          const all = [...row.querySelectorAll('button')];
          all.forEach(x => { x.disabled = true; });
          said.textContent = 'Saving...';
          try { const m = await send(note.value.trim()); said.textContent = m || label + ': saved.'; }
          catch (e) { said.textContent = e.message; all.forEach(x => { x.disabled = false; }); }
        };
        row.appendChild(b);
      }
      box.append(row, said);
    }
    function conceptItem(c) {
      const d = el('div', null, 'item');
      d.append(el('h4', c.title), el('div', `${c.kind} in ${c.domain_path}` + (c.draft_reason ? ` · ${c.draft_reason}` : ''), 'muted'), el('p', c.description));
      const from = Object.fromEntries((c.sources || []).map(x => [x.source_id, x]));
      for (const sec of c.sections || []) {
        d.appendChild(el('strong', sec.heading));
        for (const cl of sec.claims || []) {
          const q = el('blockquote', '"' + cl.quote + '" ');
          const src = from[cl.source_id];
          if (src) q.appendChild(link(src.url, src.title || src.page_id));
          d.append(el('p', cl.text), q);
        }
      }
      const send = action => note => call('/v1/concepts/' + c.concept_id.split('/').map(encodeURIComponent).join('/') + '/review', {tenant_id: tenantId(), action, note}).then(() => '');
      decision(d, [['Approve', '', send('approve')], ['Reject', 'no', send('reject')]]);
      return d;
    }
    function conflictItem(c) {
      const d = el('div', null, 'item');
      d.appendChild(el('h4', c.summary));
      for (const [who, quote] of Object.entries(c.quotes || {})) d.append(el('div', who, 'muted'), el('blockquote', quote));
      if ((c.agreed_domains || []).length) d.appendChild(el('div', 'Agreed so far: ' + c.agreed_domains.join(', '), 'muted'));
      const send = action => async note => {
        const out = await call(`/v1/concept-conflicts/${encodeURIComponent(c.conflict_id)}/resolve`, {tenant_id: tenantId(), action, note});
        return out.status === 'open' ? 'Saved. It stays open until the other domains agree.' : 'Closed.';
      };
      decision(d, [['Settled', '', send('resolve')], ['Both are right', '', send('accept')]]);
      return d;
    }
    function heldItem(h) {
      const d = el('div', null, 'item');
      d.append(el('h4', `${h.subject_name} — ${h.predicate} — ${h.object_name}`), el('div', `${h.kb_id} · ${h.doc_id}`, 'muted'), el('p', 'Held because: ' + h.hold_reason));
      if (h.evidence_quote) d.appendChild(el('blockquote', h.evidence_quote));
      const send = action => note => call(`/v1/graph/held-facts/${encodeURIComponent(h.held_id)}/resolve`, {tenant_id: tenantId(), action, review_note: note}).then(() => '');
      decision(d, [['Add to graph', '', send('approve')], ['Reject', 'no', send('reject')]]);
      return d;
    }
    function fileItem([path, text]) {
      const d = el('div', null, 'item');
      d.append(el('h4', path), el('pre', text));
      const row = el('div', null, 'row'), b = el('button', 'Download');
      b.onclick = () => {
        const a = el('a');
        a.href = URL.createObjectURL(new Blob([text], {type: 'text/markdown'}));
        a.download = path.split('/').pop();
        a.click();
        URL.revokeObjectURL(a.href);
      };
      row.appendChild(b);
      d.appendChild(row);
      return d;
    }
    function sourceItem(x) {
      const d = el('div', null, 'item'), s = x.last_sync;
      d.append(el('h4', x.source_id), el('div', `${x.kind} into ${x.kb_id}` + (x.enabled ? '' : ' · turned off'), 'muted'));
      if (x.last_error) d.appendChild(el('p', 'Last sync failed: ' + x.last_error, 'said'));
      d.appendChild(el('p', s ? `Last sync ${s.at}: ${s.added} added, ${s.updated} updated, ${s.removed} removed, ${s.readable_by_nobody} readable by nobody, ${s.failed_count} failed.` : 'Never synced.'));
      for (const w of (s && s.warnings) || []) d.appendChild(el('p', w, 'said'));
      const row = el('div', null, 'row'), b = el('button', 'Sync now'), said = el('div', '', 'said');
      b.onclick = async () => {
        b.disabled = true;
        try { said.textContent = 'Queued as ' + (await call(`/v1/sources/${encodeURIComponent(x.source_id)}/sync?tenant_id=${encodeURIComponent(tenantId())}`, null, 'POST')).job_id; }
        catch (e) { said.textContent = e.message; b.disabled = false; }
      };
      row.appendChild(b);
      d.append(row, said);
      return d;
    }
    const WORK = {
      concepts: ['Concepts', t => call(`/v1/concepts?status=draft&tenant_id=${t}`), conceptItem],
      conflicts: ['Disagreements', t => call(`/v1/concept-conflicts?status=open&tenant_id=${t}`), conflictItem],
      held: ['Held facts', t => call(`/v1/graph/held-facts?status=HELD&tenant_id=${t}`), heldItem],
      files: ['Ontology files', async () => Object.entries((await call('/v1/ontology/files/propose', {tenant_id: tenantId(), files: {}})).files), fileItem],
      sources: ['Sources', async t => (await call(`/v1/sources?tenant_id=${t}`)).sources, sourceItem],
    };
    const work = {open: 'concepts', rows: {}, limit: 25};
    function drawWork() {
      const tabs = document.getElementById('workTabs'), list = document.getElementById('workList');
      tabs.replaceChildren();
      for (const [key, [name]] of Object.entries(WORK)) {
        const got = work.rows[key];
        const b = el('button', name + (Array.isArray(got) ? ` (${got.length})` : got ? ' (!)' : ''));
        b.setAttribute('role', 'tab');
        b.setAttribute('aria-selected', String(key === work.open));
        b.onclick = () => { work.open = key; work.limit = 25; drawWork(); };
        tabs.appendChild(b);
      }
      const rows = work.rows[work.open];
      list.replaceChildren();
      if (!rows) { list.textContent = 'Loading...'; return; }
      if (!Array.isArray(rows)) { list.appendChild(el('div', rows.message, 'said')); return; }
      if (!rows.length) { list.textContent = 'Nothing here.'; return; }
      if (work.open === 'files') list.appendChild(el('p', 'Drafts for classes and relations that builds found. Complete them, and send them to your ontology repository as a pull request.', 'muted'));
      for (const r of rows.slice(0, work.limit)) list.appendChild(WORK[work.open][2](r));
      if (rows.length > work.limit) {
        const more = el('button', `Show more (${rows.length - work.limit} left)`);
        more.onclick = () => { work.limit += 25; drawWork(); };
        list.appendChild(more);
      }
    }
    async function loadWork() {
      const t = encodeURIComponent(tenantId());
      work.rows = {};
      drawWork();
      await Promise.all(Object.entries(WORK).map(async ([key, [, load]]) => {
        try { work.rows[key] = await load(t); } catch (e) { work.rows[key] = e; }
      }));
      drawWork();
    }
    function refreshAll() {
      loadWork();
      const tid = encodeURIComponent(document.getElementById('tenant').value || 'enterprise_default');
      loadJson('/health', 'health');
      loadJson('/v1/quality/report?tenant_id=' + tid, 'quality');
      loadJson('/v1/telemetry?tenant_id=' + tid, 'telemetry');
      loadJson('/v1/ontology/tbox?tenant_id=' + tid, 'tbox');
      loadJson('/v1/ontology/audit?tenant_id=' + tid, 'audit');
      loadJson('/v1/jobs?tenant_id=' + tid, 'jobs');
      loadJson('/v1/jobs/dlq?tenant_id=' + tid, 'dlq');
      loadProposals();
    }
    loadJson('/health', 'health');
  </script>
</body>
</html>
"""
