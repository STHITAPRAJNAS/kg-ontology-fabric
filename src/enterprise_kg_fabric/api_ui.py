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
    function refreshAll() {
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
