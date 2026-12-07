// ClauseGuardRAN demo: Ask Copilot + Incident RCA. All service data is rendered as text.
(() => {
  const $ = (selector, root = document) => root.querySelector(selector);

  // Optional children are passed as null/false; drop them instead of rendering the text "null".
  const nativeReplace = Element.prototype.replaceChildren;
  Element.prototype.replaceChildren = function (...kids) {
    nativeReplace.apply(this, kids.flat().filter((kid) => kid != null && kid !== false));
  };

  function h(tag, props = {}, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
      if (value == null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) node.append(kid.nodeType ? kid : String(kid));
    return node;
  }
  const icon = (name, cls = '') => h('span', { class: `material-symbols-outlined ${cls}`, 'aria-hidden': 'true' }, name);

  const METRICS = {
    DL_BLER: 'Share of downlink data blocks that failed and had to be resent.',
    DL_MCS: 'Downlink coding level. Higher means faster but less robust transmission.',
    DL_NumberOfPackets: 'Packets sent to the phone in the window.',
    Estimated_UL_Buffer: 'Data waiting to be sent on the uplink. Rising values mean the uplink backs up.',
    PRB_Utilization_DL: 'Share of downlink radio resource blocks in use.',
    PRB_Utilization_UL: 'Share of uplink radio resource blocks in use.',
    PRBs_DL_Current: 'Downlink radio resource blocks allocated.',
    PRBs_UL_Current: 'Uplink radio resource blocks allocated.',
    RSRP: 'Reference signal received power in dBm. Downlink signal strength; lower means weaker.',
    RX_Bytes: 'Bytes received in the window.',
    TX_Bytes: 'Bytes sent in the window.',
    UL_BLER: 'Share of uplink data blocks that failed and had to be resent. Higher is worse.',
    UL_MCS: 'Uplink coding level. Higher means faster but less robust transmission.',
    UL_NPRB: 'Number of uplink radio resource blocks granted per transmission.',
    UL_NumberOfPackets: 'Packets received from the phone in the window.',
    UL_SNR: 'Uplink signal-to-noise ratio in dB. Lower means the base station hears the phone less clearly.',
  };
  const MODE_LABEL = { replay: 'replayed', live_llm: 'live LLM', live_slm: 'live SLM' };
  const ACTIONS = {
    kpi: { label: 'What changed?', tool: 'summarize_kpi_window' },
    rca: { label: 'What could explain this incident?', tool: 'run_rca' },
    search: { label: 'Search specifications', tool: 'search_o_ran_specs' },
    full: { label: 'Full investigation', tool: 'all three tools' },
  };

  const state = {
    ticket: { ticket: 'rca_001', description: '' },
    mode: 'replay', kpi: null, rca: null, search: null,
    cards: {}, busy: new Set(), activity: [],
    citations: new Map(), selected: null, citationError: null, lastQuestion: '',
  };

  // ---------- formatting ----------
  const fmtNum = (v) => Number(v).toLocaleString(undefined, { maximumSignificantDigits: 4 });
  const fmtMs = (ms) => (ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
  const nowUtc = () => `${new Date().toISOString().slice(11, 16)} UTC`;
  const evidenceIds = (rca) => [...new Set((rca.result?.claims ?? []).flatMap((c) => c.evidence_ids))];
  const byId = (a, b) => a[0].localeCompare(b[0]) || Number(a.slice(1)) - Number(b.slice(1));

  // ---------- host calls ----------
  async function postTool(kind, body) {
    let payload;
    try {
      const res = await fetch(`/api/tools/${kind}`, {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body),
      });
      payload = await res.json().catch(() => ({}));
      if (payload.ok === undefined) {
        payload = { ok: false, error: payload.detail ? JSON.stringify(payload.detail) : `Host returned ${res.status}` };
      }
    } catch (err) {
      payload = { ok: false, error: `Could not reach the demo host: ${err.message}` };
    }
    if (payload.activity) {
      state.activity.push(payload.activity);
      renderActivity();
    }
    updateChrome();
    return payload;
  }

  // ---------- chrome: nav, mode, latency, footer ----------
  function updateChrome() {
    const last = state.activity.at(-1);
    $('#latency-chip').textContent = last ? fmtMs(last.elapsed_ms) : '—';
    const mode = state.rca?.mode;
    for (const [id, active] of [['#mode-live', state.mode === 'live_llm'], ['#mode-replay', state.mode === 'replay']]) {
      const node = $(id);
      node.className = `rounded-full px-3.5 py-1 font-label text-label-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral ${active ? 'bg-white/[0.12] text-cream' : 'text-mist hover:text-cream'}`;
      node.setAttribute('aria-pressed', String(active));
    }
    const total = state.activity.reduce((sum, a) => sum + a.elapsed_ms, 0);
    $('#footer-run').textContent =
      `Run: ${mode ? MODE_LABEL[mode] ?? mode : 'not started'} · ${state.activity.length} calls · ${fmtMs(total)}`;
    const done = [state.kpi, state.rca, state.search].filter(Boolean).length;
    $('#footer-progress').style.width = `${Math.round((done / 3) * 100)}%`;

    const view = currentView();
    document.querySelectorAll('.nav-pill').forEach((btn) => {
      const target = btn.dataset.nav;
      const active = target === view;
      const disabled = target === 'incident' && !state.rca;
      btn.className = `nav-pill inline-flex items-center gap-2 rounded-full px-4 py-1.5 font-label text-label-lg transition-colors duration-state-change ease-state-change focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral ${
        active ? 'bg-white/[0.11] text-cream' : 'text-mist hover:text-cream'} ${disabled ? 'opacity-70' : ''}`;
      btn.title = disabled ? 'Runs the RCA first, then opens this view' : '';
      if (active) btn.setAttribute('aria-current', 'page'); else btn.removeAttribute('aria-current');
      $('.nav-dot', btn).classList.toggle('hidden', !active);
    });
    for (const [kind, id] of [['kpi', '#btn-kpi'], ['rca', '#btn-rca']]) {
      const btn = $(id);
      btn.disabled = state.busy.has(kind);
      btn.setAttribute('aria-busy', String(state.busy.has(kind)));
    }
    for (const id of ['#search-submit', '#search-only']) $(id).disabled = state.busy.has('full') || state.busy.has('search');
  }

  // ---------- views ----------
  const currentView = () => (location.hash === '#/incident' && state.rca ? 'incident' : 'ask');

  function showView(view, { focus = true } = {}) {
    const target = view === 'incident' && state.rca ? 'incident' : 'ask';
    const wanted = target === 'incident' ? '#/incident' : '#/';
    if (location.hash !== wanted) { location.hash = wanted; return; }
    $('#view-ask').hidden = target !== 'ask';
    $('#view-incident').hidden = target !== 'incident';
    document.title = `ClauseGuardRAN — ${target === 'incident' ? 'Incident RCA' : 'Ask Copilot'}`;
    if (target === 'incident') renderIncident();
    updateChrome();
    if (focus) $(target === 'incident' ? '#incident-heading' : '#ask-heading').focus({ preventScroll: false });
  }

  // ---------- Ask Copilot: cards ----------
  const CARD = 'glass-card rounded-xl border p-5 sm:p-gutter-xl flex flex-col gap-gutter-md';

  function cardHeader(iconName, title, right) {
    return h('header', { class: 'flex flex-wrap items-center justify-between gap-gutter-sm' },
      h('div', { class: 'flex items-center gap-2' }, icon(iconName, 'text-title-lg text-coral'),
        h('span', { class: 'font-label text-label-md uppercase text-coral' }, title)),
      right ? h('span', { class: 'font-label text-label-sm text-mist tabular-nums break-all' }, right) : null);
  }

  function pendingCard(kind) {
    const { tool } = ACTIONS[kind];
    return [cardHeader('hourglass_top', 'WORKING'),
      h('p', { role: 'status', class: 'font-body text-body-md text-mist' },
        kind === 'rca' && state.mode === 'live_llm' ? `Calling ${tool} with the live model. This can take about two minutes…` : `Calling ${tool}…`),
      h('div', { class: 'progress-indeterminate h-1 w-full rounded-full bg-white/[0.14]', 'aria-hidden': 'true' })];
  }

  function errorCard(kind, message, retry) {
    return [cardHeader('error', 'REQUEST FAILED', ACTIONS[kind].tool),
      h('p', { class: 'font-body text-body-md text-error text-pretty', role: 'alert' }, message),
      h('p', { class: 'font-body text-body-md text-mist' }, `Ticket ${state.ticket.ticket} stays selected.`),
      h('div', {}, h('button', {
        type: 'button', onclick: retry,
        class: 'inline-flex items-center gap-2 rounded-full bg-primary text-on-primary px-gutter-lg py-2.5 font-label text-label-lg hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral',
      }, icon('refresh', 'text-title-lg'), 'Retry'))];
  }

  function groupChannels(channels) {
    const rows = new Map();
    for (const c of channels) {
      const row = rows.get(c.channel) ?? { channel: c.channel, ids: [] };
      row.ids.push(c.evidence_id);
      if (['mean', 'minimum', 'maximum'].includes(c.statistic)) row[c.statistic] = c.value;
      rows.set(c.channel, row);
    }
    return [...rows.values()];
  }

  function readingsTable(kpi) {
    const cell = (v) => h('td', { class: 'px-3 py-2 text-right tabular-nums text-cream align-top' }, v == null ? '—' : fmtNum(v));
    const body = groupChannels(kpi.channels).map((row) =>
      h('tr', { 'data-ids': row.ids.join(' '), class: 'border-t border-white/[0.08]' },
        h('th', { scope: 'row', class: 'px-3 py-2 text-left align-top font-normal' },
          h('span', { class: 'block font-label text-label-lg text-cream' }, row.channel),
          h('span', { class: 'block font-body text-label-sm text-mist normal-case tracking-normal' }, METRICS[row.channel] ?? ''),
          h('span', { class: 'block font-label text-label-sm text-mist/70 tabular-nums' }, [...row.ids].sort(byId).join(' · '))),
        cell(row.mean), cell(row.minimum), cell(row.maximum)));
    const head = ['Metric', 'Mean', 'Min', 'Max'].map((t, i) =>
      h('th', { scope: 'col', class: `px-3 py-2 font-label text-label-sm uppercase text-mist ${i ? 'text-right' : 'text-left'}` }, t));
    return h('div', { class: 'overflow-auto max-h-96 rounded-lg border border-white/[0.12] bg-navy/70' },
      h('table', { class: 'w-full text-body-md' },
        h('caption', { class: 'sr-only' }, 'KPI channel statistics for the incident window'),
        h('thead', { class: 'sticky top-0 bg-navy' }, h('tr', {}, head)), h('tbody', {}, body)));
  }

  function detectorLine(detector) {
    if (!detector) return 'No detector result returned.';
    return detector.predicted_label
      ? `Detector (${detector.status}): ${detector.predicted_label}`
      : `Detector status: ${detector.status}`;
  }

  function kpiCard(kpi) {
    return [cardHeader('query_stats', 'WHAT CHANGED', `KPI data: ${kpi.kpi_state}`),
      h('p', { class: 'font-headline text-headline-md text-cream text-balance' }, detectorLine(kpi.detector)),
      h('p', { class: 'font-body text-body-md text-mist text-pretty' }, kpi.question),
      readingsTable(kpi),
      h('p', { class: 'font-body text-label-lg text-mist text-pretty' },
        'Statistics cover the whole window. The service returned no timestamped samples, so no chart is drawn.')];
  }

  function chip(id, onclick) {
    const cls = 'inline-flex items-center rounded-full bg-navy-deep border px-3 py-1 font-label text-label-md';
    return onclick
      ? h('button', { type: 'button', onclick, class: `${cls} border-coral/70 text-coral hover:bg-coral/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral`, 'aria-label': `Open citation ${id}` }, id)
      : h('span', { class: `${cls} border-white/[0.16] text-cream` }, id);
  }

  function causeSummary(rca) {
    const out = rca.result;
    if (rca.execution_status !== 'complete' || !out) {
      return { title: 'The run did not finish.', body: rca.execution_reason || 'The service reported no result.', tone: 'error' };
    }
    if (out.status === 'abstained') {
      return { title: 'Not enough evidence to name a cause.', body: out.abstention_reason, tone: 'abstain' };
    }
    const cause = out.final_fault_categories[0];
    const inference = out.claims.find((c) => c.claim_type === 'diagnostic_inference' && cause.claim_ids.includes(c.claim_id));
    return { title: cause.category, body: inference?.text ?? '', tone: 'answer' };
  }

  function rcaCard(rca, retry) {
    const sum = causeSummary(rca);
    const specIds = rca.citations;
    const kpiCount = evidenceIds(rca).filter((id) => !specIds.includes(id)).length;
    const meta = `${rca.mode}${rca.served_model ? ` · ${rca.served_model}` : ''}`;
    const reasons = rca.result?.uncertainty_reasons ?? [];
    return [cardHeader('cell_tower', 'CLAUSEGUARDRAN ANALYSIS', meta),
      h('p', { class: 'font-headline text-headline-md text-cream text-balance' },
        sum.tone === 'answer' ? `Likely cause: ${sum.title}` : sum.title),
      h('p', { class: 'font-body text-body-md text-mist text-pretty' }, sum.body),
      reasons.length ? h('ul', { class: 'list-disc pl-5 font-body text-body-md text-mist' }, reasons.map((r) => h('li', {}, r))) : null,
      h('div', { class: 'flex flex-wrap items-center justify-between gap-gutter-md pt-gutter-xs' },
        h('div', { class: 'flex flex-wrap items-center gap-2' },
          specIds.map((id) => chip(id, () => openIncident(id))),
          kpiCount ? chip(`${kpiCount} KPI evidence items`) : null),
        h('button', {
          type: 'button', id: 'open-incident', onclick: () => openIncident(),
          class: 'inline-flex items-center justify-center gap-2 rounded-full bg-primary text-on-primary px-gutter-lg py-2.5 font-label text-label-lg transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral',
        }, 'Open Incident RCA', icon('arrow_forward', 'text-title-lg'))),
      sum.tone === 'error' ? h('div', {}, h('button', { type: 'button', onclick: retry, class: 'rounded-full border border-white/[0.16] text-cream px-gutter-lg py-2 font-label text-label-lg hover:bg-white/[0.08]' }, 'Retry')) : null];
  }

  function searchCard(query, data) {
    const results = data.results ?? [];
    const head = cardHeader('menu_book', 'SPECIFICATION SEARCH', `${results.length} passage${results.length === 1 ? '' : 's'}`);
    if (!results.length) {
      return [head, h('p', { class: 'font-body text-body-md text-cream text-pretty', role: 'status' },
        `No specification passages matched “${query}”.`),
        h('p', { class: 'font-body text-body-md text-mist' }, 'Try other terms, such as a clause title, a KPI name, or a fault type.')];
    }
    return [head, h('ol', { class: 'flex flex-col gap-2.5' }, results.map((hit) =>
      h('li', {}, h('details', { class: 'rounded-lg bg-navy-deep/75 border border-white/[0.14] focus-within:ring-2 focus-within:ring-coral' },
        h('summary', { class: 'px-gutter-md py-3 flex flex-col gap-0.5 rounded-lg' },
          h('span', { class: 'flex items-center justify-between gap-2' },
            h('span', { class: 'font-title text-title-md text-cream' }, `${hit.spec_id} · ${hit.section}`),
            h('span', { class: 'font-label text-label-sm text-coral shrink-0 tabular-nums' }, `score ${Number(hit.score).toFixed(3)}`)),
          h('span', { class: 'font-body text-body-md text-mist line-clamp-2' }, hit.text)),
        h('div', { class: 'px-gutter-md pb-3 flex flex-col gap-1' },
          h('p', { class: 'font-body text-body-md text-cream whitespace-pre-wrap' }, hit.text),
          h('p', { class: 'font-label text-label-sm text-mist break-all' }, hit.source_file))))))];
  }

  // ---------- Ask Copilot: actions ----------
  function addTurn(kind, text) {
    const bubble = h('div', { class: 'flex justify-end' },
      h('div', { class: 'max-w-xl rounded-xl bg-cream text-navy-deep px-gutter-xl py-gutter-md shadow-xl flex flex-col gap-1.5' },
        h('div', { class: 'flex items-center justify-between gap-gutter-md' },
          h('span', { class: 'font-label text-label-sm uppercase text-coral-ink' }, `ENGINEER · ${state.ticket.ticket}`),
          h('span', { class: 'font-label text-label-sm text-navy/70 tabular-nums' }, nowUtc())),
        h('p', { class: 'font-body text-body-lg text-navy-deep text-pretty' }, text)));
    const card = h('article', { class: `${CARD} border-coral/65`, 'aria-label': kind === 'search' ? 'Specification search results' : ACTIONS[kind].label, tabindex: '-1' });
    $('#thread').append(bubble, card);
    card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    return card;
  }

  async function runAction(kind, query) {
    if (state.busy.has(kind)) return;
    if (kind !== 'search' && state[kind] && (kind !== 'rca' || state.rca.mode === state.mode)) {
      // Reuse the existing result: no second service call.
      state.cards[kind].focus();
      state.cards[kind].scrollIntoView({ block: 'nearest' });
      return;
    }
    const text = kind === 'search' ? query : ACTIONS[kind].label;
    if (kind === 'rca') state.lastQuestion = text;
    const card = addTurn(kind, text);
    await execute(kind, card, query);
  }

  async function execute(kind, card, query) {
    const retry = () => execute(kind, card, query);
    state.busy.add(kind);
    card.className = `${CARD} border-coral/65`;
    card.replaceChildren(...pendingCard(kind));
    updateChrome();
    const payload = await postTool(kind, kind === 'search' ? { query } : { ticket: state.ticket.ticket, mode: state.mode });
    state.busy.delete(kind);
    if (!payload.ok) {
      card.className = `${CARD} border-error/60`;
      card.replaceChildren(...errorCard(kind, payload.error, retry));
    } else if (kind === 'kpi') {
      state.kpi = payload.data; state.cards.kpi = card;
      card.replaceChildren(...kpiCard(payload.data));
    } else if (kind === 'rca') {
      state.rca = payload.data; state.cards.rca = card; state.citations.clear(); state.selected = null;
      card.replaceChildren(...rcaCard(payload.data, () => { state.rca = null; retry(); }));
    } else {
      state.search = { query, data: payload.data };
      card.replaceChildren(...searchCard(query, payload.data));
    }
    updateChrome();
    card.focus({ preventScroll: true });
    card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  // ---------- Ask Copilot: full investigation (all three tools) ----------
  const sectionLabel = (text) => h('h3', { class: 'font-label text-label-md uppercase text-mist pt-gutter-xs' }, text);

  function fullPending(steps) {
    const mark = { pending: 'running…', done: 'done', reused: 'reused earlier result', failed: 'failed' };
    return [cardHeader('hourglass_top', 'WORKING', state.mode === 'live_llm' ? 'live model: up to about two minutes' : 'replay'),
      h('ul', { role: 'status', class: 'flex flex-col gap-1.5' }, Object.entries(steps).map(([kind, status]) =>
        h('li', { class: `font-body text-body-md ${status === 'failed' ? 'text-error' : 'text-mist'}` },
          h('span', { class: 'font-label text-label-lg text-cream' }, ACTIONS[kind].tool), ` — ${mark[status]}`))),
      h('div', { class: 'progress-indeterminate h-1 w-full rounded-full bg-white/[0.14]', 'aria-hidden': 'true' })];
  }

  function observedReadings(kpi, rca) {
    const ids = new Set((rca.result?.claims ?? []).filter((c) => c.claim_type === 'observation').flatMap((c) => c.evidence_ids));
    const channels = kpi.channels.filter((c) => groupChannels(kpi.channels).find((r) => r.channel === c.channel)?.ids.some((id) => ids.has(id)));
    return channels.length ? { ...kpi, channels } : null;
  }

  function fullCard(res, question, retry) {
    const { k, r, s, passages } = res;
    const rca = r.ok ? r.data : null;
    const failed = [['summarize_kpi_window', k], ['run_rca', r], ['search_o_ran_specs', s]].filter(([, p]) => !p.ok);
    const out = [cardHeader('cell_tower', 'FULL INVESTIGATION', rca ? `${rca.mode} · ${rca.served_model ?? 'no model reported'}` : 'RCA unavailable'),
      h('div', { class: 'flex flex-wrap gap-2' }, [['summarize_kpi_window', k], ['run_rca', r], ['search_o_ran_specs', s]].map(([tool, p]) =>
        h('span', { class: `rounded-full border px-3 py-1 font-label text-label-sm ${p.ok ? 'border-white/[0.16] text-cream' : 'border-error/60 text-error'}` },
          `${tool} · ${p.ok ? 'ok' : 'failed'} · ${fmtMs(p.activity?.elapsed_ms ?? 0)}`)))];

    if (rca) {
      const sum = causeSummary(rca);
      out.push(sectionLabel('Likely cause'),
        h('p', { class: 'font-headline text-headline-md text-cream text-balance' }, sum.tone === 'answer' ? sum.title : `${sum.title}`),
        h('p', { class: 'font-body text-body-md text-mist text-pretty' }, sum.body));
    }
    if (k.ok) {
      const seen = rca && observedReadings(k.data, rca);
      out.push(sectionLabel('What changed'),
        h('p', { class: 'font-body text-body-md text-cream' }, detectorLine(k.data.detector)),
        seen ? readingsTable(seen) : null,
        h('details', { class: 'text-mist' },
          h('summary', { class: 'font-label text-label-lg text-coral underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral rounded' }, `All ${groupChannels(k.data.channels).length} channels`),
          h('div', { class: 'pt-2' }, readingsTable(k.data))));
    }
    if (rca?.result?.claims?.length) {
      out.push(sectionLabel('Evidence behind the cause'), h('ul', { class: 'flex flex-col gap-2' }, rca.result.claims.map((claim) =>
        h('li', { class: 'rounded-lg bg-navy-deep/75 border border-white/[0.12] px-gutter-md py-3 flex flex-col gap-2' },
          h('p', { class: 'font-body text-body-md text-cream text-pretty' }, claim.text),
          h('div', { class: 'flex flex-wrap items-center gap-1.5' },
            h('span', { class: 'font-label text-label-sm uppercase text-mist mr-1' }, claim.claim_type.replace('_', ' ')),
            [...claim.evidence_ids].sort(byId).map((id) => chip(id, rca.citations.includes(id) ? () => openIncident(id) : null)))))));
    }
    if (rca && passages.length) {
      out.push(sectionLabel('Cited specification passages'), ...passages.map(({ id, data, error }) => {
        const citedBy = (rca.result?.claims ?? []).filter((c) => c.evidence_ids.includes(id)).map((c) => c.claim_id).join(', ');
        return data
          ? h('article', { class: 'rounded-lg bg-paper text-navy-deep p-gutter-md flex flex-col gap-2', 'aria-label': `Cited passage ${id}` },
            h('div', { class: 'flex items-center justify-between gap-2' },
              h('span', { class: 'font-title text-title-md text-navy-deep' }, `${id} · ${data.document_id} · ${data.clause}`),
              h('span', { class: 'font-label text-label-sm uppercase text-coral-ink shrink-0' }, `v${data.version}`)),
            h('p', { class: 'font-body text-body-md text-navy-deep whitespace-pre-wrap max-h-56 overflow-auto' }, data.text),
            h('p', { class: 'font-label text-label-sm text-navy/70' }, `Cited by claims ${citedBy}`))
          : h('p', { class: 'font-body text-body-md text-error', role: 'alert' }, `Could not load ${id}: ${error}`);
      }));
    }
    if (s.ok) out.push(sectionLabel(`Related passages for “${question}”`), ...searchCard(question, s.data).slice(1));

    failed.forEach(([tool, p]) => out.push(h('p', { class: 'font-body text-body-md text-error text-pretty', role: 'alert' }, `${tool} failed: ${p.error}`)));
    out.push(h('div', { class: 'flex flex-wrap items-center justify-between gap-gutter-md pt-gutter-xs' },
      failed.length ? h('button', { type: 'button', onclick: retry,
        class: 'inline-flex items-center gap-2 rounded-full border border-white/[0.16] text-cream px-gutter-lg py-2.5 font-label text-label-lg hover:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral' },
        icon('refresh', 'text-title-lg'), 'Retry failed steps') : h('span'),
      rca ? h('button', { type: 'button', id: 'open-incident', onclick: () => openIncident(),
        class: 'inline-flex items-center justify-center gap-2 rounded-full bg-primary text-on-primary px-gutter-lg py-2.5 font-label text-label-lg hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral' },
        'Open Incident RCA', icon('arrow_forward', 'text-title-lg')) : null));
    return out;
  }

  async function runFull(question) {
    if (state.busy.has('full')) return;
    state.lastQuestion = question;
    const card = addTurn('full', question);
    await executeFull(card, question);
  }

  async function executeFull(card, question) {
    const retry = () => executeFull(card, question);
    state.busy.add('full');
    card.className = `${CARD} border-coral/65`;
    const steps = { kpi: 'pending', rca: 'pending', search: 'pending' };
    const paint = () => card.replaceChildren(...fullPending(steps));
    paint();
    updateChrome();
    const step = async (kind, body, reused) => {
      if (reused) { steps[kind] = 'reused'; paint(); return { ok: true, data: reused, activity: { elapsed_ms: 0 } }; }
      const payload = await postTool(kind, body);
      steps[kind] = payload.ok ? 'done' : 'failed'; paint();
      return payload;
    };
    const ticket = state.ticket.ticket;
    const [k, r, s] = await Promise.all([
      step('kpi', { ticket }, state.kpi),
      step('rca', { ticket, mode: state.mode }, state.rca?.mode === state.mode ? state.rca : null),
      step('search', { query: question }, null),
    ]);
    if (k.ok) state.kpi = k.data;
    if (r.ok && r.data !== state.rca) { state.rca = r.data; state.citations.clear(); state.selected = null; }
    if (s.ok) state.search = { query: question, data: s.data };
    state.cards.kpi = state.cards.kpi ?? card; state.cards.rca = card;
    const passages = r.ok ? await Promise.all(r.data.citations.map((id) =>
      loadCitation(id).then((data) => ({ id, data }), (err) => ({ id, error: err.message })))) : [];
    state.busy.delete('full');
    const anyFailed = !(k.ok && r.ok && s.ok);
    card.className = `${CARD} ${anyFailed ? 'border-error/60' : 'border-coral/65'}`;
    card.replaceChildren(...fullCard({ k, r, s, passages }, question, retry));
    updateChrome();
    card.focus({ preventScroll: true });
    card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  // ---------- Incident RCA ----------
  async function openIncident(evidenceId) {
    showView('incident');
    const wanted = evidenceId ?? (state.selected ? null : state.rca.citations[0]);
    if (wanted) await selectCitation(wanted);
  }

  async function loadCitation(evidenceId) {
    if (state.citations.has(evidenceId)) return state.citations.get(evidenceId);
    const res = await fetch(`/api/citations/${encodeURIComponent(state.rca.run_id)}/${encodeURIComponent(evidenceId)}`);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail ? String(body.detail) : `Host returned ${res.status}`);
    state.citations.set(evidenceId, body);
    return body;
  }

  async function selectCitation(evidenceId) {
    state.selected = evidenceId; state.citationError = null;
    renderPassage();
    try {
      await loadCitation(evidenceId);
    } catch (err) {
      if (state.selected === evidenceId) state.citationError = err.message;
    }
    if (state.selected === evidenceId) renderPassage();
  }

  function highlightReadings(id) {
    document.querySelectorAll('#readings tr[data-ids]').forEach((row) => {
      const on = row.dataset.ids.split(' ').includes(id);
      row.classList.toggle('bg-coral/15', on);
      if (on) row.scrollIntoView({ block: 'nearest' });
    });
  }

  function renderIncident() {
    const rca = state.rca;
    if (!rca) return;
    $('#inc-ticket').textContent = state.ticket.ticket;
    $('#incident-heading').textContent = state.ticket.description || `Incident ${state.ticket.ticket}`;
    $('#inc-query').textContent = state.lastQuestion || ACTIONS.rca.label;

    $('#readings-state').textContent = state.kpi ? `KPI data: ${state.kpi.kpi_state}` : '';
    const det = rca.detector_prediction ?? state.kpi?.detector;
    const first = rca.result?.claims.find((c) => c.claim_type === 'observation');
    const lead = state.kpi && first && state.kpi.channels.find((c) => c.evidence_id === first.evidence_ids[0]);
    $('#readings').replaceChildren(
      lead ? h('div', {},
        h('p', { class: 'font-metric text-metric-lg-mobile sm:text-metric-lg text-cream tabular-nums' }, `${lead.channel} `,
          h('span', { class: 'text-coral' }, `${lead.statistic} ${fmtNum(lead.value)}`)),
        h('p', { class: 'font-label text-label-lg text-mist' }, `Evidence ${lead.evidence_id}`)) : null,
      state.kpi ? readingsTable(state.kpi) : h('div', { class: 'flex flex-col gap-gutter-sm' },
        h('p', { class: 'font-body text-body-md text-mist' }, 'Channel statistics are not loaded yet.'),
        h('div', {}, h('button', {
          type: 'button', class: 'rounded-full border border-white/[0.16] text-cream px-gutter-lg py-2 font-label text-label-lg hover:bg-white/[0.08] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral',
          onclick: async (e) => { e.target.disabled = true; await runAction('kpi'); renderIncident(); },
        }, 'Load readings'))),
      h('div', { class: 'rounded-lg bg-cream text-navy-deep p-gutter-md flex flex-col gap-1' },
        h('span', { class: 'font-label text-label-sm uppercase text-navy/75' }, 'Detector'),
        h('p', { class: 'font-title text-title-md text-coral-ink' }, det ? (det.predicted_label ?? `status ${det.status}`) : 'No detector result returned')));

    const sum = causeSummary(rca);
    const specIds = new Set(rca.citations);
    const claims = rca.result?.claims ?? [];
    $('#cause').replaceChildren(
      h('h3', { class: 'font-headline text-headline-lg text-cream text-balance' }, sum.title),
      sum.tone !== 'answer' ? h('p', { class: 'font-body text-body-md text-mist text-pretty' }, sum.body) : null,
      h('div', { class: 'flex flex-col gap-gutter-sm' }, claims.map((claim) =>
        h('div', { class: 'rounded-lg bg-navy-deep/75 border border-white/[0.12] px-gutter-md py-3 flex flex-col gap-2' },
          h('p', { class: 'font-body text-body-md text-cream text-pretty' }, claim.text),
          h('div', { class: 'flex flex-wrap items-center gap-1.5' },
            h('span', { class: 'font-label text-label-sm uppercase text-mist mr-1' }, claim.claim_type.replace('_', ' ')),
            [...claim.evidence_ids].sort(byId).map((id) => {
              const isSpec = specIds.has(id);
              return h('button', {
                type: 'button', 'data-evidence': id,
                class: 'evidence-chip rounded-full bg-navy-deep border border-coral/70 text-coral px-3 py-1 font-label text-label-md transition-colors hover:bg-coral/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral',
                'aria-label': isSpec ? `Open citation ${id}` : `Highlight reading ${id}`,
                onclick: () => (isSpec ? selectCitation(id) : highlightReadings(id)),
              }, id);
            }))))),
      h('div', { class: 'rounded-lg bg-navy/65 border border-white/[0.16] p-gutter-md flex flex-col gap-1' },
        h('span', { class: 'font-label text-label-sm uppercase text-mist' }, 'RUN'),
        h('p', { class: 'font-body text-body-md text-cream break-all' }, `${rca.mode} · ${rca.served_model ?? 'no model reported'}`),
        h('p', { class: 'font-label text-label-sm text-mist break-all' }, `run ${rca.run_id}`),
        rca.timings?.total != null ? h('p', { class: 'font-label text-label-sm text-mist' }, `service time ${fmtMs(Math.round(rca.timings.total * 1000))}`) : null));

    const checks = rca.structural_checks ?? [];
    const passed = checks.filter((c) => c.endsWith(':passed')).length;
    const reasons = rca.result?.uncertainty_reasons ?? [];
    $('#checks-text').textContent = `${passed} of ${checks.length} structural checks passed.${reasons.length ? ` Uncertainty: ${reasons.join('; ')}` : ''}`;
    renderPassage();
  }

  function renderPassage() {
    const rca = state.rca;
    if (!rca) return;
    const buttons = rca.citations.map((id) => h('button', {
      type: 'button', 'aria-pressed': String(state.selected === id), onclick: () => selectCitation(id),
      class: `rounded-full border px-3 py-1 font-label text-label-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-coral ${
        state.selected === id ? 'bg-white/[0.14] border-coral text-cream' : 'bg-navy-deep border-coral/70 text-coral hover:bg-coral/15'}`,
    }, id));
    const cited = state.citations.get(state.selected);
    let body;
    if (!rca.citations.length) {
      body = h('p', { class: 'font-body text-body-md text-mist' }, 'This run cited no specification passages.');
    } else if (!state.selected) {
      body = h('p', { class: 'font-body text-body-md text-mist' }, 'Select a citation to read the exact passage the run used.');
    } else if (state.citationError) {
      body = h('div', { class: 'flex flex-col gap-gutter-sm', role: 'alert' },
        h('p', { class: 'font-body text-body-md text-error' }, `Could not load ${state.selected}: ${state.citationError}`),
        h('div', {}, h('button', {
          type: 'button', onclick: () => selectCitation(state.selected),
          class: 'rounded-full border border-white/[0.16] text-cream px-gutter-lg py-2 font-label text-label-lg hover:bg-white/[0.08]',
        }, 'Retry')));
    } else if (!cited) {
      body = h('p', { role: 'status', class: 'font-body text-body-md text-mist' }, `Loading ${state.selected}…`);
    } else {
      body = h('article', { class: 'rounded-lg bg-paper text-navy-deep p-gutter-lg flex flex-col gap-3', 'aria-label': `Citation ${cited.evidence_id}` },
        h('div', { class: 'flex items-center justify-between gap-2' },
          h('span', { class: 'font-title text-title-md text-navy-deep' }, `${cited.document_id} · ${cited.clause}`),
          h('span', { class: 'font-label text-label-sm uppercase text-coral-ink shrink-0' }, `v${cited.version}`)),
        h('p', { class: 'font-body text-body-md text-navy-deep whitespace-pre-wrap max-h-96 overflow-auto' }, cited.text),
        h('p', { class: 'font-label text-label-sm text-navy/70 break-all' }, `Evidence ${cited.evidence_id} · run ${cited.run_id}`));
    }
    $('#passage').replaceChildren(
      h('div', { class: 'flex flex-wrap gap-2', role: 'group', 'aria-label': 'Citations in this run' }, buttons), body);
  }

  // ---------- Tool activity ----------
  function renderActivity() {
    $('#activity-count').textContent = `(${state.activity.length})`;
    const rows = state.activity.map((a) => h('tr', { class: 'border-t border-white/[0.08] align-top' },
      h('td', { class: 'py-2 pr-3 font-label text-label-sm text-mist tabular-nums whitespace-nowrap' }, a.at),
      h('td', { class: 'py-2 pr-3 font-label text-label-lg text-cream whitespace-nowrap' }, a.tool),
      h('td', { class: 'py-2 pr-3 font-mono text-label-sm text-mist break-all' }, JSON.stringify(a.input)),
      h('td', { class: `py-2 pr-3 font-body text-label-lg ${a.ok ? 'text-cream' : 'text-error'}` }, a.outcome),
      h('td', { class: 'py-2 font-label text-label-lg text-cream tabular-nums whitespace-nowrap text-right' }, fmtMs(a.elapsed_ms))));
    $('#activity-body').replaceChildren(rows.length
      ? h('table', { class: 'w-full text-left' },
        h('caption', { class: 'sr-only' }, 'Tool calls made by the host'),
        h('thead', {}, h('tr', {}, ['Time', 'Tool', 'Input', 'Outcome', 'Elapsed'].map((t, i) =>
          h('th', { scope: 'col', class: `pb-2 pr-3 font-label text-label-sm uppercase text-mist ${i === 4 ? 'text-right' : ''}` }, t)))),
        h('tbody', {}, rows))
      : h('p', { class: 'font-body text-body-md text-mist' }, 'No tool calls yet.'));
  }

  // ---------- wiring ----------
  function init() {
    document.querySelectorAll('.nav-pill').forEach((btn) => btn.addEventListener('click', async () => {
      if (btn.dataset.nav === 'incident' && !state.rca) {
        // No result yet: run the RCA (in the selected mode), then open the detail view.
        showView('ask');
        await runAction('rca');
        if (state.rca) showView('incident');
        return;
      }
      showView(btn.dataset.nav);
    }));
    $('#btn-kpi').addEventListener('click', () => runAction('kpi'));
    $('#btn-rca').addEventListener('click', () => runAction('rca'));
    for (const [id, mode] of [['#mode-live', 'live_llm'], ['#mode-replay', 'replay']]) {
      $(id).addEventListener('click', () => { state.mode = mode; updateChrome(); });
    }
    $('#btn-back').addEventListener('click', () => showView('ask'));
    $('#btn-search').addEventListener('click', () => { showView('ask'); $('#spec-query').focus(); });

    const input = $('#spec-query');
    const hint = $('#query-hint');
    const takeQuestion = (message) => {
      const text = input.value.trim();
      if (!text) {
        hint.textContent = message;
        hint.classList.remove('hidden');
        input.focus();
        return null;
      }
      hint.classList.add('hidden');
      input.value = '';
      return text;
    };
    $('#search-form').addEventListener('submit', (event) => {
      event.preventDefault();
      const question = takeQuestion('Type a question first, for example: What points to interference?');
      if (question) runFull(question);
    });
    $('#search-only').addEventListener('click', () => {
      const query = takeQuestion('Enter a clause, KPI name, or fault type to search the specifications.');
      if (query) runAction('search', query);
    });
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); $('#search-form').requestSubmit(); }
    });
    window.addEventListener('hashchange', () => showView(currentView()));

    renderActivity();
    updateChrome();
    if (location.hash === '#/incident') location.hash = '#/';  // no RCA result yet after a reload
    showView('ask', { focus: false });

    fetch('/api/ticket').then((r) => r.json()).then((t) => {
      state.ticket = t;
      $('#ticket-chip').textContent = t.description ? `${t.ticket} · ${t.description}` : t.ticket;
    }).catch(() => { /* the chip keeps the default ticket id */ });
  }
  init();
})();
