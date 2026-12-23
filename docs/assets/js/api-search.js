// ── API search: exact + similar (fuzzy) search over every public symbol ──
  (() => {
    const overlay = document.getElementById('search-overlay');
    const input = document.getElementById('search-input');
    const resultsBox = document.getElementById('search-results');
    const statEl = document.getElementById('search-stat');
    const openBtn = document.getElementById('api-search-open');
    const modeExact = document.getElementById('mode-exact');
    const modeSimilar = document.getElementById('mode-similar');
    if (!overlay || !input || !resultsBox) return;

    let records = null;          // the full index
    let mode = 'exact';          // 'exact' | 'similar'
    let selected = -1;           // keyboard navigation row

    // ── load the index on first open ────────────────────────────────
    function load() {
      if (records) return;
      const probe = () => { records = window.HmbSearchIndex || null; run(); };
      if (window.HmbSearchIndex) { records = window.HmbSearchIndex; return; }
      const s = document.createElement('script');
      s.src = 'assets/data/search-index.js';
      s.onload = probe;
      s.onerror = () => { records = []; run(); };
      document.head.appendChild(s);
    }

    // ── helpers ──────────────────────────────────────────────────────
    const esc = (v) => String(v).replace(/[&<>"']/g, (c) =>
      ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);

    // tokenise CamelCase / snake_case into lower-case words
    function tokens(name) {
      return String(name)
        .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
        .replace(/[_\-.]+/g, ' ')
        .toLowerCase().split(/\s+/).filter(Boolean);
    }

    // classic fuzzy subsequence score for 'similar' mode (Google-like):
    // every query char must appear in order; tighter matches score higher.
    function fuzzyScore(query, target) {
      if (!query) return 0;
      const t = target.toLowerCase();
      let qi = 0, score = 0, streak = 0, last = -2;
      for (let i = 0; i < t.length && qi < query.length; i++) {
        if (t[i] === query[qi]) {
          streak = (last === i - 1) ? streak + 1 : 1;
          score += 1 + (streak - 1) * 0.8 + (i === 0 || /[^a-z0-9]/.test(t[i-1]) ? 0.6 : 0);
          last = i; qi++;
        }
      }
      if (qi < query.length) return 0;       // not all chars matched
      score += (query.length / t.length) * 2; // shorter targets rank higher
      return score;
    }

    // word-level similarity: query words against record words (name + docstring)
    function similarScore(query, rec) {
      const qWords = query.toLowerCase().split(/\s+/).filter(Boolean);
      if (!qWords.length) return 0;
      const nameWords = tokens(rec.symbol).concat(tokens(rec.module));
      const hay = (rec.summary + ' ' + rec.returns + ' ' +
                   (rec.params || []).map(p => p.name + ' ' + (p.desc || '')).join(' ')).toLowerCase();
      let total = 0;
      for (const q of qWords) {
        let best = 0;
        for (const w of nameWords) {                       // name-word hits rank first
          if (w === q) best = Math.max(best, 10);
          else if (w.startsWith(q) || q.startsWith(w)) best = Math.max(best, 7);
          else if (w.includes(q) && q.length >= 3) best = Math.max(best, 5);
        }
        if (!best) {
          const pos = hay.indexOf(q);
          if (pos !== -1) best = q.length >= 4 ? 3 : 1;     // docstring hit
          else best = fuzzyScore(q, rec.symbol) ? 2 : 0;   // fuzzy fallback
        }
        total += best;
      }
      return total;
    }

    // exact mode: every query word must occur (as substring) in name or docstring
    function exactMatch(query, rec) {
      const qWords = query.toLowerCase().split(/\s+/).filter(Boolean);
      if (!qWords.length) return false;
      const name = (rec.symbol + ' ' + rec.module).toLowerCase();
      const hay = (rec.summary + ' ' + rec.returns + ' ' +
                   (rec.params || []).map(p => p.name + ' ' + (p.desc || '')).join(' ') + ' ' + name).toLowerCase();
      return qWords.every((w) => hay.includes(w));
    }

    // ── search + render ─────────────────────────────────────────────
    function run() {
      if (!records) { resultsBox.innerHTML = '<div class="search-empty">Loading the search index…</div>'; return; }
      const query = input.value.trim();
      const qWords = query.toLowerCase().split(/\s+/).filter(Boolean);
      if (!qWords.length) {
        resultsBox.innerHTML = '<div class="search-empty">Type to search <b>' + records.length +
          '</b> public symbols across the 56 modules — names, docstrings, parameters, and examples.</div>';
        if (statEl) statEl.textContent = '';
        return;
      }
      let hits = [];
      if (mode === 'exact') {
        hits = records.filter((r) => exactMatch(query, r))
          .map((r) => ({ r, s: 1 }))
          .map(({r}) => ({ r, s: similarScore(query, r) })); // rank exact hits too
      } else {
        hits = records
          .map((r) => ({ r, s: similarScore(query, r) }))
          .filter((h) => h.s > 0);
      }
      hits.sort((a, b) => b.s - a.s);
      selected = -1;
      if (statEl) statEl.textContent = hits.length + (hits.length === 1 ? ' match' : ' matches') + ' · ' + mode + ' mode';
      if (!hits.length) {
        resultsBox.innerHTML = '<div class="search-empty">No results for “' + esc(query) + '”.<br>' +
          'Try <b>Similar</b> mode for fuzzy matching, or search the web:</div>' +
          webFallbackRow(query);
        return;
      }
      const limit = Math.min(hits.length, 25);
      const html = [];
      for (let i = 0; i < limit; i++) html.push(recordCard(hits[i].r, hits[i].s, qWords, i));
      resultsBox.innerHTML = html.join('');
      wireCards();
    }

    function mark(text, qWords) {
      let out = esc(text);
      for (const w of qWords) {
        if (w.length < 2) continue;
        out = out.replace(new RegExp('(' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'gi'), '<mark>$1</mark>');
      }
      return out;
    }

    function recordCard(rec, score, qWords) {
      const sig = esc(rec.signature).length > 150 ? esc(rec.signature).slice(0, 148) + '…' : esc(rec.signature);
      let params = '';
      if (rec.params && rec.params.length) {
        const rows = rec.params.slice(0, 12).map((p) =>
          '<tr><td>' + mark(p.name, qWords) + '</td><td>' + esc(p.type || '') + '</td><td>' + esc((p.desc || '').slice(0, 110)) + '</td></tr>').join('');
        params = '<div class="sr-section-label">Inputs (parameters)</div>' +
          '<div style="overflow-x:auto"><table class="sr-params"><tr><th>Name</th><th>Type</th><th>Description</th></tr>' + rows + '</table></div>';
      }
      const example = rec.example
        ? '<div class="sr-section-label">Example — how to use (from the docstring)</div>' +
          '<pre class="sr-example">' + esc(rec.example) + '</pre>'
        : '';
      const returns = rec.returns
        ? '<div class="sr-section-label">Output (returns)</div><div class="sr-returns">' + mark(rec.returns, qWords) + '</div>'
        : '';
      const summaryLine = rec.summary ? '<span class="sr-summary">' + mark(rec.summary.slice(0, 160), qWords) + '</span>' : '';
      const actions = actionsRow(rec);
      return (
        '<div class="sr-record" data-index="' + rec.symbol + '">' +
          '<button type="button" class="sr-head" aria-expanded="false">' +
            '<span class="sr-caret">▸</span>' +
            '<span class="sr-kind ' + rec.kind + '">' + rec.kind + '</span>' +
            '<span class="sr-title">' + mark(rec.symbol, qWords) + '</span>' +
            '<span class="sr-module">' + esc(rec.module) + '</span>' +
          '</button>' +
          '<span class="sr-subrow">' + summaryLine +
            '<span class="sr-score">relevance ' + (Math.round(score * 10) / 10) + ' · ' + esc(rec.file) + '</span></span>' +
          '<div class="sr-body">' +
            '<div class="sr-section-label">Signature</div>' +
            '<pre class="sr-signature">' + sig + '</pre>' +
            params + returns + example + actions +
          '</div>' +
        '</div>');
    }

    // ── web + AI search per record (GMM-style assist row) ────────────
    const AI_ENGINES = [
      { name: 'ChatGPT',   color: '#10a37f', url: 'https://chatgpt.com/?q=' },
      { name: 'Claude',   color: '#d97757', url: 'https://claude.ai/new?q=' },
      { name: 'Gemini',   color: '#4285f4', url: 'https://gemini.google.com/app?q=' },
      { name: 'Copilot',  color: '#0078d4', url: 'https://copilot.microsoft.com/?q=' },
      { name: 'Perplexity', color: '#20808d', url: 'https://www.perplexity.ai/search?q=' },
      { name: 'Grok',     color: '#7c3aed', url: 'https://grok.com/?q=' },
      { name: 'DeepSeek', color: '#4d6bfe', url: 'https://chat.deepseek.com/?q=' },
    ];
    const WEB_ENGINES = [
      { name: 'Google',   color: '#4285f4', url: 'https://www.google.com/search?q=' },
      { name: 'DuckDuckGo', color: '#de5833', url: 'https://duckduckgo.com/?q=' },
      { name: 'Bing',     color: '#008373', url: 'https://www.bing.com/search?q=' },
      { name: 'YouTube',  color: '#ff0000', url: 'https://www.youtube.com/results?search_query=' },
      { name: 'Scholar',  color: '#4285f4', url: 'https://scholar.google.com/scholar?q=' },
      { name: 'StackOverflow', color: '#f48024', url: 'https://stackoverflow.com/search?q=' },
      { name: 'GitHub',   color: '#24292f', url: 'https://github.com/search?q=' },
      { name: 'Wikipedia', color: '#54595d', url: 'https://en.wikipedia.org/w/index.php?search=' },
    ];

    function engineRow(engines, text) {
      return engines.map((e) =>
        '<a class="sr-btn" href="' + e.url + encodeURIComponent(text) + '" target="_blank" rel="noopener" title="' + e.name + ': ' + esc(text).slice(0, 60) + '…">' +
        '<span class="sr-dot" style="background:' + e.color + '"></span>' + e.name + '</a>').join('');
    }

    function actionsRow(rec) {
      const context = 'HMB Helpers Package ' + rec.kind + ' ' + rec.symbol + ' from module HMB.' + rec.module;
      const aiText = 'Explain the ' + rec.kind + ' ' + rec.symbol + ' from the HMB Helpers Package (Python, module HMB.' + rec.module + '): its purpose, parameters, return value, when to use it, and a short runnable example.';
      const webText = 'HMB Helpers Package ' + rec.symbol + ' HMB.' + rec.module + ' Python';
      const copyId = 'copy-' + rec.symbol.replace(/\W/g, '_');
      const copyText = (rec.example || rec.signature);
      return (
        '<div class="sr-actions">' +
          '<a class="sr-btn sr-doc" href="' + rec.url + '" target="_blank" rel="noopener">📚 Full API docs</a>' +
          '<button type="button" class="sr-btn sr-copy" data-copy="' + esc(copyText) + '" title="Copy the example code">' +
            '⧉ Copy example</button>' +
          '<span class="sep"></span>' +
        '</div>' +
        '<div class="sr-actions" style="margin-top:0.3rem">' +
          '<span class="sr-ai-label">AI&nbsp;models</span>' + engineRow(AI_ENGINES, aiText) +
        '</div>' +
        '<div class="sr-actions" style="margin-top:0.3rem">' +
          '<span class="sr-ai-label">Web&nbsp;search</span>' + engineRow(WEB_ENGINES, webText) +
        '</div>');
    }

    function webFallbackRow(query) {
      return '<div class="sr-actions" style="padding:0.6rem 1rem">' +
        '<span class="sr-ai-label">Web&nbsp;search</span>' + engineRow(WEB_ENGINES, 'HMB Helpers Package ' + query) +
        '<span class="sep"></span>' +
        '<span class="sr-ai-label" style="margin-left:0.5rem">AI&nbsp;models</span>' + engineRow(AI_ENGINES, 'HMB Helpers Package Python: ' + query) +
        '</div>';
    }

    // ── wiring ──────────────────────────────────────────────────────
    function wireCards() {
      resultsBox.querySelectorAll('.sr-head').forEach((head) => {
        head.addEventListener('click', () => toggle(head.parentElement, head));
      });
      resultsBox.querySelectorAll('.sr-copy').forEach((btn) => {
        btn.addEventListener('click', () => {
          const text = btn.getAttribute('data-copy') || '';
          if (navigator.clipboard) { navigator.clipboard.writeText(text); }
          btn.textContent = '✓ Copied';
          setTimeout(() => { btn.textContent = '⧉ Copy example'; }, 1600);
        });
      });
    }

    function toggle(record, head) {
      const open = record.classList.toggle('open');
      head.setAttribute('aria-expanded', open ? 'true' : 'false');
    }

    function open() {
      overlay.classList.add('active');
      input.value = '';
      input.focus();
      load();
      run();
    }
    function close() {
      overlay.classList.remove('active');
      if (openBtn) openBtn.focus();
    }

    if (openBtn) openBtn.addEventListener('click', open);
    const docsLink = document.getElementById('docs-search-link');
    if (docsLink) docsLink.addEventListener('click', (e) => { e.preventDefault(); open(); });
    overlay.addEventListener('click', (e) => { if (e.target === overlay) close(); });
    input.addEventListener('input', run);
    input.addEventListener('keydown', (e) => {
      const rows = resultsBox.querySelectorAll('.sr-record');
      if (e.key === 'ArrowDown' && rows.length) {
        e.preventDefault();
        if (selected >= 0) rows[selected].querySelector('.sr-head').classList.remove('selected');
        selected = Math.min(selected + 1, rows.length - 1);
        rows[selected].querySelector('.sr-head').classList.add('selected');
        rows[selected].scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'ArrowUp' && rows.length) {
        e.preventDefault();
        if (selected >= 0) rows[selected].querySelector('.sr-head').classList.remove('selected');
        selected = Math.max(selected - 1, 0);
        rows[selected].querySelector('.sr-head').classList.add('selected');
        rows[selected].scrollIntoView({ block: 'nearest' });
      } else if (e.key === 'Enter') {
        const rows2 = resultsBox.querySelectorAll('.sr-record');
        const row = (selected >= 0 && selected < rows2.length) ? rows2[selected] : rows2[0];
        if (row) { const head = row.querySelector('.sr-head'); if (!row.classList.contains('open')) toggle(row, head); }
      }
    });
    document.addEventListener('keydown', (e) => {
      const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement && document.activeElement.tagName);
      if (e.key === 'Escape' && overlay.classList.contains('active')) { e.preventDefault(); close(); }
      if ((e.key === '/' || (e.key === 'k' && (e.ctrlKey || e.metaKey))) && !typing && !overlay.classList.contains('active')) {
        e.preventDefault(); open();
      }
    });

    function setMode(next) {
      mode = next;
      modeExact.classList.toggle('active', next === 'exact');
      modeSimilar.classList.toggle('active', next === 'similar');
      modeExact.setAttribute('aria-pressed', next === 'exact' ? 'true' : 'false');
      modeSimilar.setAttribute('aria-pressed', next === 'similar' ? 'true' : 'false');
      run();
    }
    if (modeExact) modeExact.addEventListener('click', () => setMode('exact'));
    if (modeSimilar) modeSimilar.addEventListener('click', () => setMode('similar'));
  })();

