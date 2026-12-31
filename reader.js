// Markdown subset for the pinned research reports. Raw HTML is always text.
(() => {
  'use strict';

  const escape = s => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;').replaceAll('"', '&quot;').replaceAll("'", '&#39;');

  function destination(source, path, revision) {
    // Resolve against the repository tree, not the URL of the Pages dashboard.
    if (/[\s\\\u0000-\u001f]|^\/\//.test(source)) return null;
    try {
      if (/^https?:\/\//i.test(source)) return new URL(source).href;
      if (/^[a-z][\w+.-]*:/i.test(source)) return null;
      const file = new URL(source, 'https://repo.invalid/docs/' + path);
      if (file.pathname.startsWith('/docs/')) {
        const name = file.pathname.slice(6);
        if (/\.md$/i.test(name)) return '#report/' + name + (file.hash ? '~' + file.hash.slice(1) : '');
        if (/\.(csv|json)$/i.test(name)) return '#data/' + name;
      }
      const ref = /^[0-9a-f]{7,40}$/i.test(revision) ? revision : 'main';
      return 'https://github.com/cody-raves/Ring-Console/blob/' + ref + file.pathname + file.hash;
    } catch {
      return null;
    }
  }

  function inline(text, path, revision) {
    // Match on the original source only; never run formatting over HTML.
    const tokens = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^\s*][^*]*?)\*|!?\[([^\]]+)\]\(([^)\s]+)\)/g;
    let result = '', cursor = 0;
    for (const token of text.matchAll(tokens)) {
      const [raw, code, bold, italic, label, source] = token;
      result += escape(text.slice(cursor, token.index));
      if (code) result += '<code>' + escape(code) + '</code>';
      else if (bold) result += '<strong>' + inline(bold, path, revision) + '</strong>';
      else if (italic) result += '<em>' + inline(italic, path, revision) + '</em>';
      else {
        // The archive indexes figures but does not bundle them. Link to the
        // original file without automatically loading remote content.
        const href = destination(source, path, revision);
        const name = escape((raw.startsWith('!') ? 'Figure: ' : '') + label);
        result += href ? '<a href="' + escape(href) + '">' + name + '</a>' : name;
      }
      cursor = token.index + raw.length;
    }
    return result + escape(text.slice(cursor));
  }

  // As on GitHub, punctuation is removed, spaces become individual hyphens,
  // and repeated headings gain a numeric suffix (including existing suffixes).
  function uniqueId(title, used) {
    const base = title.toLowerCase().replace(/[^\p{L}\p{M}\p{N}_ -]/gu, '').replaceAll(' ', '-');
    let id = base, n = 0;
    while (used.has(id)) id = base + '-' + (++n);
    used.add(id);
    return id;
  }

  const heading = /^ {0,3}(#{1,6})\s+(.+?)\s*$/;
  const fence = /^ {0,3}(```+|~~~+)/;
  const item = /^ {0,3}(?:[-*+]|(\d{1,9})[.)])\s+(.+)/;
  const indent = /^(?: {4}|\t)/;
  const cells = line => line.trim().replace(/^\||\|$/g, '').split(/(?<!\\)\|/).map(cell => cell.trim().replaceAll('\\|', '|'));
  const tableStart = (lines, i) => lines[i].includes('|') && lines[i + 1]?.includes('|') &&
    cells(lines[i + 1]).every(cell => /^:?-+:?$/.test(cell));

  // Share block parsing with the contents list so a heading in a code
  // example cannot change the IDs of later sections.
  function* blocks(text) {
    const lines = text.replace(/\r\n?/g, '\n').split('\n');
    const used = new Set();
    const continuation = i => lines[i]?.trim() && !heading.test(lines[i]) && !fence.test(lines[i]) &&
      !item.test(lines[i]) && !tableStart(lines, i);
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      const match = heading.exec(line);
      if (match) {
        const label = match[2].replace(/\s+#+$/, '');
        const title = label.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/[*`]/g, '');
        yield {level: match[1].length, title, id: uniqueId(title, used)};
        i++;
        continue;
      }
      const marker = fence.exec(line)?.[1];
      if (marker) {
        const start = ++i;
        while (i < lines.length && !lines[i].trim().startsWith(marker)) i++;
        yield {code: lines.slice(start, i).join('\n')};
        i++;
      } else if (indent.test(line)) {
        const code = [];
        while (indent.test(lines[i])) code.push(lines[i++].replace(indent, ''));
        yield {code: code.join('\n')};
      } else if (tableStart(lines, i)) {
        // Header and body specify width: a few source divider rows are short.
        const headers = cells(line), rows = [];
        i += 2;
        while (lines[i]?.includes('|') && !heading.test(lines[i])) rows.push(cells(lines[i++]));
        yield {headers, rows};
      } else if (item.test(line)) {
        const start = item.exec(line)[1], items = [];
        while (i < lines.length) {
          const next = item.exec(lines[i]);
          if (!next || Boolean(next[1]) !== Boolean(start)) break;
          i++;
          const parts = [next[2]];
          while (continuation(i)) parts.push(lines[i++].trim());
          items.push(parts.join(' '));
        }
        yield {start, items};
      } else {
        const start = i++;
        while (continuation(i)) i++;
        yield {paragraph: lines.slice(start, i).join(' ')};
      }
    }
  }

  window.headingsFor = text => Array.from(blocks(text)).filter(block => block.level >= 2);
  window.tableCount = text => Array.from(blocks(text)).filter(block => block.headers).length;

  window.readReport = (path, text, revision) => {
    const format = s => inline(s, path, revision);
    const html = [];
    for (const block of blocks(text)) {
      const {level, title, id, code, headers, rows, items, start} = block;
      if (level) {
        html.push('<h' + level + ' id="' + escape(id) + '">' + escape(title) + '</h' + level + '>');
      } else if (code !== undefined) {
        html.push('<pre><code>' + escape(code) + '</code></pre>');
      } else if (headers) {
        html.push('<div class="table-scroll"><table><thead><tr>');
        for (const cell of headers) html.push('<th scope="col">' + format(cell) + '</th>');
        html.push('</tr></thead><tbody>');
        for (const row of rows) {
          html.push('<tr>');
          for (const cell of row) html.push('<td>' + format(cell) + '</td>');
          html.push('</tr>');
        }
        html.push('</tbody></table></div>');
      } else if (items) {
        html.push(!start ? '<ul>' : start === '1' ? '<ol>' : '<ol start="' + start + '">');
        for (const value of items) html.push('<li>' + format(value) + '</li>');
        html.push(start ? '</ol>' : '</ul>');
      } else {
        html.push('<p>' + format(block.paragraph) + '</p>');
      }
    }
    return html.join('\n');
  };
})();
