/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Node-only persistent store backed by `candidate/black-box/handover.json`
 * and `candidate/black-box/handover.md`.
 */

const IS_NODE = typeof process !== 'undefined' && !!process.versions?.node;
let _node = null;

async function node() {
  if (!IS_NODE) return null;
  if (_node) return _node;
  const fsMod = 'node:fs';
  const urlMod = 'node:url';
  const [{ default: fs }, { fileURLToPath }] = await Promise.all([
    import(/* @vite-ignore */ fsMod),
    import(/* @vite-ignore */ urlMod),
  ]);
  _node = {
    fs,
    jsonPath: fileURLToPath(new URL('./handover.json', import.meta.url)),
    mdPath: fileURLToPath(new URL('./handover.md', import.meta.url)),
  };
  return _node;
}

export const BLACK_BOX_STATUS = {
  implemented: true,
  message: 'Level 2 Black Box handover active (backed by candidate/black-box/handover.json and handover.md).',
};

async function readEntries() {
  const ctx = await node();
  if (!ctx) return [];
  if (!ctx.fs.existsSync(ctx.jsonPath)) return [];
  const raw = ctx.fs.readFileSync(ctx.jsonPath, 'utf8');
  const parsed = JSON.parse(raw);
  return Array.isArray(parsed) ? parsed : [];
}

async function writeEntries(entries) {
  const ctx = await node();
  if (!ctx) return false;
  ctx.fs.writeFileSync(ctx.jsonPath, `${JSON.stringify(entries, null, 2)}\n`, 'utf8');
  return true;
}

function matchesText(value, needle) {
  return typeof value === 'string' && value.toLowerCase().includes(needle);
}

/**
 * Save or update an engineering handover entry in `handover.json`.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object' || !entry.id || !entry.claim) {
    return {
      ok: false,
      implemented: true,
      message: 'Entry must be an object containing at least "id" and "claim".',
    };
  }

  const normalized = {
    id: String(entry.id),
    source: entry.source ?? 'manual',
    claim: String(entry.claim),
    status: entry.status ?? 'unverified',
    evidence: entry.evidence ?? '',
    citations: Array.isArray(entry.citations) ? entry.citations : [],
    supersededBy: entry.supersededBy ?? null,
    scenarios: Array.isArray(entry.scenarios) ? entry.scenarios : [],
    tags: Array.isArray(entry.tags) ? entry.tags : [],
  };

  const entries = await readEntries();
  const idx = entries.findIndex((e) => e.id === normalized.id);
  if (idx >= 0) {
    entries[idx] = normalized;
  } else {
    entries.push(normalized);
  }
  await writeEntries(entries);

  return {
    ok: true,
    implemented: true,
    entry: normalized,
    count: entries.length,
  };
}

/**
 * List all stored handover entries.
 */
export async function listEntries() {
  const entries = await readEntries();
  return {
    ok: true,
    implemented: true,
    entries,
    count: entries.length,
  };
}

/**
 * Query handover entries by tag, file, scenario, and/or status.
 * @param {{ tag?: string, file?: string, scenario?: string, status?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const entries = await readEntries();
  const tagQ = typeof query.tag === 'string' ? query.tag.trim().toLowerCase() : '';
  const fileQ = typeof query.file === 'string' ? query.file.trim().toLowerCase() : '';
  const scenarioQ = typeof query.scenario === 'string' ? query.scenario.trim().toLowerCase() : '';
  const statusQ = typeof query.status === 'string' ? query.status.trim().toLowerCase() : '';

  const filtered = entries.filter((entry) => {
    if (statusQ) {
      const st = String(entry.status || '').toLowerCase();
      if (st !== statusQ && !st.includes(statusQ)) return false;
    }
    if (tagQ) {
      const tags = Array.isArray(entry.tags) ? entry.tags : [];
      if (!tags.some((t) => String(t).toLowerCase() === tagQ)) return false;
    }
    if (fileQ) {
      const citations = Array.isArray(entry.citations) ? entry.citations : [];
      const inCitations = citations.some((c) => matchesText(c, fileQ));
      const inSource = matchesText(entry.source, fileQ);
      const inEvidence = matchesText(entry.evidence, fileQ);
      if (!inCitations && !inSource && !inEvidence) return false;
    }
    if (scenarioQ) {
      const scenarios = Array.isArray(entry.scenarios) ? entry.scenarios : [];
      const tags = Array.isArray(entry.tags) ? entry.tags : [];
      const inScenarios = scenarios.some((s) => String(s).toLowerCase() === scenarioQ);
      const inTags = tags.some((t) => String(t).toLowerCase() === scenarioQ);
      const inText = matchesText(entry.claim, scenarioQ) || matchesText(entry.evidence, scenarioQ);
      if (!inScenarios && !inTags && !inText) return false;
    }
    return true;
  });

  return {
    ok: true,
    implemented: true,
    entries: filtered,
    count: filtered.length,
  };
}

/**
 * Export a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const entries = await readEntries();
  const byStatus = {};
  for (const e of entries) {
    const k = e.status || 'unknown';
    byStatus[k] = (byStatus[k] || 0) + 1;
  }

  const ctx = await node();
  const markdown = ctx && ctx.fs.existsSync(ctx.mdPath)
    ? ctx.fs.readFileSync(ctx.mdPath, 'utf8')
    : null;

  return {
    ok: true,
    implemented: true,
    summary: {
      totalEntries: entries.length,
      countsByStatus: byStatus,
      verified: entries.filter((e) => e.status === 'verified'),
      resolved: entries.filter((e) => e.status === 'resolved'),
      outdated: entries.filter((e) => e.status === 'outdated'),
      contradictedOrFalse: entries.filter(
        (e) => e.status === 'false' || String(e.status).includes('contradict')
      ),
      unverified: entries.filter((e) => e.status === 'unverified'),
    },
    markdown,
    entries,
  };
}
