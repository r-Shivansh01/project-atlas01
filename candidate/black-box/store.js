/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Node-only persistent store backed by `candidate/black-box/handover.json`
 * and `candidate/black-box/handover.md`.
 */

import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const HANDOVER_JSON_URL = new URL('./handover.json', import.meta.url);
const HANDOVER_MD_URL = new URL('./handover.md', import.meta.url);
const HANDOVER_JSON_PATH = fileURLToPath(HANDOVER_JSON_URL);
const HANDOVER_MD_PATH = fileURLToPath(HANDOVER_MD_URL);

export const BLACK_BOX_STATUS = {
  implemented: true,
  message: 'Level 2 Black Box handover active (backed by candidate/black-box/handover.json and handover.md).',
};

function readEntriesSync() {
  if (!fs.existsSync(HANDOVER_JSON_PATH)) return [];
  const raw = fs.readFileSync(HANDOVER_JSON_PATH, 'utf8');
  const parsed = JSON.parse(raw);
  return Array.isArray(parsed) ? parsed : [];
}

function writeEntriesSync(entries) {
  fs.writeFileSync(HANDOVER_JSON_PATH, `${JSON.stringify(entries, null, 2)}\n`, 'utf8');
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

  const entries = readEntriesSync();
  const idx = entries.findIndex((e) => e.id === normalized.id);
  if (idx >= 0) {
    entries[idx] = normalized;
  } else {
    entries.push(normalized);
  }
  writeEntriesSync(entries);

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
  const entries = readEntriesSync();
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
  const entries = readEntriesSync();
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
  const entries = readEntriesSync();
  const byStatus = {};
  for (const e of entries) {
    const k = e.status || 'unknown';
    byStatus[k] = (byStatus[k] || 0) + 1;
  }

  const markdown = fs.existsSync(HANDOVER_MD_PATH)
    ? fs.readFileSync(HANDOVER_MD_PATH, 'utf8')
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
