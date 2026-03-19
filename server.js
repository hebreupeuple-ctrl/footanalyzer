#!/usr/bin/env node

const { createServer } = require('node:http');
const { readFile, writeFile, rename } = require('node:fs/promises');
const { networkInterfaces } = require('node:os');
const { extname, join, normalize } = require('node:path');

const ROOT = process.cwd();
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '0.0.0.0';
const MAX_BODY_SIZE = 1024 * 1024;
const HISTORY_LIMIT = 3;
const HISTORY_FILE = join(ROOT, '.footanalyzer-history.json');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

createServer(async (req, res) => {
  try {
    if (!req.url) {
      sendJson(res, 400, { error: 'Requete invalide.' });
      return;
    }

    const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);

    if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/index.html')) {
      await serveFile(res, join(ROOT, 'index.html'));
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/claude') {
      await handleProvider(res, 'claude', req, callClaude);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/openai') {
      await handleProvider(res, 'openai', req, callOpenAI);
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/groq') {
      await handleProvider(res, 'groq', req, callGroq);
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/health') {
      sendJson(res, 200, { ok: true });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/server-info') {
      sendJson(res, 200, { host: HOST, port: PORT, urls: getServerUrls(PORT) });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/history') {
      sendJson(res, 200, { entries: await readHistory() });
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/history') {
      const payload = await readJsonBody(req);
      const entry = sanitizeHistoryEntry(payload.entry);
      const history = [entry, ...await readHistory()].slice(0, HISTORY_LIMIT);
      await writeHistory(history);
      sendJson(res, 200, { entries: history });
      return;
    }

    if (req.method === 'DELETE' && url.pathname === '/api/history') {
      await writeHistory([]);
      sendJson(res, 200, { entries: [] });
      return;
    }

    if (req.method === 'GET') {
      const filePath = resolveStaticPath(url.pathname);
      if (filePath) {
        await serveFile(res, filePath);
        return;
      }
    }

    sendJson(res, 404, { error: 'Route introuvable.' });
  } catch (error) {
    console.error(error);
    sendJson(res, 500, { error: error instanceof Error ? error.message : 'Erreur serveur.' });
  }
}).listen(PORT, HOST, () => {
  const urls = getServerUrls(PORT);
  console.log('FootAnalyzer local server running on:');
  urls.forEach((url) => console.log(` - ${url}`));
});

async function handleProvider(res, provider, req, handler) {
  try {
    const payload = await readJsonBody(req);
    const apiKey = typeof payload.apiKey === 'string' ? payload.apiKey.trim() : '';
    const prompt = typeof payload.prompt === 'string' ? payload.prompt : '';

    if (!apiKey) {
      sendJson(res, 400, { error: `Cle API ${provider} manquante.` });
      return;
    }

    if (!prompt) {
      sendJson(res, 400, { error: 'Prompt manquant.' });
      return;
    }

    const raw = await handler(apiKey, prompt);
    const data = parseModelJson(raw);
    sendJson(res, 200, { data });
  } catch (error) {
    const message = error instanceof Error ? error.message : `Erreur ${provider}.`;
    sendJson(res, 502, { error: message });
  }
}

async function callClaude(apiKey, prompt) {
  const response = await fetch('https://api.anthropic.com/v1/messages', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'x-api-key': apiKey,
      'anthropic-version': '2023-06-01',
    },
    body: JSON.stringify({
      model: 'claude-opus-4-5',
      max_tokens: 2500,
      messages: [{ role: 'user', content: prompt }],
    }),
  });

  const text = await response.text();
  if (!response.ok) {
    throw new Error(extractApiError(text, `Claude ${response.status}`));
  }

  const payload = safeJsonParse(text);
  const content = Array.isArray(payload?.content) ? payload.content : [];
  const blocks = content.filter((block) => block?.type === 'text' && typeof block.text === 'string');
  const merged = blocks.map((block) => block.text.trim()).filter(Boolean).join('\n');

  if (!merged) {
    throw new Error('Claude a renvoye une reponse vide.');
  }

  return merged;
}

async function callOpenAI(apiKey, prompt) {
  const response = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: 'gpt-4o',
      max_tokens: 2500,
      temperature: 0.2,
      response_format: { type: 'json_object' },
      messages: [
        { role: 'system', content: 'Return only a valid JSON object.' },
        { role: 'user', content: prompt },
      ],
    }),
  });

  const text = await response.text();
  if (!response.ok) {
    throw new Error(extractApiError(text, `OpenAI ${response.status}`));
  }

  const payload = safeJsonParse(text);
  const content = payload?.choices?.[0]?.message?.content;
  if (typeof content !== 'string' || !content.trim()) {
    throw new Error('OpenAI a renvoye une reponse vide.');
  }

  return content;
}

async function callGroq(apiKey, prompt) {
  const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: 'llama-3.3-70b-versatile',
      max_tokens: 2500,
      temperature: 0.2,
      messages: [
        { role: 'system', content: 'Return only a valid JSON object.' },
        { role: 'user', content: prompt },
      ],
    }),
  });

  const text = await response.text();
  if (!response.ok) {
    throw new Error(extractApiError(text, `Groq ${response.status}`));
  }

  const payload = safeJsonParse(text);
  const content = payload?.choices?.[0]?.message?.content;
  if (typeof content !== 'string' || !content.trim()) {
    throw new Error('Groq a renvoye une reponse vide.');
  }

  return content;
}

function parseModelJson(rawText) {
  const candidate = extractJsonObject(rawText);
  const attempts = [
    candidate,
    removeTrailingCommas(candidate),
    normalizeControlChars(candidate),
    normalizeControlChars(removeTrailingCommas(candidate)),
  ];

  for (const attempt of attempts) {
    try {
      return JSON.parse(attempt);
    } catch {
      continue;
    }
  }

  throw new Error('La reponse du modele ne contient pas un JSON exploitable.');
}

function extractJsonObject(text) {
  const cleaned = stripCodeFences(text);
  const start = cleaned.indexOf('{');

  if (start === -1) {
    throw new Error('Aucun objet JSON trouve dans la reponse du modele.');
  }

  let inString = false;
  let escaped = false;
  let depth = 0;

  for (let i = start; i < cleaned.length; i += 1) {
    const ch = cleaned[i];

    if (escaped) {
      escaped = false;
      continue;
    }

    if (ch === '\\') {
      escaped = true;
      continue;
    }

    if (ch === '"') {
      inString = !inString;
      continue;
    }

    if (inString) {
      continue;
    }

    if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        return cleaned.slice(start, i + 1).trim();
      }
    }
  }

  return cleaned.slice(start).trim();
}

function stripCodeFences(text) {
  return String(text || '')
    .replace(/```json\s*/gi, '')
    .replace(/```\s*/g, '')
    .trim();
}

function removeTrailingCommas(text) {
  return text.replace(/,\s*([}\]])/g, '$1');
}

function normalizeControlChars(text) {
  let output = '';
  let inString = false;
  let escaped = false;

  for (const ch of text) {
    if (escaped) {
      output += ch;
      escaped = false;
      continue;
    }

    if (ch === '\\') {
      output += ch;
      escaped = true;
      continue;
    }

    if (ch === '"') {
      output += ch;
      inString = !inString;
      continue;
    }

    if (inString && ch === '\n') {
      output += '\\n';
      continue;
    }

    if (inString && ch === '\r') {
      output += '\\r';
      continue;
    }

    if (inString && ch === '\t') {
      output += '\\t';
      continue;
    }

    output += ch;
  }

  return output;
}

function extractApiError(text, fallback) {
  const payload = safeJsonParse(text);
  return payload?.error?.message || payload?.message || text.trim() || fallback;
}

function safeJsonParse(text) {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

async function serveFile(res, filePath) {
  try {
    const data = await readFile(filePath);
    const ext = extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    res.end(data);
  } catch (error) {
    if (error && error.code === 'ENOENT') {
      sendJson(res, 404, { error: 'Fichier introuvable.' });
      return;
    }
    throw error;
  }
}

function resolveStaticPath(pathname) {
  const decoded = decodeURIComponent(pathname);
  const normalized = normalize(decoded).replace(/^(\.\.[/\\])+/, '');
  const fullPath = join(ROOT, normalized);
  if (!fullPath.startsWith(ROOT)) {
    return null;
  }
  return fullPath;
}

async function readJsonBody(req) {
  const body = await readBody(req);
  const payload = safeJsonParse(body);
  if (!payload || typeof payload !== 'object') {
    throw new Error('Le corps de requete doit etre un JSON valide.');
  }
  return payload;
}

async function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    let body = '';

    req.setEncoding('utf8');

    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_SIZE) {
        reject(new Error('Requete trop volumineuse.'));
        req.destroy();
        return;
      }
      body += chunk;
    });

    req.on('end', () => resolve(body));
    req.on('error', reject);
  });
}

function sendJson(res, statusCode, payload) {
  res.writeHead(statusCode, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(payload));
}

function getServerUrls(port) {
  const urls = new Set([`http://localhost:${port}`]);
  const nets = networkInterfaces();

  Object.values(nets).flat().forEach((net) => {
    if (!net || net.family !== 'IPv4' || net.internal) return;
    if (!isUsefulLanAddress(net.address)) return;
    urls.add(`http://${net.address}:${port}`);
  });

  return [...urls];
}

function isUsefulLanAddress(address) {
  if (!address || address.endsWith('.255') || address.startsWith('169.254.')) return false;
  return /^10\./.test(address) || /^192\.168\./.test(address) || /^172\.(1[6-9]|2\d|3[0-1])\./.test(address);
}

async function readHistory() {
  try {
    const raw = await readFile(HISTORY_FILE, 'utf8');
    if (!raw.trim()) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.slice(0, HISTORY_LIMIT) : [];
  } catch (error) {
    if (error && error.code === 'ENOENT') return [];
    throw error;
  }
}

async function writeHistory(entries) {
  const tempFile = `${HISTORY_FILE}.tmp`;
  await writeFile(tempFile, JSON.stringify(entries.slice(0, HISTORY_LIMIT), null, 2), 'utf8');
  await rename(tempFile, HISTORY_FILE);
}

function sanitizeHistoryEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    throw new Error('Entree historique invalide.');
  }

  return {
    id: typeof entry.id === 'string' ? entry.id : `${Date.now()}`,
    createdAt: typeof entry.createdAt === 'string' ? entry.createdAt : new Date().toISOString(),
    files: Array.isArray(entry.files) ? entry.files.filter((v) => typeof v === 'string').slice(0, 10) : [],
    matchInfo: {
      home: typeof entry.matchInfo?.home === 'string' ? entry.matchInfo.home : 'Équipe Domicile',
      away: typeof entry.matchInfo?.away === 'string' ? entry.matchInfo.away : 'Équipe Extérieur',
    },
    results: entry.results && typeof entry.results === 'object' ? entry.results : {},
    errors: entry.errors && typeof entry.errors === 'object' ? entry.errors : {},
  };
}
