#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');

function parseArgs(argv) {
  const opts = {
    llamaBin: process.env.LLAMA_BIN || 'llama-server',
    model: '',
    drafter: '',
    specType: 'draft-mtp',
    port: 1235,
    mtp: ['off', '1', '2', '4'],
    tasks: [],
    maxTokens: 384,
    context: 8192,
    think: true,
    warmup: true,
    tag: '',
    promptsFile: ''
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--llama-bin' && argv[i + 1]) opts.llamaBin = argv[++i];
    else if (a === '--model' && argv[i + 1]) opts.model = argv[++i];
    else if (a === '--drafter' && argv[i + 1]) opts.drafter = argv[++i];
    else if (a === '--spec-type' && argv[i + 1]) opts.specType = argv[++i];
    else if (a === '--port' && argv[i + 1]) opts.port = Number(argv[++i]);
    else if (a === '--mtp' && argv[i + 1]) opts.mtp = argv[++i].split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--tasks' && argv[i + 1]) opts.tasks = argv[++i].split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--max-tokens' && argv[i + 1]) opts.maxTokens = Number(argv[++i]);
    else if (a === '--context' && argv[i + 1]) opts.context = Number(argv[++i]);
    else if (a === '--tag' && argv[i + 1]) opts.tag = argv[++i].trim();
    else if (a === '--prompts-file' && argv[i + 1]) opts.promptsFile = argv[++i].trim();
    else if (a === '--no-think') opts.think = false;
    else if (a === '--no-warmup') opts.warmup = false;
  }
  return opts;
}

const DEFAULT_TASKS = {
  code: {
    label: 'Coding',
    messages: [
      { role: 'system', content: 'You are a senior systems engineer. Provide clean, runnable code and brief complexity notes.' },
      { role: 'user', content: 'Implement an AsyncLRUCache<K, V> in TypeScript with TTL expiration and singleflight deduplication in O(1) get/set.' }
    ],
    temperature: 0.2
  },
  story: {
    label: 'Literary Story',
    messages: [
      { role: 'system', content: 'You are a literary fiction writer focused on sensory detail and atmosphere.' },
      { role: 'user', content: 'Write a 300-word scene: two old friends reunite unexpectedly under the awning of a closing secondhand bookstore during a late-autumn downpour.' }
    ],
    temperature: 0.75
  }
};

function loadTasks(promptsFile) {
  if (!promptsFile) return DEFAULT_TASKS;
  const full = path.resolve(promptsFile);
  if (!fs.existsSync(full)) throw Error('Prompts file not found: ' + full);
  const raw = JSON.parse(fs.readFileSync(full, 'utf8'));
  const merged = {};
  for (const [k, v] of Object.entries(raw || {})) {
    if (v && Array.isArray(v.messages) && v.messages.length) {
      merged[k] = {
        label: String(v.label || k),
        messages: v.messages,
        temperature: Number.isFinite(Number(v.temperature)) ? Number(v.temperature) : 0.7
      };
    }
  }
  return Object.keys(merged).length ? merged : DEFAULT_TASKS;
}

async function waitReady(port, timeoutMs = 90000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(1000) });
      if (r.ok) return true;
    } catch {}
    await new Promise(r => setTimeout(r, 300));
  }
  throw Error(`llama-server did not become ready within ${timeoutMs / 1000}s`);
}

function startServer(mtpMode, opts) {
  const args = [
    '-m', path.resolve(opts.model),
    '--host', '127.0.0.1',
    '--port', String(opts.port),
    '--parallel', '1',
    '--cont-batching',
    '-c', String(opts.context),
    '-ngl', '99',
    '-ub', '512',
    '--cache-type-k', 'q8_0',
    '--cache-type-v', 'q8_0',
    '--flash-attn', 'auto',
    '--dry-multiplier', '0.8',
    '--min-p', '0.05',
    '--alias', 'bench-model',
    '--jinja',
    '--reasoning-format', 'deepseek',
    '--reasoning', opts.think ? 'auto' : 'off',
    '--reasoning-budget', opts.think ? '-1' : '0',
    '--no-reasoning-preserve'
  ];
  if (mtpMode !== 'off') {
    if (opts.drafter) args.push('-md', path.resolve(opts.drafter), '-ngld', '99');
    args.push('--spec-type', opts.specType, '--spec-draft-n-max', String(mtpMode));
  }
  const child = spawn(opts.llamaBin, args, { windowsHide: true });
  return child;
}

async function stopServer(child) {
  if (!child || child.exitCode !== null) return;
  await new Promise(resolve => {
    let done = false;
    const finish = () => { if (!done) { done = true; clearTimeout(t); resolve(); } };
    const t = setTimeout(() => { try { child.kill('SIGKILL'); } catch {} finish(); }, 5000);
    child.once('exit', finish);
    try { child.kill(); } catch { finish(); }
  });
}

async function runCompletion(port, taskDef, opts) {
  const t0 = performance.now();
  const body = {
    model: 'bench-model',
    messages: taskDef.messages,
    max_tokens: opts.maxTokens,
    temperature: taskDef.temperature,
    stream: false,
    ...(!opts.think ? { chat_template_kwargs: { enable_thinking: false } } : {})
  };
  const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(180000)
  });
  const wallMs = performance.now() - t0;
  if (!r.ok) throw Error(`HTTP ${r.status}: ${await r.text()}`);
  const data = await r.json();
  const msg = data.choices?.[0]?.message || {};
  const timings = data.timings || {};
  const usage = data.usage || {};

  const genTokens = timings.predicted_n ?? usage.completion_tokens ?? 0;
  const genTokPerSec = timings.predicted_per_second ?? (genTokens > 0 ? genTokens / (wallMs / 1000) : 0);
  const promptTokPerSec = timings.prompt_per_second ?? 0;
  const draftN = timings.draft_n ?? 0;
  const draftAccepted = timings.draft_n_accepted ?? 0;
  const acceptRate = draftN > 0 ? (draftAccepted / draftN) * 100 : null;
  const text = String(msg.content || msg.reasoning_content || '').trim();

  return {
    genTokens,
    genTokPerSec: Number(genTokPerSec.toFixed(2)),
    promptTokPerSec: Number(promptTokPerSec.toFixed(2)),
    wallSec: Number((wallMs / 1000).toFixed(2)),
    acceptRate: acceptRate !== null ? Number(acceptRate.toFixed(1)) : null,
    preview: text.replace(/\s+/g, ' ').slice(0, 80),
    fullText: text
  };
}

async function main() {
  const opts = parseArgs(process.argv);
  if (!opts.model) throw Error('Please specify --model <path-to-gguf>');
  const allTasks = loadTasks(opts.promptsFile);
  const taskKeys = (opts.tasks.length ? opts.tasks : Object.keys(allTasks)).filter(k => allTasks[k]);
  const modelName = path.basename(opts.model);
  const results = [];

  for (const mtpMode of opts.mtp) {
    console.log(`-> Starting server [MTP=${mtpMode}] ...`);
    const child = startServer(mtpMode, opts);
    try {
      await waitReady(opts.port);
      if (opts.warmup) {
        await runCompletion(opts.port, { messages: [{ role: 'user', content: 'Hi' }], temperature: 0 }, { ...opts, maxTokens: 16 });
      }
      for (const tk of taskKeys) {
        const res = await runCompletion(opts.port, allTasks[tk], opts);
        results.push({ model: modelName, mtp: mtpMode, task: allTasks[tk].label, ...res });
        console.log(`   [${allTasks[tk].label}] ${res.genTokPerSec} tok/s | Prefill ${res.promptTokPerSec} | Accept ${res.acceptRate ?? '-'}%`);
      }
    } finally {
      await stopServer(child);
      await new Promise(r => setTimeout(r, 800));
    }
  }

  const outDir = path.resolve('bench_mtp_results');
  fs.mkdirSync(outDir, { recursive: true });
  const tag = opts.tag || (process.env.LLAMA_SPEC_SOFT_GAMMA ? `gamma_${process.env.LLAMA_SPEC_SOFT_GAMMA}` : 'baseline');
  fs.writeFileSync(path.join(outDir, `results_${tag}.json`), JSON.stringify(results, null, 2), 'utf8');
  console.table(results.map(r => ({
    Model: r.model.slice(0, 32),
    MTP: r.mtp,
    Task: r.task,
    'Gen(tok/s)': r.genTokPerSec,
    'Prefill(tok/s)': r.promptTokPerSec,
    'Accept(%)': r.acceptRate ?? '-'
  })));
}

main().catch(err => { console.error(err); process.exit(1); });
