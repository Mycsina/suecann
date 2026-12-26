import { afterEach, expect, test } from 'bun:test';
import { mkdtempSync, readFileSync, rmSync, statfsSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createCollectorServer } from './server';

const deal = {
  version: 1,
  recordedAtIso: '2026-12-26T04:17:48.000Z',
  dealNumber: 1,
  trump: 2,
  partnerBot: 0,
  leftBot: 1,
  rightBot: 4,
  usPoints: 64,
  themPoints: 56,
  outcome: 'win',
  gamePointsDelta: 1,
  humanFreeMoves: 1,
  humanMatchedAi: 1,
  avgEarlyRegretPts: 0,
  avgLateRegretPp: null,
  rulesTriggered: ['follow_suit'],
  humanDecisions: [{
    trick: 0,
    seatInTrick: 2,
    played: 12,
    aiPick: 12,
    rulePick: null,
    ruleId: 'follow_suit',
    regretPts: 0,
    regretWinPp: null,
  }],
};

const lineBytes = Buffer.byteLength(JSON.stringify(deal) + '\n');
const postUrl = 'http://localhost/api/playlog';
let dataDir: string | undefined;
let server: ReturnType<typeof start>;

function start(options: Parameters<typeof createCollectorServer>[0] = {}) {
  dataDir ??= mkdtempSync(join(tmpdir(), 'sueca-playlog-'));
  const instance = createCollectorServer({ port: 0, dataDir, minFreeBytes: 0, ...options, listen: false });
  server = instance;
  return instance;
}

afterEach(() => {
  if (dataDir) rmSync(dataDir, { recursive: true, force: true });
  dataDir = undefined;
});

function submit(
  record: unknown = deal,
  headers: Record<string, string> = { 'X-Real-IP': '192.0.2.1' },
) {
  const body = JSON.stringify(record);
  return server.fetch(new Request(postUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'Content-Length': String(Buffer.byteLength(body)), ...headers },
    body,
  }));
}

function health() {
  return server.fetch(new Request(postUrl + '/health'));
}

function logText(filename: string): string {
  return readFileSync(join(dataDir!, filename), 'utf8');
}

test('stores a compact NDJSON deal and keeps storage stats out of HTTP responses', async () => {
  start();
  const response = await submit();
  expect(response.status).toBe(201);
  expect(await response.json()).toEqual({ ok: true });
  expect(logText('deals.ndjson')).toBe(JSON.stringify(deal) + '\n');

  const status = await health();
  expect(status.status).toBe(200);
  expect(await status.json()).toEqual({ ok: true });
  expect(server.getStats()).toEqual({
    storedDeals: 1,
    activeDeals: 1,
    prevDeals: 0,
    totalBytes: lineBytes,
    writeRecoveryFailed: false,
  });
  expect((await server.fetch(new Request(postUrl))).status).toBe(404);
});

test('rejects invalid deals and oversized bodies', async () => {
  start();
  const decision = deal.humanDecisions[0];
  const invalidRecords = [
    { ...deal, name: 'extra' },
    { ...deal, partnerBot: undefined, extra: 1 },
    { ...deal, themPoints: 57 },
    { ...deal, outcome: 'draw' },
    { ...deal, gamePointsDelta: 2 },
    { ...deal, dealNumber: Number.MAX_SAFE_INTEGER + 1 },
    { ...deal, avgEarlyRegretPts: 121.01 },
    { ...deal, avgLateRegretPp: 100.11 },
    { ...deal, humanFreeMoves: 2 },
    { ...deal, humanMatchedAi: 2 },
    { ...deal, recordedAtIso: '2026-02-30T00:00:00.000Z' },
    { ...deal, rulesTriggered: ['private info'] },
    { ...deal, rulesTriggered: Array(11).fill('follow_suit') },
    { ...deal, humanDecisions: [{ ...decision, extra: 'extra' }] },
    { ...deal, humanDecisions: [{ ...decision, played: 40 }] },
    { ...deal, humanDecisions: [{ ...decision, aiPick: -1 }] },
    { ...deal, humanDecisions: [{ ...decision, regretPts: -0.01 }] },
    { ...deal, humanDecisions: [{ ...decision, regretWinPp: 100.11 }] },
    { ...deal, humanDecisions: Array(11).fill(decision) },
  ];

  for (const record of invalidRecords) {
    const response = await submit(record);
    expect(response.status).toBe(400);
    expect(await response.json()).toEqual({ ok: false, error: 'invalid_payload' });
  }

  expect((await submit({ ...deal, extra: 'x'.repeat(8192) })).status).toBe(413);
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new Uint8Array(4096));
      controller.enqueue(new Uint8Array(4097));
      controller.close();
    },
  });
  expect((await server.fetch(new Request(postUrl, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body,
  }))).status).toBe(413);
  expect(server.getStats()).toMatchObject({ storedDeals: 0, totalBytes: 0 });
});

test('accepts a safe maximum deal number and writes fields in canonical order', async () => {
  start();
  const record = { ...deal, dealNumber: Number.MAX_SAFE_INTEGER };
  const humanDecisions = record.humanDecisions.map((decision) =>
    Object.fromEntries(Object.entries(decision).reverse())
  );
  const reversed = Object.fromEntries(Object.entries({ ...record, humanDecisions }).reverse());
  expect((await submit(reversed)).status).toBe(201);
  expect(logText('deals.ndjson')).toBe(JSON.stringify(record) + '\n');
});

test('requires a JSON media type and accepts media type parameters', async () => {
  start();
  const missing = await server.fetch(new Request(postUrl, {
    method: 'POST', body: new TextEncoder().encode(JSON.stringify(deal)),
  }));
  const wrong = await submit(deal, { 'Content-Type': 'text/plain' });
  for (const response of [missing, wrong]) {
    expect(response.status).toBe(415);
    expect(await response.json()).toEqual({ ok: false, error: 'unsupported_media_type' });
  }
  expect((await submit(deal, { 'Content-Type': 'Application/JSON; charset=utf-8' })).status).toBe(201);
});

test('checks Origin and Fetch Metadata independently', async () => {
  const origin = 'https://sueca.example';
  start({ allowedOrigin: origin });
  for (const headers of [
    { Origin: 'https://other.example', 'Sec-Fetch-Site': 'same-origin' },
    { Origin: origin, 'Sec-Fetch-Site': 'cross-site' },
  ]) {
    const response = await submit(deal, headers);
    expect(response.status).toBe(403);
    expect(await response.json()).toEqual({ ok: false, error: 'forbidden_origin' });
  }
  expect((await submit(deal, { Origin: origin, 'Sec-Fetch-Site': 'same-origin' })).status).toBe(201);

  start({ allowedOrigin: '' });
  expect((await submit(deal, { Origin: 'https://other.example' })).status).toBe(201);
  expect((await submit(deal, { 'Sec-Fetch-Site': 'cross-site' })).status).toBe(403);
});

test('rate limits by validated real IP and ignores forwarded IPs', async () => {
  start({ rateLimitMax: 2 });
  expect((await submit()).status).toBe(201);
  expect((await submit()).status).toBe(201);
  const limited = await submit(deal, { 'X-Real-IP': '192.0.2.1', 'X-Forwarded-For': '192.0.2.99' });
  expect(limited.status).toBe(429);
  expect(await limited.json()).toEqual({ ok: false, error: 'rate_limited' });

  expect((await submit(deal, { 'X-Forwarded-For': '192.0.2.2, 192.0.2.3' })).status).toBe(201);
  expect((await submit(deal, { 'X-Real-IP': '192.0.2.2' })).status).toBe(201);
  expect((await submit(deal, { 'X-Real-IP': '192.0.2.2' })).status).toBe(201);
  expect((await submit(deal, { 'X-Real-IP': '192.0.2.2' })).status).toBe(429);
  expect((await submit(deal, { 'X-Real-IP': 'invalid', 'X-Forwarded-For': '192.0.2.3' })).status).toBe(201);
  expect((await submit(deal, { 'X-Forwarded-For': '192.0.2.4' })).status).toBe(429);
  expect((await submit(deal, {})).status).toBe(429);
});

test('rotates by deal count, replaces the archive and restores counts on restart', async () => {
  const options = { maxFileDeals: 3 };
  start(options);

  for (let dealNumber = 1; dealNumber <= 7; dealNumber++) {
    const response = await submit({ ...deal, dealNumber });
    expect(response.status).toBe(201);
    expect(await response.json()).toEqual({ ok: true });
    expect(server.getStats().storedDeals).toBe(dealNumber === 7 ? 4 : dealNumber);
  }

  const expectedArchive = [4, 5, 6].map((dealNumber) => JSON.stringify({ ...deal, dealNumber })).join('\n') + '\n';
  expect(logText('deals.prev.ndjson')).toBe(expectedArchive);
  expect(logText('deals.ndjson')).toBe(JSON.stringify({ ...deal, dealNumber: 7 }) + '\n');
  expect(server.getStats()).toMatchObject({
    activeDeals: 1, prevDeals: 3, totalBytes: 4 * lineBytes,
  });

  start(options);
  expect(server.getStats()).toMatchObject({
    storedDeals: 4, activeDeals: 1, prevDeals: 3, totalBytes: 4 * lineBytes,
  });
  const response = await submit({ ...deal, dealNumber: 8 });
  expect(response.status).toBe(201);
  expect(await response.json()).toEqual({ ok: true });
  expect(server.getStats().storedDeals).toBe(5);
});

test('rotates at the byte cap and rejects a line that cannot fit', async () => {
  start({ maxFileBytes: lineBytes });
  const longer = await submit({ ...deal, dealNumber: 100 });
  expect(longer.status).toBe(413);
  expect((await submit()).status).toBe(201);
  expect((await submit()).status).toBe(201);
  expect((await submit()).status).toBe(201);
  expect(server.getStats()).toMatchObject({
    storedDeals: 2, activeDeals: 1, prevDeals: 1, totalBytes: 2 * lineBytes,
  });
});

test('normalizes a valid unterminated record on startup', async () => {
  dataDir = mkdtempSync(join(tmpdir(), 'sueca-playlog-'));
  writeFileSync(join(dataDir, 'deals.ndjson'), JSON.stringify(deal));
  start({ maxFileBytes: 2 * lineBytes });
  expect(server.getStats()).toMatchObject({ storedDeals: 1, totalBytes: lineBytes });
  expect(logText('deals.ndjson')).toBe(JSON.stringify(deal) + '\n');
  expect((await submit()).status).toBe(201);
  expect(logText('deals.ndjson')).toBe((JSON.stringify(deal) + '\n').repeat(2));
});

test.each([
  ['truncated JSON', Buffer.from('{"version":1,'), {}],
  ['invalid UTF-8', Buffer.concat([Buffer.from('{"ruleId":"'), Buffer.from([0xe2, 0x82])]), {}],
  ['invalid schema', Buffer.from(JSON.stringify({ ...deal, gamePointsDelta: -1 })), {}],
  ['over the byte limit', Buffer.from(JSON.stringify(deal)), { maxFileBytes: 2 * lineBytes - 1 }],
  ['over the deal limit', Buffer.from(JSON.stringify(deal)), { maxFileDeals: 1 }],
] as const)('discards an unterminated tail with %s and preserves complete records', (_, tail, options) => {
  dataDir = mkdtempSync(join(tmpdir(), 'sueca-playlog-'));
  const complete = JSON.stringify(deal) + '\n';
  for (const filename of ['deals.ndjson', 'deals.prev.ndjson']) {
    writeFileSync(join(dataDir, filename), Buffer.concat([Buffer.from(complete), tail]));
  }
  start(options);

  expect(logText('deals.ndjson')).toBe(complete);
  expect(logText('deals.prev.ndjson')).toBe(complete);
  expect(server.getStats()).toMatchObject({ storedDeals: 2, activeDeals: 1, prevDeals: 1, totalBytes: 2 * lineBytes });
});

test('pauses writes when the disk has less free space than the configured floor', async () => {
  dataDir = mkdtempSync(join(tmpdir(), 'sueca-playlog-'));
  const { blocks, bsize } = statfsSync(dataDir);
  start({ minFreeBytes: blocks * bsize + 1 });
  const response = await submit();
  expect(response.status).toBe(507);
  expect(await response.json()).toEqual({ ok: false, error: 'storage_paused' });
  const status = await health();
  expect(status.status).toBe(503);
  expect(await status.json()).toEqual({ ok: false });
  expect(server.getStats()).toMatchObject({ storedDeals: 0, totalBytes: 0 });
});
