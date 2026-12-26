import {
  appendFileSync,
  closeSync,
  lstatSync,
  mkdirSync,
  openSync,
  readSync,
  renameSync,
  statfsSync,
  truncateSync,
  unlinkSync,
} from 'node:fs';
import { isIP } from 'node:net';
import { join } from 'node:path';

const MAX_BODY_BYTES = 8192;
const RATE_LIMIT_WINDOW_MS = 600_000;
const MAX_TRACKED_IPS = 65_536;
const MIB = 1024 * 1024;
const MAX_FILE_LIMIT = Math.floor(Number.MAX_SAFE_INTEGER / 2);

interface CollectorOptions {
  port?: number;
  dataDir?: string;
  maxFileBytes?: number;
  maxFileDeals?: number;
  minFreeBytes?: number;
  rateLimitMax?: number;
  allowedOrigin?: string;
}

function integerSetting(
  name: string,
  option: number | undefined,
  fallback: number,
  minimum: number,
  maximum = Number.MAX_SAFE_INTEGER,
): number {
  const env = process.env[name];
  const value = option ?? (env === undefined ? fallback : /^\d+$/.test(env) ? Number(env) : NaN);
  if (!isIntegerIn(value, minimum, maximum)) {
    throw new Error(`${name} must be an integer between ${minimum} and ${maximum}`);
  }
  return value;
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isIntegerIn(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}

function isGap(value: unknown, max: number): value is number | null {
  return value === null || (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= max);
}

function isRuleId(value: unknown): value is string {
  return typeof value === 'string' && /^[a-z][a-z0-9_]{1,40}$/.test(value);
}

function isIsoTimestamp(value: unknown): value is string {
  if (typeof value !== 'string' || value.length > 40) return false;
  const time = new Date(value);
  return Number.isFinite(time.getTime()) && time.toISOString() === value;
}

function parseHumanDecision(value: unknown) {
  if (!isObject(value) || Object.keys(value).length !== 8) return null;
  const { trick, seatInTrick, played, aiPick, rulePick, ruleId, regretPts, regretWinPp } = value;
  if (
    !isIntegerIn(trick, 0, 9)
    || !isIntegerIn(seatInTrick, 1, 4)
    || !isIntegerIn(played, 0, 39)
    || !(aiPick === null || isIntegerIn(aiPick, 0, 39))
    || !(rulePick === null || isIntegerIn(rulePick, 0, 39))
    || !(ruleId === null || isRuleId(ruleId))
    || !isGap(regretPts, 121)
    || !isGap(regretWinPp, 100.1)
  ) return null;
  return { trick, seatInTrick, played, aiPick, rulePick, ruleId, regretPts, regretWinPp };
}

function scoreDeal(usPoints: number): number {
  if (usPoints === 120) return 4;
  if (usPoints >= 91) return 2;
  if (usPoints >= 61) return 1;
  if (usPoints === 60) return 0;
  if (usPoints >= 30) return -1;
  if (usPoints >= 1) return -2;
  return -4;
}

function parseDealRecord(value: unknown) {
  if (!isObject(value) || Object.keys(value).length !== 17) return null;
  const {
    version, recordedAtIso, dealNumber, trump, partnerBot, leftBot, rightBot,
    usPoints, themPoints, humanFreeMoves, humanMatchedAi, avgEarlyRegretPts,
    avgLateRegretPp, rulesTriggered,
  } = value;
  if (
    version !== 1
    || !isIsoTimestamp(recordedAtIso)
    || !isIntegerIn(dealNumber, 0, Number.MAX_SAFE_INTEGER)
    || !isIntegerIn(trump, 0, 3)
    || !isIntegerIn(partnerBot, 0, 4)
    || !isIntegerIn(leftBot, 0, 4)
    || !isIntegerIn(rightBot, 0, 4)
    || !isIntegerIn(usPoints, 0, 120)
    || !isIntegerIn(themPoints, 0, 120)
    || usPoints + themPoints !== 120
    || !Array.isArray(value.humanDecisions)
    || value.humanDecisions.length > 10
    || !isIntegerIn(humanFreeMoves, 0, value.humanDecisions.length)
    || !isIntegerIn(humanMatchedAi, 0, humanFreeMoves)
    || !isGap(avgEarlyRegretPts, 121)
    || !isGap(avgLateRegretPp, 100.1)
    || !Array.isArray(rulesTriggered)
    || rulesTriggered.length > 10
    || !rulesTriggered.every(isRuleId)
  ) return null;

  const gamePointsDelta = scoreDeal(usPoints);
  const outcome = gamePointsDelta > 0 ? 'win' : gamePointsDelta < 0 ? 'loss' : 'draw';
  if (value.gamePointsDelta !== gamePointsDelta || value.outcome !== outcome) return null;

  const humanDecisions = [];
  for (const rawDecision of value.humanDecisions) {
    const decision = parseHumanDecision(rawDecision);
    if (!decision) return null;
    humanDecisions.push(decision);
  }
  return {
    version, recordedAtIso, dealNumber, trump, partnerBot, leftBot, rightBot,
    usPoints, themPoints, outcome, gamePointsDelta, humanFreeMoves, humanMatchedAi,
    avgEarlyRegretPts, avgLateRegretPp, rulesTriggered: [...rulesTriggered], humanDecisions,
  };
}

type DealRecord = NonNullable<ReturnType<typeof parseDealRecord>>;

function errorResponse(status: number, error: string): Response {
  return Response.json({ ok: false, error }, { status });
}

async function readDeal(request: Request): Promise<unknown> {
  if (Number(request.headers.get('content-length')) > MAX_BODY_BYTES) {
    return errorResponse(413, 'payload_too_large');
  }
  if (!request.body) return errorResponse(400, 'invalid_payload');

  const reader = request.body.getReader();
  const buffer = new Uint8Array(MAX_BODY_BYTES);
  let length = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value.byteLength > MAX_BODY_BYTES - length) {
        void reader.cancel().catch(() => {});
        return errorResponse(413, 'payload_too_large');
      }
      buffer.set(value, length);
      length += value.byteLength;
    }
    const body = new TextDecoder('utf-8', { fatal: true }).decode(buffer.subarray(0, length));
    return JSON.parse(body);
  } catch {
    return errorResponse(400, 'invalid_payload');
  } finally {
    reader.releaseLock();
  }
}

interface LogFile {
  bytes: number;
  deals: number;
}

function emptyLog(): LogFile {
  return { bytes: 0, deals: 0 };
}

function inspectLog(path: string, maxBytes: number, maxDeals: number): LogFile {
  const stat = lstatSync(path, { throwIfNoEntry: false });
  if (!stat) return emptyLog();
  if (!stat.isFile()) throw new Error(`Invalid log file at ${path}`);

  const buffer = Buffer.alloc(64 * 1024);
  let offset = 0;
  let deals = 0;
  let lastNewlineEnd = 0;
  let validTail = false;
  const fd = openSync(path, 'r');
  try {
    while (offset < stat.size) {
      const read = readSync(fd, buffer, 0, Math.min(buffer.length, stat.size - offset), offset);
      if (read === 0) throw new Error(`Log file changed while reading ${path}`);
      for (let i = 0; i < read; i++) {
        if (buffer[i] !== 10) continue;
        lastNewlineEnd = offset + i + 1;
        deals++;
      }
      if (lastNewlineEnd > maxBytes || deals > maxDeals) {
        throw new Error(`Complete log records exceed configured limits at ${path}`);
      }
      offset += read;
    }

    if (stat.size > lastNewlineEnd && stat.size + 1 <= maxBytes && deals < maxDeals) {
      const tail = Buffer.alloc(stat.size - lastNewlineEnd);
      let length = 0;
      while (length < tail.length) {
        const read = readSync(fd, tail, length, tail.length - length, lastNewlineEnd + length);
        if (read === 0) throw new Error(`Log file changed while reading ${path}`);
        length += read;
      }
      try {
        const json = new TextDecoder('utf-8', { fatal: true }).decode(tail);
        validTail = parseDealRecord(JSON.parse(json)) !== null;
      } catch {
        // A crash can leave an incomplete UTF-8 character or JSON record.
      }
    }
  } finally {
    closeSync(fd);
  }

  if (validTail) {
    appendFileSync(path, '\n');
    return { bytes: stat.size + 1, deals: deals + 1 };
  }
  if (stat.size > lastNewlineEnd) {
    truncateSync(path, lastNewlineEnd);
    console.error(`Discarded unterminated log record at ${path}`);
  }
  return { bytes: lastNewlineEnd, deals };
}

function createRateLimiter(max: number) {
  const windows = new Map<string, { startedAt: number; submissions: number }>();
  return (ip: string): boolean => {
    const now = performance.now();
    // Insertion order is window start order, so only expired entries are visited.
    for (const [key, window] of windows) {
      if (now - window.startedAt < RATE_LIMIT_WINDOW_MS) break;
      windows.delete(key);
    }

    const window = windows.get(ip);
    if (!window) {
      if (windows.size >= MAX_TRACKED_IPS) return false;
      windows.set(ip, { startedAt: now, submissions: 1 });
      return true;
    }
    if (window.submissions >= max) return false;
    window.submissions++;
    return true;
  };
}

function requestIp(request: Request): string {
  const direct = request.headers.get('x-real-ip')?.trim();
  return direct && isIP(direct) ? direct : 'unknown';
}

type RequestHandler = (request: Request) => Promise<Response>;
interface CollectorStats {
  storedDeals: number;
  activeDeals: number;
  prevDeals: number;
  totalBytes: number;
  writeRecoveryFailed: boolean;
}

export function createCollectorServer(options: CollectorOptions & { listen: false }): {
  fetch: RequestHandler;
  getStats: () => CollectorStats;
};
export function createCollectorServer(options?: CollectorOptions & { listen?: true }): Bun.Server<undefined>;
export function createCollectorServer(options: CollectorOptions & { listen?: boolean } = {}) {
  const port = integerSetting('PORT', options.port, 3001, options.port === 0 ? 0 : 1, 65535);
  const dataDir = options.dataDir ?? process.env.DATA_DIR ?? '/data';
  const maxFileBytes = integerSetting('MAX_FILE_BYTES', options.maxFileBytes, 64 * MIB, 1, MAX_FILE_LIMIT);
  const maxFileDeals = integerSetting('MAX_FILE_DEALS', options.maxFileDeals, 50_000, 1, MAX_FILE_LIMIT);
  const minFreeBytes = integerSetting('MIN_FREE_BYTES', options.minFreeBytes, 512 * MIB, 0);
  const rateLimitMax = integerSetting('RATE_LIMIT_MAX', options.rateLimitMax, 30, 1);
  const allowedOrigin = options.allowedOrigin ?? process.env.ALLOWED_ORIGIN ?? 'https://sueca.mycsina.xyz';
  const allowSubmission = createRateLimiter(rateLimitMax);

  mkdirSync(dataDir, { recursive: true, mode: 0o700 });
  const probePath = join(dataDir, `.write-probe-${process.pid}-${Date.now()}`);
  closeSync(openSync(probePath, 'wx', 0o600));
  unlinkSync(probePath);
  const activePath = join(dataDir, 'deals.ndjson');
  const prevPath = join(dataDir, 'deals.prev.ndjson');
  let active = inspectLog(activePath, maxFileBytes, maxFileDeals);
  let prev = inspectLog(prevPath, maxFileBytes, maxFileDeals);
  let writeRecoveryFailed = false;

  function getStats(): CollectorStats {
    return {
      storedDeals: active.deals + prev.deals,
      activeDeals: active.deals,
      prevDeals: prev.deals,
      totalBytes: active.bytes + prev.bytes,
      writeRecoveryFailed,
    };
  }

  function storeDeal(deal: DealRecord): Response {
    const line = JSON.stringify(deal) + '\n';
    const lineBytes = Buffer.byteLength(line);
    if (lineBytes > maxFileBytes) return errorResponse(413, 'payload_too_large');
    if (writeRecoveryFailed) return errorResponse(507, 'storage_paused');

    // Keep the disk check, rotation and append together so concurrent requests share one counter state.
    try {
      const rotate = active.bytes + lineBytes > maxFileBytes || active.deals >= maxFileDeals;
      const { bavail, bsize } = statfsSync(dataDir);
      const appendBlocks = Math.ceil(lineBytes / bsize);
      if (bavail - appendBlocks < Math.ceil(minFreeBytes / bsize)) {
        return errorResponse(507, 'storage_paused');
      }

      if (rotate) {
        renameSync(activePath, prevPath);
        prev = active;
        active = emptyLog();
      }
      try {
        appendFileSync(activePath, line, { mode: 0o600 });
      } catch {
        // A failed append can leave a partial line. Restore the last committed length before retrying.
        try {
          const stat = lstatSync(activePath, { throwIfNoEntry: false });
          if (stat && stat.size !== active.bytes) truncateSync(activePath, active.bytes);
        } catch {
          writeRecoveryFailed = true;
        }
        return errorResponse(507, 'storage_paused');
      }
      active = { bytes: active.bytes + lineBytes, deals: active.deals + 1 };
      return Response.json({ ok: true }, { status: 201 });
    } catch {
      return errorResponse(507, 'storage_paused');
    }
  }

  async function fetch(request: Request): Promise<Response> {
    const { pathname } = new URL(request.url);
    if (request.method === 'GET' && pathname === '/api/playlog/health') {
      let ok = false;
      try {
        const { bavail, bsize } = statfsSync(dataDir);
        ok = !writeRecoveryFailed && bavail >= Math.ceil(minFreeBytes / bsize);
      } catch {
        // Treat storage inspection failures as unready.
      }
      return Response.json({ ok }, { status: ok ? 200 : 503 });
    }
    if (request.method !== 'POST' || pathname !== '/api/playlog') {
      return errorResponse(404, 'not_found');
    }
    if (!allowSubmission(requestIp(request))) return errorResponse(429, 'rate_limited');

    const mediaType = request.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase();
    if (mediaType !== 'application/json') return errorResponse(415, 'unsupported_media_type');

    const fetchSite = request.headers.get('sec-fetch-site');
    const origin = request.headers.get('origin');
    if (
      (fetchSite !== null && fetchSite.trim().toLowerCase() !== 'same-origin')
      || (origin !== null && allowedOrigin && origin.trim() !== allowedOrigin)
    ) return errorResponse(403, 'forbidden_origin');

    const body = await readDeal(request);
    if (body instanceof Response) return body;
    const deal = parseDealRecord(body);
    if (!deal) return errorResponse(400, 'invalid_payload');
    return storeDeal(deal);
  }

  if (options.listen === false) return { fetch, getStats };
  return Bun.serve({ port, fetch, maxRequestBodySize: MAX_BODY_BYTES, idleTimeout: 10 });
}

if (import.meta.main) createCollectorServer();
