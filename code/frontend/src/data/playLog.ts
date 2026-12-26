import { ruleIdFromPrimaryRule } from './handbookData';
import { isExplicitHandbookRule, type MoveReviewEntry, type WasmGameState } from '../types';

export type PlayLogMove = Pick<MoveReviewEntry, 'trickNumber' | 'seatInTrick' | 'playedCard'> & {
  snapshot: MoveReviewEntry['snapshot'] | null;
  playedEval: MoveReviewEntry['playedEval'];
};

interface HumanDecision {
  trick: number;
  seatInTrick: number;
  played: number;
  aiPick: number | null;
  rulePick: number | null;
  ruleId: string | null;
  regretPts: number | null;
  regretWinPp: number | null;
}

export interface PlayLogDealRecord {
  version: 1;
  recordedAtIso: string;
  dealNumber: number;
  trump: number;
  partnerBot: number;
  leftBot: number;
  rightBot: number;
  usPoints: number;
  themPoints: number;
  outcome: 'win' | 'loss' | 'draw';
  gamePointsDelta: number;
  humanFreeMoves: number;
  humanMatchedAi: number;
  avgEarlyRegretPts: number | null;
  avgLateRegretPp: number | null;
  rulesTriggered: string[];
  humanDecisions: HumanDecision[];
}

export type SubmitPlayLogResult = 'ok' | 'rejected' | 'failed';

const LOG_KEY = 'sueca-lab-playlog-v1';
const LOGGING_KEY = 'sueca-lab-logging-enabled';
const REMOTE_SHARING_KEY = 'sueca-lab-remote-sharing-enabled';
const DEAL_LIMIT = 2_000;
const QUOTA_TRIM_RETRIES = 3;

let unsavedLog: PlayLogDealRecord[] | undefined;

function mean(values: number[]): number | null {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

export function createPlayLogDealRecord(
  state: WasmGameState,
  dealNumber: number,
  moveHistory: PlayLogMove[],
): PlayLogDealRecord {
  const rulesTriggered = new Set<string>();
  const earlyGaps: number[] = [];
  const lateGaps: number[] = [];
  let humanMatchedAi = 0;
  const humanDecisions = moveHistory.map(({ trickNumber, seatInTrick, playedCard, snapshot, playedEval }) => {
    const aiPick = snapshot?.neural_card ?? null;
    const ruleId = snapshot && isExplicitHandbookRule(snapshot.primary_rule)
      ? snapshot.primary_rule
      : null;
    const evaluated = snapshot && !snapshot.forced && aiPick !== null ? playedEval : null;
    if (ruleId) rulesTriggered.add(ruleId);
    if (evaluated) {
      if (playedCard === aiPick) humanMatchedAi += 1;
      if (trickNumber < 5) earlyGaps.push(evaluated.regret_pts);
      else lateGaps.push(evaluated.regret_win_pp);
    }

    return {
      trick: trickNumber,
      seatInTrick,
      played: playedCard,
      aiPick,
      rulePick: snapshot?.handbook_card ?? null,
      ruleId,
      regretPts: evaluated?.regret_pts ?? null,
      regretWinPp: evaluated?.regret_win_pp ?? null,
    };
  });

  return {
    version: 1,
    recordedAtIso: new Date().toISOString(),
    dealNumber,
    trump: state.trump,
    partnerBot: state.bot_types[2],
    leftBot: state.bot_types[1],
    rightBot: state.bot_types[3],
    usPoints: state.team_02_score,
    themPoints: state.team_13_score,
    outcome: state.winner_team === 0 ? 'win' : state.winner_team === 1 ? 'loss' : 'draw',
    gamePointsDelta: state.game_points_02 - state.game_points_13,
    humanFreeMoves: earlyGaps.length + lateGaps.length,
    humanMatchedAi,
    avgEarlyRegretPts: mean(earlyGaps),
    avgLateRegretPp: mean(lateGaps),
    rulesTriggered: [...rulesTriggered],
    humanDecisions,
  };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isIntegerIn(value: unknown, min: number, max: number): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= min && value <= max;
}

function isGap(value: unknown, max: number): boolean {
  return value === null || (typeof value === 'number' && value >= 0 && value <= max);
}

function isRuleId(value: unknown): boolean {
  return typeof value === 'string' && /^[a-z][a-z0-9_]{1,40}$/.test(value);
}

function isIsoTimestamp(value: unknown): boolean {
  if (typeof value !== 'string' || value.length > 40) return false;
  const timestamp = new Date(value);
  return Number.isFinite(timestamp.getTime()) && timestamp.toISOString() === value;
}

function gamePointsForTeam(points: number): number {
  if (points === 120) return 4;
  if (points >= 91) return 2;
  return points >= 61 ? 1 : 0;
}

function isHumanDecision(value: unknown): value is HumanDecision {
  return isObject(value)
    && Object.keys(value).length === 8
    && isIntegerIn(value.trick, 0, 9)
    && isIntegerIn(value.seatInTrick, 1, 4)
    && isIntegerIn(value.played, 0, 39)
    && (value.aiPick === null || isIntegerIn(value.aiPick, 0, 39))
    && (value.rulePick === null || isIntegerIn(value.rulePick, 0, 39))
    && (value.ruleId === null || isRuleId(value.ruleId))
    && isGap(value.regretPts, 121)
    && isGap(value.regretWinPp, 100.1);
}

function isDealRecord(value: unknown): value is PlayLogDealRecord {
  return isObject(value)
    && Object.keys(value).length === 17
    && value.version === 1
    && isIsoTimestamp(value.recordedAtIso)
    && isIntegerIn(value.dealNumber, 0, Number.MAX_SAFE_INTEGER)
    && isIntegerIn(value.trump, 0, 3)
    && isIntegerIn(value.partnerBot, 0, 4)
    && isIntegerIn(value.leftBot, 0, 4)
    && isIntegerIn(value.rightBot, 0, 4)
    && isIntegerIn(value.usPoints, 0, 120)
    && isIntegerIn(value.themPoints, 0, 120)
    && value.usPoints + value.themPoints === 120
    && value.outcome === (value.usPoints > value.themPoints ? 'win' : value.usPoints < value.themPoints ? 'loss' : 'draw')
    && value.gamePointsDelta === gamePointsForTeam(value.usPoints) - gamePointsForTeam(value.themPoints)
    && isIntegerIn(value.humanFreeMoves, 0, 10)
    && isIntegerIn(value.humanMatchedAi, 0, value.humanFreeMoves)
    && isGap(value.avgEarlyRegretPts, 121)
    && isGap(value.avgLateRegretPp, 100.1)
    && Array.isArray(value.rulesTriggered)
    && value.rulesTriggered.length <= 10
    && value.rulesTriggered.every(isRuleId)
    && Array.isArray(value.humanDecisions)
    && value.humanFreeMoves <= value.humanDecisions.length
    && value.humanDecisions.length <= 10
    && value.humanDecisions.every(isHumanDecision);
}

export function loadPlayLog(): PlayLogDealRecord[] {
  if (unsavedLog) return unsavedLog;
  try {
    const saved: unknown = JSON.parse(window.localStorage.getItem(LOG_KEY) ?? '[]');
    return Array.isArray(saved) ? saved.filter(isDealRecord).slice(-DEAL_LIMIT) : [];
  } catch {
    return [];
  }
}

export function isQuotaExceededError(error: unknown): boolean {
  return isObject(error) && (
    error.name === 'QuotaExceededError' || error.name === 'NS_ERROR_DOM_QUOTA_REACHED'
    || error.code === 22 || error.code === 1014
  );
}

export function appendPlayLog(record: PlayLogDealRecord): { records: PlayLogDealRecord[]; persisted: boolean } {
  const records = [...loadPlayLog(), record].slice(-DEAL_LIMIT);
  let retained = records;
  for (let attempt = 0; attempt <= QUOTA_TRIM_RETRIES; attempt += 1) {
    try {
      window.localStorage.setItem(LOG_KEY, JSON.stringify(retained));
      unsavedLog = undefined;
      return { records: retained, persisted: true };
    } catch (error) {
      if (!isQuotaExceededError(error)
        || retained.length <= 1 || attempt === QUOTA_TRIM_RETRIES) break;
      retained = retained.slice(Math.ceil(retained.length / 5));
    }
  }
  unsavedLog = records;
  return { records, persisted: false };
}

export async function submitPlayLogDeal(record: PlayLogDealRecord): Promise<SubmitPlayLogResult> {
  try {
    const recordedAt = new Date(record.recordedAtIso);
    recordedAt.setUTCSeconds(0, 0);
    const payload = { ...record, recordedAtIso: recordedAt.toISOString() };
    const response = await fetch('/api/playlog', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      mode: 'same-origin',
      keepalive: true,
      body: JSON.stringify(payload),
    });
    if (response.ok) return 'ok';
    return [400, 403, 413, 415].includes(response.status) ? 'rejected' : 'failed';
  } catch {
    return 'failed';
  }
}

export function clearPlayLog(): boolean {
  try {
    window.localStorage.removeItem(LOG_KEY);
    unsavedLog = undefined;
    return true;
  } catch {
    return false;
  }
}

export function loadLoggingEnabled(): boolean {
  try {
    return window.localStorage.getItem(LOGGING_KEY) !== 'false';
  } catch {
    return true;
  }
}

export function saveLoggingEnabled(enabled: boolean): void {
  try {
    window.localStorage.setItem(LOGGING_KEY, String(enabled));
  } catch {
    // The setting still applies for the current page.
  }
}

export function loadRemoteSharingEnabled(): boolean {
  try {
    return window.localStorage.getItem(REMOTE_SHARING_KEY) === 'true';
  } catch {
    return false;
  }
}

export function saveRemoteSharingEnabled(enabled: boolean): void {
  try {
    window.localStorage.setItem(REMOTE_SHARING_KEY, String(enabled));
  } catch {
    // The setting still applies for the current page.
  }
}

export function summarizePlayLog(records: PlayLogDealRecord[]) {
  const totalDeals = records.length;
  let neuralPartnerDeals = 0;
  let neuralPartnerWins = 0;
  let points = 0;
  let freeMoves = 0;
  let matchedAi = 0;
  const missedRules = new Map<string, number>();

  for (const record of records) {
    if (record.partnerBot === 0) {
      neuralPartnerDeals += 1;
      if (record.outcome === 'win') neuralPartnerWins += 1;
    }
    points += record.usPoints;
    freeMoves += record.humanFreeMoves;
    matchedAi += record.humanMatchedAi;
    for (const { ruleId, rulePick, played } of record.humanDecisions) {
      if (ruleId && rulePick !== null && played !== rulePick) {
        const handbookRule = ruleIdFromPrimaryRule(ruleId);
        missedRules.set(handbookRule, (missedRules.get(handbookRule) ?? 0) + 1);
      }
    }
  }

  const [topRuleMistake] = [...missedRules].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  return {
    totalDeals,
    neuralPartnerDeals,
    neuralPartnerWinRate: neuralPartnerDeals ? (100 * neuralPartnerWins) / neuralPartnerDeals : null,
    averageTeamPoints: totalDeals ? points / totalDeals : null,
    aiAgreementPercentage: freeMoves ? (100 * matchedAi) / freeMoves : null,
    topRuleMistake: topRuleMistake ? { ruleId: topRuleMistake[0], count: topRuleMistake[1] } : null,
  };
}

export function exportPlayLogJson(records: PlayLogDealRecord[]): string {
  return JSON.stringify({ schema: 'sueca-lab-playlog', version: 1, deals: records }, null, 2) + '\n';
}

