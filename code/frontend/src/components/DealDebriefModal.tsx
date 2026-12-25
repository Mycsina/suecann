import React, { useState } from 'react';
import { primaryRuleLabel } from '../data/handbookData';
import { COPY, type Locale } from '../i18n';
import {
  type MoveReviewEntry,
  type WasmGameState,
  formatCard,
  isExplicitHandbookRule,
  seatLabel,
} from '../types';

interface DealDebriefModalProps {
  locale: Locale;
  gameState: WasmGameState;
  matchScoreUs: number;
  matchScoreThem: number;
  dealSeed: number;
  moveHistory: MoveReviewEntry[];
  onNextDeal: () => void;
  onReplayDeal: () => void;
  onNewMatch: () => void;
}

export const DealDebriefModal: React.FC<DealDebriefModalProps> = ({
  locale,
  gameState,
  matchScoreUs,
  matchScoreThem,
  dealSeed,
  moveHistory,
  onNextDeal,
  onReplayDeal,
  onNewMatch,
}) => {
  const [copied, setCopied] = useState(false);
  const copy = COPY[locale];

  const matchOver = matchScoreUs >= 4 || matchScoreThem >= 4;
  const dealOutcome =
    gameState.winner_team === 0
      ? gameState.game_points_02 === 4
        ? copy.debrief.bandeiraUs
        : gameState.game_points_02 === 2
          ? copy.debrief.capoteUs
          : copy.debrief.dealWon
      : gameState.winner_team === 1
        ? gameState.game_points_13 === 4
          ? copy.debrief.bandeiraThem
          : gameState.game_points_13 === 2
            ? copy.debrief.capoteThem
            : copy.debrief.dealLost
        : copy.debrief.draw;

  const nonForced = moveHistory.filter((m) => !m.snapshot.forced);
  const neuralEvaluated = nonForced.filter((m) => m.snapshot.neural_card !== null);
  const neuralMatches = neuralEvaluated.filter((m) => m.matchedNeural).length;

  const rankedGaps = [...neuralEvaluated]
    .map((entry) => {
      const isPts = entry.snapshot.neural_objective === 'points';
      const rawGap = isPts
        ? (entry.playedEval?.regret_pts ?? 0)
        : (entry.playedEval?.regret_win_pp ?? 0);
      const sortScore = isPts ? rawGap / 1.2 : rawGap;
      return { entry, isPts, rawGap, sortScore };
    })
    .filter((item) => item.rawGap >= 0.25)
    .sort((a, b) => b.sortScore - a.sortScore)
    .slice(0, 2);

  const triggeredRules = Array.from(
    new Set(
      nonForced
        .map((m) => m.snapshot.primary_rule)
        .filter((r) => isExplicitHandbookRule(r)),
    ),
  );

  const copySeed = () => {
    navigator.clipboard?.writeText(String(dealSeed)).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label={copy.debrief.ariaLabel}>
      <div className="modal-card modal-card--debrief">
        <div className="debrief-header">
          <div>
            <span className="debrief-kicker">
              {matchOver
                ? matchScoreUs >= 4
                  ? copy.debrief.matchVictory
                  : copy.debrief.matchComplete
                : copy.debrief.dealDebrief}
            </span>
            <h2>{dealOutcome}</h2>
          </div>
          <div className="debrief-match-pill">
            {copy.match} <strong>{matchScoreUs}</strong> / <strong>{matchScoreThem}</strong>
          </div>
        </div>

        <div className="debrief-score-strip">
          <div className="debrief-team debrief-team--us">
            <span>{copy.debrief.youAndPartner}</span>
            <strong>{gameState.team_02_score}</strong>
            <small>{copy.debrief.cardPoints}</small>
          </div>
          <div className="debrief-vs">{copy.debrief.totalDeckPoints}</div>
          <div className="debrief-team debrief-team--them">
            <span>{copy.debrief.opponents}</span>
            <strong>{gameState.team_13_score}</strong>
            <small>{copy.debrief.cardPoints}</small>
          </div>
        </div>

        <div className="debrief-stats-grid">
          <div className="debrief-stat">
            <span className="debrief-stat-label">{copy.debrief.neuralAgreement}</span>
            <strong>
              {neuralEvaluated.length > 0
                ? `${neuralMatches}/${neuralEvaluated.length} (${Math.round(
                    (neuralMatches / neuralEvaluated.length) * 100,
                  )}%)`
                : copy.debrief.notAvailable}
            </strong>
            <small>{copy.debrief.freeChoices}</small>
          </div>
          <div className="debrief-stat">
            <span className="debrief-stat-label">{copy.debrief.rulesSeenStat}</span>
            <strong>{triggeredRules.length}</strong>
            <small>{copy.debrief.triggeredThisHand}</small>
          </div>
        </div>

        {rankedGaps.length > 0 ? (
          <div className="debrief-section">
            <h4>{copy.debrief.biggestGapsHeading}</h4>
            <div className="gap-list">
              {rankedGaps.map(({ entry, isPts, rawGap }) => {
                const hasRule = isExplicitHandbookRule(entry.snapshot.primary_rule);
                return (
                  <div key={entry.trickNumber} className="gap-item">
                    <div className="gap-item-top">
                      <span>
                        {copy.debrief.trickMoveLine(
                          entry.trickNumber + 1,
                          seatLabel(0, locale),
                          formatCard(entry.playedCard),
                        )}
                      </span>
                      <span className="gap-loss">
                        {isPts
                          ? copy.coach.pointsGap(rawGap.toFixed(1))
                          : copy.coach.winGap(rawGap.toFixed(1))}
                      </span>
                    </div>
                    <p className="gap-item-sub">
                      {hasRule
                        ? copy.debrief.aiAndRuleLine(
                            formatCard(entry.snapshot.neural_card!),
                            formatCard(entry.snapshot.handbook_card),
                          )
                        : copy.debrief.aiPreferredLine(formatCard(entry.snapshot.neural_card!))}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        ) : (
          neuralEvaluated.length > 0 && (
            <div className="debrief-clean-banner">{copy.debrief.cleanHandBanner}</div>
          )
        )}

        {triggeredRules.length > 0 && (
          <div className="debrief-section">
            <h4>{copy.debrief.rulesSeenHeading}</h4>
            <div className="debrief-rule-chips">
              {triggeredRules.map((rule) => (
                <span key={rule} className="debrief-rule-chip">
                  {primaryRuleLabel(rule, locale)}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="debrief-seed-bar">
          <span>
            {copy.debrief.dealNumberLabel} <code>{dealSeed}</code>
          </span>
          <button type="button" className="text-btn" onClick={copySeed}>
            {copied ? copy.debrief.copied : copy.debrief.copyNumber}
          </button>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onReplayDeal}>
            {copy.debrief.replayDeal}
          </button>
          {matchOver ? (
            <button type="button" className="btn-primary" onClick={onNewMatch}>
              {copy.debrief.newMatch}
            </button>
          ) : (
            <button type="button" className="btn-primary" onClick={onNextDeal}>
              {copy.debrief.nextDeal}
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

export default DealDebriefModal;
