import React, { useState } from 'react';
import { primaryRuleLabel } from '../data/handbookData';
import { type MoveReviewEntry, type WasmGameState, formatCard, seatLabel } from '../types';

interface DealDebriefModalProps {
  gameState: WasmGameState;
  matchScoreUs: number;
  matchScoreThem: number;
  dealSeed: number;
  moveHistory: MoveReviewEntry[];
  onNextDeal: () => void;
  onReplayDeal: () => void;
  onNewMatch: () => void;
  onInspectRule: (ruleId: string) => void;
}

export const DealDebriefModal: React.FC<DealDebriefModalProps> = ({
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

  const matchOver = matchScoreUs >= 4 || matchScoreThem >= 4;
  const dealOutcome =
    gameState.winner_team === 0
      ? gameState.game_points_02 === 4
        ? 'Bandeira! (+4 GP)'
        : gameState.game_points_02 === 2
          ? 'Capote! (+2 GP)'
          : 'Deal Won (+1 GP)'
      : gameState.winner_team === 1
        ? gameState.game_points_13 === 4
          ? 'Opponents Bandeira (+4 GP)'
          : gameState.game_points_13 === 2
            ? 'Opponents Capote (+2 GP)'
            : 'Deal Lost (+1 GP Them)'
        : 'Draw (60 – 60)';

  const nonForced = moveHistory.filter((m) => !m.snapshot.forced);
  const neuralEvaluated = nonForced.filter((m) => m.snapshot.neural_card !== null);
  const neuralMatches = neuralEvaluated.filter((m) => m.matchedNeural).length;
  const handbookMatches = nonForced.filter((m) => m.matchedHandbook).length;

  // Rank largest decision gaps separately without summing win probabilities across turns.
  const rankedGaps = [...neuralEvaluated]
    .map((entry) => {
      const isPts = entry.snapshot.neural_objective === 'points';
      const rawGap = isPts
        ? (entry.playedEval?.regret_pts ?? 0)
        : (entry.playedEval?.regret_win_pp ?? 0);
      // Normalize only for sorting priority (120 pts ~ 100 pp scale) while displaying exact native units.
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
        .filter((r) => r !== 'baseline' && r !== 'forced'),
    ),
  );

  const copySeed = () => {
    navigator.clipboard?.writeText(String(dealSeed)).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Deal debrief">
      <div className="modal-card modal-card--debrief">
        <div className="debrief-header">
          <div>
            <span className="debrief-kicker">
              {matchOver
                ? matchScoreUs >= 4
                  ? 'Match Victory'
                  : 'Match Complete'
                : 'Deal Debrief'}
            </span>
            <h2>{dealOutcome}</h2>
          </div>
          <div className="debrief-match-pill">
            Match <strong>{matchScoreUs}</strong> – <strong>{matchScoreThem}</strong>
          </div>
        </div>

        <div className="debrief-score-strip">
          <div className="debrief-team debrief-team--us">
            <span>You &amp; Partner</span>
            <strong>{gameState.team_02_score}</strong>
            <small>card points</small>
          </div>
          <div className="debrief-vs">120 pts</div>
          <div className="debrief-team debrief-team--them">
            <span>Opponents</span>
            <strong>{gameState.team_13_score}</strong>
            <small>card points</small>
          </div>
        </div>

        <div className="debrief-stats-grid">
          <div className="debrief-stat">
            <span className="debrief-stat-label">Neural v3 agreement</span>
            <strong>
              {neuralEvaluated.length > 0
                ? `${neuralMatches}/${neuralEvaluated.length} (${Math.round(
                    (neuralMatches / neuralEvaluated.length) * 100,
                  )}%)`
                : 'N/A'}
            </strong>
            <small>non-forced turns</small>
          </div>
          <div className="debrief-stat">
            <span className="debrief-stat-label">Handbook agreement</span>
            <strong>
              {nonForced.length > 0
                ? `${handbookMatches}/${nonForced.length} (${Math.round(
                    (handbookMatches / nonForced.length) * 100,
                  )}%)`
                : 'N/A'}
            </strong>
            <small>F+Clean2 rules</small>
          </div>
        </div>

        {rankedGaps.length > 0 ? (
          <div className="debrief-section">
            <h4>Biggest Decision Gaps</h4>
            <div className="gap-list">
              {rankedGaps.map(({ entry, isPts, rawGap }) => (
                <div key={entry.trickNumber} className="gap-item">
                  <div className="gap-item-top">
                    <span>
                      Trick {entry.trickNumber + 1} · {seatLabel(0)} played{' '}
                      <strong>{formatCard(entry.playedCard)}</strong>
                    </span>
                    <span className="gap-loss">
                      {isPts
                        ? `−${rawGap.toFixed(1)} expected pts`
                        : `−${rawGap.toFixed(1)} pp win chance`}
                    </span>
                  </div>
                  <p className="gap-item-sub">
                    Neural v3 preferred{' '}
                    <strong>{formatCard(entry.snapshot.neural_card!)}</strong> · Handbook preferred{' '}
                    <strong>{formatCard(entry.snapshot.handbook_card)}</strong>
                  </p>
                </div>
              ))}
            </div>
          </div>
        ) : (
          neuralEvaluated.length > 0 && (
            <div className="debrief-clean-banner">
              Clean hand — no decision deviated meaningfully from Neural v3.
            </div>
          )
        )}

        {triggeredRules.length > 0 && (
          <div className="debrief-section">
            <h4>Handbook Rules Seen This Deal</h4>
            <div className="debrief-rule-chips">
              {triggeredRules.map((rule) => (
                <span key={rule} className="debrief-rule-chip">
                  {primaryRuleLabel(rule)}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="debrief-seed-bar">
          <span>Deal seed: <code>{dealSeed}</code></span>
          <button type="button" className="text-btn" onClick={copySeed}>
            {copied ? 'Copied' : 'Copy seed'}
          </button>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onReplayDeal}>
            Replay Deal
          </button>
          {matchOver ? (
            <button type="button" className="btn-primary" onClick={onNewMatch}>
              New Match
            </button>
          ) : (
            <button type="button" className="btn-primary" onClick={onNextDeal}>
              Next Deal →
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

export default DealDebriefModal;
