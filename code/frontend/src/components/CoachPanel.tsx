import React, { useState } from 'react';
import {
  DILEMMA_META,
  primaryRuleLabel,
  ruleIdFromPrimaryRule,
} from '../data/handbookData';
import {
  type HumanCoachSnapshot,
  type MoveReviewEntry,
  type NeuralLoadStatus,
  formatCard,
} from '../types';

interface CoachPanelProps {
  neuralStatus: NeuralLoadStatus;
  latestPulse: {
    winProb: number;
    tieProb: number;
    lossProb: number;
    ptsEv: number;
    trickNumber: number;
  } | null;
  liveSnapshot: HumanCoachSnapshot | null;
  moveHistory: MoveReviewEntry[];
  onOpenRule: (ruleId: string, wisdomId?: string) => void;
}

export const CoachPanel: React.FC<CoachPanelProps> = ({
  neuralStatus,
  latestPulse,
  liveSnapshot,
  moveHistory,
  onOpenRule,
}) => {
  const [radarOpen, setRadarOpen] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);

  const activeReviewIndex =
    selectedIdx !== null && selectedIdx < moveHistory.length
      ? selectedIdx
      : moveHistory.length - 1;
  const activeReview = activeReviewIndex >= 0 ? moveHistory[activeReviewIndex] : null;

  const formatGap = (review: MoveReviewEntry) => {
    if (review.snapshot.forced) return { label: 'Forced move', tone: 'muted' as const };
    if (!review.playedEval) return { label: 'Handbook-only mode', tone: 'muted' as const };
    if (review.snapshot.neural_objective === 'points') {
      const gap = review.playedEval.regret_pts;
      if (gap < 0.05) return { label: 'Best move (0.0 pts gap)', tone: 'good' as const };
      if (gap < 1.0) return { label: `-${gap.toFixed(1)} expected pts`, tone: 'warn' as const };
      return { label: `-${gap.toFixed(1)} expected pts`, tone: 'bad' as const };
    }
    const gapPp = review.playedEval.regret_win_pp;
    if (gapPp < 0.15) return { label: 'Best move (0.0 pp gap)', tone: 'good' as const };
    if (gapPp < 2.5) return { label: `-${gapPp.toFixed(1)} pp win chance`, tone: 'warn' as const };
    return { label: `-${gapPp.toFixed(1)} pp win chance`, tone: 'bad' as const };
  };

  const getReviewRuleLink = (review: MoveReviewEntry) => {
    const firstDilemma = review.snapshot.dilemmas[0];
    if (firstDilemma && DILEMMA_META[firstDilemma]) {
      return {
        ruleId: DILEMMA_META[firstDilemma].ruleId,
        wisdomId: DILEMMA_META[firstDilemma].wisdomId,
        title: DILEMMA_META[firstDilemma].badge,
      };
    }
    return {
      ruleId: ruleIdFromPrimaryRule(review.snapshot.primary_rule),
      wisdomId: undefined,
      title: primaryRuleLabel(review.snapshot.primary_rule),
    };
  };

  return (
    <div className="coach-panel">
      {/* Win Probability Pulse */}
      <div className="panel-card">
        <div className="panel-card-header">
          <h3>Win Probability Pulse</h3>
          <span className={`status-chip status-chip--${neuralStatus}`}>
            {neuralStatus === 'ready'
              ? 'v3_s2 live'
              : neuralStatus === 'loading'
                ? 'Loading v3_s2...'
                : 'Handbook fallback'}
          </span>
        </div>

        {latestPulse ? (
          <>
            <div className="pulse-metrics">
              <div className="pulse-big">
                <span className="pulse-val">{Math.round(latestPulse.winProb * 100)}%</span>
                <span className="pulse-sub">Win</span>
              </div>
              <div className="pulse-secondary">
                <span>Tie {Math.round(latestPulse.tieProb * 100)}%</span>
                <span>Loss {Math.round(latestPulse.lossProb * 100)}%</span>
              </div>
              <div className="pulse-ev">
                <span className="pulse-ev-val">{latestPulse.ptsEv.toFixed(1)}</span>
                <span className="pulse-sub">Est. pts</span>
              </div>
            </div>

            <div className="pulse-bar" aria-label="Estimated win, tie, and loss probabilities">
              <div
                className="pulse-seg pulse-seg--win"
                style={{ width: `${Math.max(2, latestPulse.winProb * 100)}%` }}
              />
              <div
                className="pulse-seg pulse-seg--tie"
                style={{ width: `${latestPulse.tieProb * 100}%` }}
              />
              <div
                className="pulse-seg pulse-seg--loss"
                style={{ width: `${Math.max(2, latestPulse.lossProb * 100)}%` }}
              />
            </div>

            <p className="panel-footnote">
              Direct v3_s2 estimate from your turn on trick {latestPulse.trickNumber + 1}. Uses
              only your hand and public plays.
            </p>
          </>
        ) : (
          <p className="panel-empty">
            {neuralStatus === 'fallback'
              ? 'Neural weights unavailable; playing with validated Handbook (F+Clean2) rules.'
              : 'Play your first turn to see live win probability and expected card points.'}
          </p>
        )}
      </div>

      {/* Post-Move Instant Review */}
      <div className="panel-card">
        <div className="panel-card-header">
          <h3>Move Review</h3>
          {moveHistory.length > 0 && (
            <div className="review-stepper">
              <button
                type="button"
                className="stepper-btn"
                disabled={activeReviewIndex <= 0}
                onClick={() => setSelectedIdx(Math.max(0, activeReviewIndex - 1))}
                aria-label="Previous move"
              >
                ‹
              </button>
              <span className="stepper-label">
                T{activeReview!.trickNumber + 1} ({activeReviewIndex + 1}/{moveHistory.length})
              </span>
              <button
                type="button"
                className="stepper-btn"
                disabled={activeReviewIndex >= moveHistory.length - 1}
                onClick={() =>
                  setSelectedIdx(Math.min(moveHistory.length - 1, activeReviewIndex + 1))
                }
                aria-label="Next move"
              >
                ›
              </button>
            </div>
          )}
        </div>

        {activeReview ? (
          (() => {
            const gap = formatGap(activeReview);
            const link = getReviewRuleLink(activeReview);
            const snap = activeReview.snapshot;
            const nnCard = snap.neural_card;
            const hbCard = snap.handbook_card;
            return (
              <div className="review-body">
                <div className="review-headline">
                  <span className="review-context">{link.title}</span>
                  <span className={`gap-badge gap-badge--${gap.tone}`}>{gap.label}</span>
                </div>

                <div className="review-comparison-grid">
                  <div className="review-cell">
                    <span className="review-cell-label">You played</span>
                    <strong className="review-card-code">{formatCard(activeReview.playedCard)}</strong>
                  </div>
                  <div className="review-cell">
                    <span className="review-cell-label">Handbook</span>
                    <strong className="review-card-code">{formatCard(hbCard)}</strong>
                  </div>
                  {nnCard !== null && (
                    <div className="review-cell">
                      <span className="review-cell-label">Neural v3</span>
                      <strong className="review-card-code">{formatCard(nnCard)}</strong>
                    </div>
                  )}
                </div>

                {activeReview.playedEval && nnCard !== null && (
                  <p className="review-detail">
                    {snap.neural_objective === 'points'
                      ? `Early game (tricks 1–5): v3_s2 evaluates expected card points (${activeReview.playedEval.q_pts.toFixed(
                          1,
                        )} vs ${activeReview.bestNeuralEval?.q_pts.toFixed(1)} pts).`
                      : `Late game (tricks 6–10): v3_s2 optimizes strict win chance (${(
                          activeReview.playedEval.q_win_prob * 100
                        ).toFixed(1)}% vs ${((activeReview.bestNeuralEval?.q_win_prob ?? 0) * 100).toFixed(
                          1,
                        )}%).`}
                  </p>
                )}

                {snap.coach_disagrees && nnCard !== null && (
                  <div className="disagree-callout">
                    <div className="disagree-title">When the coach disagrees</div>
                    <p>
                      Handbook ({primaryRuleLabel(snap.primary_rule)}) chooses{' '}
                      <strong>{formatCard(hbCard)}</strong>, while Neural v3 prefers{' '}
                      <strong>{formatCard(nnCard)}</strong> using full play history and card
                      beliefs.
                    </p>
                  </div>
                )}

                <button
                  type="button"
                  className="evidence-link-btn"
                  onClick={() => onOpenRule(link.ruleId, link.wisdomId)}
                >
                  See the handbook evidence →
                </button>
              </div>
            );
          })()
        ) : (
          <p className="panel-empty">
            After each card you play, your decision is compared against both the validated Handbook
            rules and Neural v3 without spoilers beforehand.
          </p>
        )}
      </div>

      {/* Hidden-Card Belief Radar */}
      <div className="panel-card">
        <button
          type="button"
          className="accordion-header"
          onClick={() => setRadarOpen((prev) => !prev)}
          aria-expanded={radarOpen}
        >
          <span>Hidden-Card Belief Radar</span>
          <span className="accordion-meta">
            {liveSnapshot?.hidden_beliefs.length
              ? `${liveSnapshot.hidden_beliefs.length} key cards`
              : 'Public estimates'}
            {' · '}
            {radarOpen ? 'Hide' : 'Show'}
          </span>
        </button>

        {radarOpen && (
          <div className="radar-body">
            {liveSnapshot && liveSnapshot.hidden_beliefs.length > 0 ? (
              <>
                <p className="panel-footnote">
                  Estimated ownership of unseen Trumps, Aces, and Sevens inferred purely from
                  public plays and revealed voids.
                </p>
                <div className="radar-table-wrap">
                  <table className="radar-table">
                    <thead>
                      <tr>
                        <th>Card</th>
                        <th>Opp L</th>
                        <th>Partner</th>
                        <th>Opp R</th>
                      </tr>
                    </thead>
                    <tbody>
                      {liveSnapshot.hidden_beliefs.map((item) => (
                        <tr key={item.card}>
                          <td>
                            <span
                              className={`radar-card-pill ${item.is_trump ? 'is-trump' : ''}`}
                            >
                              {formatCard(item.card)}
                            </span>
                          </td>
                          <td>{Math.round(item.seat1_prob * 100)}%</td>
                          <td className="radar-partner">{Math.round(item.seat2_prob * 100)}%</td>
                          <td>{Math.round(item.seat3_prob * 100)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <p className="panel-empty">
                Wait for your turn with Neural v3 loaded to inspect estimated card locations.
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default CoachPanel;
