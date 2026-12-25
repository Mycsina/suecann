import React, { useState } from 'react';
import {
  getHandbookContent,
  primaryRuleLabel,
  ruleIdFromPrimaryRule,
} from '../data/handbookData';
import { COPY, type Locale } from '../i18n';
import {
  type HumanCoachSnapshot,
  type MoveReviewEntry,
  type NeuralLoadStatus,
  formatCard,
  isExplicitHandbookRule,
} from '../types';

interface CoachPanelProps {
  locale: Locale;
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
  locale,
  neuralStatus,
  latestPulse,
  liveSnapshot,
  moveHistory,
  onOpenRule,
}) => {
  const [radarOpen, setRadarOpen] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const copy = COPY[locale];
  const dilemmaMap = getHandbookContent(locale).dilemmas;

  const activeReviewIndex =
    selectedIdx !== null && selectedIdx < moveHistory.length
      ? selectedIdx
      : moveHistory.length - 1;
  const activeReview = activeReviewIndex >= 0 ? moveHistory[activeReviewIndex] : null;

  const formatGap = (review: MoveReviewEntry) => {
    if (review.snapshot.forced) return { label: copy.coach.forcedMove, tone: 'muted' as const };
    if (!review.playedEval) return { label: copy.coach.ruleOnlyMode, tone: 'muted' as const };
    if (review.snapshot.neural_objective === 'points') {
      const gap = review.playedEval.regret_pts;
      if (gap < 0.05) return { label: copy.coach.bestMovePoints, tone: 'good' as const };
      if (gap < 1.0) return { label: copy.coach.pointsGap(gap.toFixed(1)), tone: 'warn' as const };
      return { label: copy.coach.pointsGap(gap.toFixed(1)), tone: 'bad' as const };
    }
    const gapPp = review.playedEval.regret_win_pp;
    if (gapPp < 0.15) return { label: copy.coach.bestMoveWin, tone: 'good' as const };
    if (gapPp < 2.5) return { label: copy.coach.winGap(gapPp.toFixed(1)), tone: 'warn' as const };
    return { label: copy.coach.winGap(gapPp.toFixed(1)), tone: 'bad' as const };
  };

  const getReviewRuleLink = (review: MoveReviewEntry) => {
    const firstDilemma = review.snapshot.dilemmas[0];
    if (firstDilemma && dilemmaMap[firstDilemma]) {
      return {
        ruleId: dilemmaMap[firstDilemma].ruleId,
        wisdomId: dilemmaMap[firstDilemma].wisdomId,
        title: dilemmaMap[firstDilemma].badge,
        hasRuleLink: true,
      };
    }
    const explicit = isExplicitHandbookRule(review.snapshot.primary_rule);
    return {
      ruleId: ruleIdFromPrimaryRule(review.snapshot.primary_rule),
      wisdomId: undefined,
      title: primaryRuleLabel(review.snapshot.primary_rule, locale),
      hasRuleLink: explicit,
    };
  };

  return (
    <div className="coach-panel">
      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.coach.winProbabilityHeading}</h3>
          <span className={`status-chip status-chip--${neuralStatus}`}>
            {neuralStatus === 'ready'
              ? copy.coach.statusReady
              : neuralStatus === 'loading'
                ? copy.coach.statusLoading
                : copy.coach.statusFallback}
          </span>
        </div>

        {latestPulse ? (
          <>
            <div className="pulse-metrics">
              <div className="pulse-big">
                <span className="pulse-val">{Math.round(latestPulse.winProb * 100)}%</span>
                <span className="pulse-sub">{copy.coach.winLabel}</span>
              </div>
              <div className="pulse-secondary">
                <span>
                  {copy.coach.tieLabel} {Math.round(latestPulse.tieProb * 100)}%
                </span>
                <span>
                  {copy.coach.lossLabel} {Math.round(latestPulse.lossProb * 100)}%
                </span>
              </div>
              <div className="pulse-ev">
                <span className="pulse-ev-val">{latestPulse.ptsEv.toFixed(1)}</span>
                <span className="pulse-sub">{copy.coach.estimatedPoints}</span>
              </div>
            </div>

            <div className="pulse-bar" aria-label={copy.coach.pulseAria}>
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
              {copy.coach.pulseFootnote(latestPulse.trickNumber + 1)}
            </p>
          </>
        ) : (
          <p className="panel-empty">
            {neuralStatus === 'fallback'
              ? copy.coach.pulseFallbackEmpty
              : copy.coach.pulseWaitingEmpty}
          </p>
        )}
      </div>

      <div className="panel-card">
        <div className="panel-card-header">
          <h3>{copy.coach.moveReviewHeading}</h3>
          {moveHistory.length > 0 && (
            <div className="review-stepper">
              <button
                type="button"
                className="stepper-btn"
                disabled={activeReviewIndex <= 0}
                onClick={() => setSelectedIdx(Math.max(0, activeReviewIndex - 1))}
                aria-label={copy.coach.prevMoveAria}
              >
                &lt;
              </button>
              <span className="stepper-label">
                {copy.coach.trickCounter(
                  activeReview!.trickNumber + 1,
                  activeReviewIndex + 1,
                  moveHistory.length,
                )}
              </span>
              <button
                type="button"
                className="stepper-btn"
                disabled={activeReviewIndex >= moveHistory.length - 1}
                onClick={() =>
                  setSelectedIdx(Math.min(moveHistory.length - 1, activeReviewIndex + 1))
                }
                aria-label={copy.coach.nextMoveAria}
              >
                &gt;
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
            const explicitRule = isExplicitHandbookRule(snap.primary_rule);
            const showRuleColumn = explicitRule || nnCard === null;
            const realDisagreement = explicitRule && snap.coach_disagrees && nnCard !== null;

            return (
              <div className="review-body">
                <div className="review-headline">
                  <span className="review-context">{link.title}</span>
                  <span className={`gap-badge gap-badge--${gap.tone}`}>{gap.label}</span>
                </div>

                <div
                  className={`review-comparison-grid ${
                    !showRuleColumn ? 'review-comparison-grid--two' : ''
                  }`}
                >
                  <div className="review-cell">
                    <span className="review-cell-label">{copy.coach.youPlayed}</span>
                    <strong className="review-card-code">
                      {formatCard(activeReview.playedCard)}
                    </strong>
                  </div>
                  {nnCard !== null && (
                    <div className="review-cell">
                      <span className="review-cell-label">{copy.coach.neuralChoice}</span>
                      <strong className="review-card-code">{formatCard(nnCard)}</strong>
                    </div>
                  )}
                  {showRuleColumn && (
                    <div className="review-cell">
                      <span className="review-cell-label">{copy.coach.handbookChoice}</span>
                      <strong className="review-card-code">{formatCard(hbCard)}</strong>
                    </div>
                  )}
                </div>

                {activeReview.playedEval && nnCard !== null && (
                  <p className="review-detail">
                    {snap.neural_objective === 'points'
                      ? copy.coach.earlyGameDetail(
                          activeReview.playedEval.q_pts.toFixed(1),
                          (activeReview.bestNeuralEval?.q_pts ?? 0).toFixed(1),
                        )
                      : copy.coach.lateGameDetail(
                          (activeReview.playedEval.q_win_prob * 100).toFixed(1),
                          ((activeReview.bestNeuralEval?.q_win_prob ?? 0) * 100).toFixed(1),
                        )}
                  </p>
                )}

                {!explicitRule && !snap.forced && nnCard !== null && (
                  <p className="panel-footnote">{copy.coach.noRuleAppliesNote}</p>
                )}

                {realDisagreement && (
                  <div className="disagree-callout">
                    <div className="disagree-title">{copy.coach.disagreeHeading}</div>
                    <p>
                      {copy.coach.disagreeBody(
                        primaryRuleLabel(snap.primary_rule, locale),
                        formatCard(hbCard),
                        formatCard(nnCard),
                      )}
                    </p>
                  </div>
                )}

                {link.hasRuleLink && (
                  <button
                    type="button"
                    className="evidence-link-btn"
                    onClick={() => onOpenRule(link.ruleId, link.wisdomId)}
                  >
                    {copy.coach.seeEvidence}
                  </button>
                )}
              </div>
            );
          })()
        ) : (
          <p className="panel-empty">{copy.coach.reviewEmpty}</p>
        )}
      </div>

      <div className="panel-card">
        <button
          type="button"
          className="accordion-header"
          onClick={() => setRadarOpen((prev) => !prev)}
          aria-expanded={radarOpen}
        >
          <span>{copy.coach.radarHeading}</span>
          <span className="accordion-meta">
            {liveSnapshot?.hidden_beliefs.length
              ? copy.coach.radarCardsCount(liveSnapshot.hidden_beliefs.length)
              : copy.coach.radarPublicLabel}
            {', '}
            {radarOpen ? copy.coach.hide : copy.coach.show}
          </span>
        </button>

        {radarOpen && (
          <div className="radar-body">
            {liveSnapshot && liveSnapshot.hidden_beliefs.length > 0 ? (
              <>
                <p className="panel-footnote">{copy.coach.radarFootnote}</p>
                <div className="radar-table-wrap">
                  <table className="radar-table">
                    <thead>
                      <tr>
                        <th>{copy.coach.radarCardCol}</th>
                        <th>{copy.seats.leftOppShort}</th>
                        <th>{copy.seats.partner}</th>
                        <th>{copy.seats.rightOppShort}</th>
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
              <p className="panel-empty">{copy.coach.radarEmpty}</p>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

export default CoachPanel;
