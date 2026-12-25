import React, { useState } from 'react';
import { getHandbookContent } from '../data/handbookData';
import { COPY, type Locale } from '../i18n';
import {
  type HumanCoachSnapshot,
  type WasmGameState,
  botShortName,
  formatCard,
  getSuits,
  isExplicitHandbookRule,
  seatLabel,
} from '../types';
import { Card, CardBackFan } from './Card';

interface TableArenaProps {
  locale: Locale;
  gameState: WasmGameState;
  visualTrickCards: number[];
  visualTrickSeats: number[];
  visualTrickWinner: number | null;
  trickBanner: { winner: number; points: number } | null;
  coachSnapshot: HumanCoachSnapshot | null;
  hintsEnabled: boolean;
  onToggleHints: () => void;
  onPlayCard: (card: number) => void;
  onOpenRule: (ruleId: string, wisdomId?: string) => void;
  onOpenCoachReview: () => void;
  hasLastReview: boolean;
  isThinking: boolean;
  canInspectSeat: (seat: number) => boolean;
  inspectedSeat: number | null;
  onInspectSeat: (seat: number) => void;
}

const VoidPills: React.FC<{ voidMask: number; trump: number; locale: Locale }> = ({
  voidMask,
  trump,
  locale,
}) => {
  const suits = getSuits(locale);
  const voidSuits = suits.filter((s) => (voidMask & (1 << s.index)) !== 0);
  if (voidSuits.length === 0) return null;
  return (
    <div className="void-pills" title={COPY[locale].table.voidTitle}>
      {voidSuits.map((s) => (
        <span
          key={s.index}
          className={`void-pill ${s.isRed ? 'void-pill--red' : ''} ${
            s.index === trump ? 'void-pill--trump' : ''
          }`}
        >
          {locale === 'pt' ? `Sem ${s.symbol}` : `Out ${s.symbol}`}
        </span>
      ))}
    </div>
  );
};

export const TableArena: React.FC<TableArenaProps> = ({
  locale,
  gameState,
  visualTrickCards,
  visualTrickSeats,
  visualTrickWinner,
  trickBanner,
  coachSnapshot,
  hintsEnabled,
  onToggleHints,
  onPlayCard,
  onOpenRule,
  onOpenCoachReview,
  hasLastReview,
  isThinking,
  canInspectSeat,
  inspectedSeat,
  onInspectSeat,
}) => {
  const [showLastTrick, setShowLastTrick] = useState(false);
  const copy = COPY[locale];
  const suits = getSuits(locale);
  const dilemmaMap = getHandbookContent(locale).dilemmas;

  const isPlayerTurn = gameState.current_player === 0 && !gameState.is_over && !trickBanner;
  const legalSet = new Set(gameState.legal_moves);

  const ledSuitMeta = gameState.led_suit < 4 ? suits[gameState.led_suit] : null;
  const turnStatusText = gameState.is_over
    ? copy.table.dealComplete
    : trickBanner
      ? copy.table.seatWonPoints(seatLabel(trickBanner.winner, locale), trickBanner.points)
      : isPlayerTurn
        ? ledSuitMeta
          ? copy.table.followSuitTurn(ledSuitMeta.symbol, ledSuitMeta.name)
          : copy.table.leadTurn
        : copy.table.seatThinking(seatLabel(gameState.current_player, locale));

  const getPlayedForSeat = (seat: number) => {
    const idx = visualTrickSeats.indexOf(seat);
    if (idx === -1) return null;
    return { card: visualTrickCards[idx], order: idx };
  };

  const ruleApplies = coachSnapshot ? isExplicitHandbookRule(coachSnapshot.primary_rule) : false;

  const getHintTag = (card: number): 'both' | 'neural' | 'handbook' | null => {
    if (!hintsEnabled || !isPlayerTurn || !coachSnapshot || coachSnapshot.forced) {
      return null;
    }
    const isNeural = coachSnapshot.neural_card === card;
    const isHandbook = ruleApplies && coachSnapshot.handbook_card === card;
    if (isNeural && isHandbook) return 'both';
    if (isNeural) return 'neural';
    if (isHandbook) return 'handbook';
    return null;
  };

  const activeDilemmas =
    isPlayerTurn && coachSnapshot && !coachSnapshot.forced
      ? coachSnapshot.dilemmas
          .map((id) => dilemmaMap[id])
          .filter((item): item is NonNullable<typeof item> => Boolean(item))
      : [];

  const hintSentence = (() => {
    if (!hintsEnabled || !isPlayerTurn || !coachSnapshot) return null;
    if (coachSnapshot.forced) {
      return copy.table.forcedHint(formatCard(coachSnapshot.handbook_card));
    }
    const hb = formatCard(coachSnapshot.handbook_card);
    if (coachSnapshot.neural_card !== null) {
      const nn = formatCard(coachSnapshot.neural_card);
      if (!ruleApplies) {
        return copy.table.aiOnlyHint(nn);
      }
      if (coachSnapshot.neural_card === coachSnapshot.handbook_card) {
        return copy.table.bothHint(nn);
      }
      return copy.table.splitHint(nn, hb);
    }
    return copy.table.handbookHint(hb);
  })();

  const renderSeatCard = (seat: 1 | 2 | 3, orientation: 'horizontal' | 'vertical') => {
    const active = gameState.current_player === seat && !gameState.is_over && !trickBanner;
    const role = seatLabel(seat, locale);
    const count = gameState.other_hands_sizes[seat] ?? 0;
    const showInspect = canInspectSeat(seat);
    return (
      <div className={`seat-panel seat-panel--${seat}`}>
        <div
          className={`seat-badge ${active ? 'seat-badge--active' : ''} ${
            seat === 2 ? 'seat-badge--ally' : ''
          }`}
        >
          <div className="seat-badge-top">
            <span className="seat-role">{role}</span>
            <span className="seat-count">{count}</span>
          </div>
          <div className="seat-badge-sub">
            <span className="seat-bot-name">
              {botShortName(gameState.bot_types[seat], gameState.neural_loaded, locale)}
            </span>
            {showInspect && (
              <button
                type="button"
                className={`seat-inspect-btn ${inspectedSeat === seat ? 'is-active' : ''}`}
                onClick={() => onInspectSeat(seat)}
                title={copy.table.inspectEarlyAiTitle}
              >
                {locale === 'pt' ? 'Rede' : 'Net'}
              </button>
            )}
          </div>
          <VoidPills voidMask={gameState.voids[seat] ?? 0} trump={gameState.trump} locale={locale} />
        </div>
        <CardBackFan count={count} orientation={orientation} locale={locale} />
      </div>
    );
  };

  return (
    <section className="table-stage" aria-label={copy.table.ariaLabel}>
      <div className="felt-surface">
        <div className="table-seat-top">{renderSeatCard(2, 'horizontal')}</div>

        <div className="table-middle-row">
          <div className="table-seat-side">{renderSeatCard(1, 'vertical')}</div>

          <div className="trick-mat">
            <div className="trick-mat-ring">
              {([0, 1, 2, 3] as const).map((seat) => {
                const played = getPlayedForSeat(seat);
                if (!played) return null;
                return (
                  <div
                    key={`${seat}-${played.card}`}
                    className={`trick-slot trick-slot--${seat}`}
                    style={{ zIndex: 10 + played.order }}
                  >
                    <Card
                      card={played.card}
                      locale={locale}
                      trumpSuit={gameState.trump}
                      size="table"
                      isWinning={visualTrickWinner === seat}
                      throwSeat={seat}
                    />
                  </div>
                );
              })}

              {visualTrickCards.length === 0 && !trickBanner && (
                <div className="trick-empty-cue">
                  <span className="trick-empty-suit">{suits[gameState.trump].symbol}</span>
                  <span>{copy.table.trickLabel(Math.min(gameState.trick_number + 1, 10))}</span>
                </div>
              )}
            </div>

            <div className="trick-meta-row">
              {gameState.trick_points > 0 && !trickBanner && (
                <span className="trick-pts-pill">
                  {copy.table.pointsOnTable(gameState.trick_points)}
                </span>
              )}
              {trickBanner && (
                <span
                  className={`trick-won-pill ${
                    trickBanner.winner % 2 === 0 ? 'trick-won-pill--us' : 'trick-won-pill--them'
                  }`}
                >
                  {copy.table.seatWonPoints(seatLabel(trickBanner.winner, locale), trickBanner.points)}
                </span>
              )}
              {gameState.last_trick && (
                <button
                  type="button"
                  className="last-trick-toggle"
                  onClick={() => setShowLastTrick((prev) => !prev)}
                >
                  {showLastTrick ? copy.table.hideLastTrick : copy.table.lastTrick}
                </button>
              )}
            </div>

            {showLastTrick && gameState.last_trick && (
              <div className="last-trick-popover" role="region" aria-label={copy.table.lastTrickAria}>
                <div className="last-trick-header">
                  <span>
                    {copy.table.wonBy(
                      seatLabel(gameState.last_trick.winner, locale),
                      gameState.last_trick.points,
                    )}
                  </span>
                  <button
                    type="button"
                    className="last-trick-close"
                    onClick={() => setShowLastTrick(false)}
                    aria-label={copy.table.closeLastTrick}
                  >
                    x
                  </button>
                </div>
                <div className="last-trick-cards">
                  {gameState.last_trick.cards.map((card, i) => {
                    const seat = gameState.last_trick!.seats[i];
                    return (
                      <div key={card} className="last-trick-item">
                        <Card
                          card={card}
                          locale={locale}
                          trumpSuit={gameState.trump}
                          size="mini"
                          isWinning={seat === gameState.last_trick!.winner}
                        />
                        <span className="last-trick-seat">{seatLabel(seat, locale)}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          <div className="table-seat-side">{renderSeatCard(3, 'vertical')}</div>
        </div>

        <div className="player-dock">
          <div className="turn-bar">
            <div className={`turn-pill ${isPlayerTurn ? 'turn-pill--your-turn' : ''}`}>
              <span className={`turn-dot ${isThinking ? 'is-pulsing' : ''}`} />
              <span>{turnStatusText}</span>
            </div>

            <div className="turn-controls">
              <button
                type="button"
                className={`hint-toggle-btn ${hintsEnabled ? 'is-on' : ''}`}
                onClick={onToggleHints}
                aria-pressed={hintsEnabled}
              >
                {hintsEnabled ? copy.table.hintsOn : copy.table.hintsOff}
              </button>
              {hasLastReview && (
                <button
                  type="button"
                  className="review-jump-btn"
                  onClick={onOpenCoachReview}
                >
                  {copy.table.reviewMove}
                </button>
              )}
            </div>
          </div>

          {(activeDilemmas.length > 0 || hintSentence) && (
            <div className="live-handbook-strip">
              <div className="dilemma-pills">
                {activeDilemmas.map((dilemma) => (
                  <button
                    key={dilemma.id}
                    type="button"
                    className="dilemma-pill"
                    onClick={() => onOpenRule(dilemma.ruleId, dilemma.wisdomId)}
                    title={copy.table.openEvidenceHint(dilemma.cue)}
                  >
                    <span className="dilemma-dot" aria-hidden="true" />
                    <span>{dilemma.badge}</span>
                  </button>
                ))}
              </div>
              {hintSentence && <p className="hint-sentence">{hintSentence}</p>}
            </div>
          )}

          <div className="player-hand-row" role="group" aria-label={copy.table.yourHandAria}>
            {gameState.player_hand.map((card) => {
              const playable = isPlayerTurn && legalSet.has(card);
              return (
                <Card
                  key={card}
                  card={card}
                  locale={locale}
                  trumpSuit={gameState.trump}
                  interactive
                  playable={playable}
                  hintTag={getHintTag(card)}
                  size="hand"
                  onClick={() => onPlayCard(card)}
                />
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
};

export default TableArena;
