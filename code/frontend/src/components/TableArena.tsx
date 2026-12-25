import React, { useState } from 'react';
import { DILEMMA_META } from '../data/handbookData';
import {
  type HumanCoachSnapshot,
  SUITS,
  type WasmGameState,
  botShortName,
  formatCard,
  seatLabel,
} from '../types';
import { Card, CardBackFan } from './Card';

interface TableArenaProps {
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

const VoidPills: React.FC<{ voidMask: number; trump: number }> = ({ voidMask, trump }) => {
  const voidSuits = SUITS.filter((s) => (voidMask & (1 << s.index)) !== 0);
  if (voidSuits.length === 0) return null;
  return (
    <div className="void-pills" title="Publicly revealed voids">
      {voidSuits.map((s) => (
        <span
          key={s.index}
          className={`void-pill ${s.isRed ? 'void-pill--red' : ''} ${
            s.index === trump ? 'void-pill--trump' : ''
          }`}
        >
          Ø{s.symbol}
        </span>
      ))}
    </div>
  );
};

export const TableArena: React.FC<TableArenaProps> = ({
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

  const isPlayerTurn = gameState.current_player === 0 && !gameState.is_over && !trickBanner;
  const legalSet = new Set(gameState.legal_moves);

  const ledSuitMeta = gameState.led_suit < 4 ? SUITS[gameState.led_suit] : null;
  const turnStatusText = gameState.is_over
    ? 'Deal complete'
    : trickBanner
      ? `${seatLabel(trickBanner.winner)} takes +${trickBanner.points} pts`
      : isPlayerTurn
        ? ledSuitMeta
          ? `Your turn · Follow ${ledSuitMeta.symbol} ${ledSuitMeta.name}`
          : 'Your turn · Lead any card'
        : `${seatLabel(gameState.current_player)} is thinking...`;

  const getPlayedForSeat = (seat: number) => {
    const idx = visualTrickSeats.indexOf(seat);
    if (idx === -1) return null;
    return { card: visualTrickCards[idx], order: idx };
  };

  const getHintTag = (card: number): 'both' | 'neural' | 'handbook' | null => {
    if (!hintsEnabled || !isPlayerTurn || !coachSnapshot || coachSnapshot.forced) {
      return null;
    }
    const isNeural = coachSnapshot.neural_card === card;
    const isHandbook = coachSnapshot.handbook_card === card;
    if (isNeural && isHandbook) return 'both';
    if (isNeural) return 'neural';
    if (isHandbook) return 'handbook';
    return null;
  };

  const activeDilemmas =
    isPlayerTurn && coachSnapshot && !coachSnapshot.forced
      ? coachSnapshot.dilemmas
          .map((id) => DILEMMA_META[id])
          .filter((item): item is NonNullable<typeof item> => Boolean(item))
      : [];

  const hintSentence = (() => {
    if (!hintsEnabled || !isPlayerTurn || !coachSnapshot) return null;
    if (coachSnapshot.forced) {
      return `Only one legal card (${formatCard(coachSnapshot.handbook_card)}).`;
    }
    const hb = formatCard(coachSnapshot.handbook_card);
    if (coachSnapshot.neural_card !== null) {
      const nn = formatCard(coachSnapshot.neural_card);
      if (coachSnapshot.neural_card === coachSnapshot.handbook_card) {
        return `Both Neural v3 and Handbook favor ${nn}.`;
      }
      return `Neural v3 prefers ${nn}; Handbook prefers ${hb}.`;
    }
    return `Handbook favors ${hb}.`;
  })();

  const renderSeatCard = (seat: 1 | 2 | 3, orientation: 'horizontal' | 'vertical') => {
    const active = gameState.current_player === seat && !gameState.is_over && !trickBanner;
    const role = seat === 2 ? 'Partner' : seat === 1 ? 'Opponent L' : 'Opponent R';
    const count = gameState.other_hands_sizes[seat] ?? 0;
    const showInspect = canInspectSeat(seat);
    return (
      <div className={`seat-panel seat-panel--${seat}`}>
        <div className={`seat-badge ${active ? 'seat-badge--active' : ''} ${seat === 2 ? 'seat-badge--ally' : ''}`}>
          <div className="seat-badge-top">
            <span className="seat-role">{role}</span>
            <span className="seat-count">{count}</span>
          </div>
          <div className="seat-badge-sub">
            <span className="seat-bot-name">
              {botShortName(gameState.bot_types[seat], gameState.neural_loaded)}
            </span>
            {showInspect && (
              <button
                type="button"
                className={`seat-inspect-btn ${inspectedSeat === seat ? 'is-active' : ''}`}
                onClick={() => onInspectSeat(seat)}
                title="Inspect legacy WANN network (Research mode)"
              >
                WANN
              </button>
            )}
          </div>
          <VoidPills voidMask={gameState.voids[seat] ?? 0} trump={gameState.trump} />
        </div>
        <CardBackFan count={count} orientation={orientation} />
      </div>
    );
  };

  return (
    <section className="table-stage" aria-label="Sueca card table">
      <div className="felt-surface">
        {/* Top seat: Partner (Seat 2) */}
        <div className="table-seat-top">{renderSeatCard(2, 'horizontal')}</div>

        {/* Middle row: Left (Seat 1), Center Trick Mat, Right (Seat 3) */}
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
                  <span className="trick-empty-suit">{SUITS[gameState.trump].symbol}</span>
                  <span>Trick {Math.min(gameState.trick_number + 1, 10)}</span>
                </div>
              )}
            </div>

            <div className="trick-meta-row">
              {gameState.trick_points > 0 && !trickBanner && (
                <span className="trick-pts-pill">{gameState.trick_points} pts on table</span>
              )}
              {trickBanner && (
                <span
                  className={`trick-won-pill ${
                    trickBanner.winner % 2 === 0 ? 'trick-won-pill--us' : 'trick-won-pill--them'
                  }`}
                >
                  {seatLabel(trickBanner.winner)} won +{trickBanner.points} pts
                </span>
              )}
              {gameState.last_trick && (
                <button
                  type="button"
                  className="last-trick-toggle"
                  onClick={() => setShowLastTrick((prev) => !prev)}
                >
                  {showLastTrick ? 'Hide last trick' : 'Last trick'}
                </button>
              )}
            </div>

            {showLastTrick && gameState.last_trick && (
              <div className="last-trick-popover" role="region" aria-label="Previous trick">
                <div className="last-trick-header">
                  <span>
                    Won by <strong>{seatLabel(gameState.last_trick.winner)}</strong> (+
                    {gameState.last_trick.points} pts)
                  </span>
                  <button
                    type="button"
                    className="last-trick-close"
                    onClick={() => setShowLastTrick(false)}
                    aria-label="Close previous trick"
                  >
                    ×
                  </button>
                </div>
                <div className="last-trick-cards">
                  {gameState.last_trick.cards.map((card, i) => {
                    const seat = gameState.last_trick!.seats[i];
                    return (
                      <div key={card} className="last-trick-item">
                        <Card
                          card={card}
                          trumpSuit={gameState.trump}
                          size="mini"
                          isWinning={seat === gameState.last_trick!.winner}
                        />
                        <span className="last-trick-seat">{seatLabel(seat)}</span>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          <div className="table-seat-side">{renderSeatCard(3, 'vertical')}</div>
        </div>

        {/* Turn Status + Contextual Live Handbook Strip */}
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
                Hints {hintsEnabled ? 'On' : 'Off'}
              </button>
              {hasLastReview && (
                <button
                  type="button"
                  className="review-jump-btn"
                  onClick={onOpenCoachReview}
                >
                  Review move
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
                    title={`${dilemma.cue} Click to open the Handbook evidence.`}
                  >
                    <span className="dilemma-dot" aria-hidden="true" />
                    <span>{dilemma.badge}</span>
                  </button>
                ))}
              </div>
              {hintSentence && <p className="hint-sentence">{hintSentence}</p>}
            </div>
          )}

          {/* Player's Hand (Seat 0) */}
          <div className="player-hand-row" role="group" aria-label="Your hand">
            {gameState.player_hand.map((card) => {
              const playable = isPlayerTurn && legalSet.has(card);
              return (
                <Card
                  key={card}
                  card={card}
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
