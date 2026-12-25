import React from 'react';
import { cardRank, cardSuit } from '../types';

export interface CardProps {
  card: number;
  trumpSuit?: number;
  interactive?: boolean;
  playable?: boolean;
  isWinning?: boolean;
  hintTag?: 'both' | 'neural' | 'handbook' | null;
  size?: 'hand' | 'table' | 'mini';
  throwSeat?: number;
  onClick?: () => void;
}

export const Card: React.FC<CardProps> = ({
  card,
  trumpSuit,
  interactive = false,
  playable = true,
  isWinning = false,
  hintTag = null,
  size = 'hand',
  throwSeat,
  onClick,
}) => {
  const suit = cardSuit(card);
  const rank = cardRank(card);
  const isTrump = trumpSuit !== undefined && suit.index === trumpSuit;

  const classes = [
    'sueca-card',
    `sueca-card--${size}`,
    suit.isRed ? 'sueca-card--red' : 'sueca-card--ink',
    isTrump ? 'sueca-card--trump' : '',
    isWinning ? 'sueca-card--winning' : '',
    interactive && playable ? 'sueca-card--playable' : '',
    interactive && !playable ? 'sueca-card--locked' : '',
    hintTag ? `sueca-card--hint-${hintTag}` : '',
    throwSeat !== undefined ? `throw-from-${throwSeat}` : '',
  ]
    .filter(Boolean)
    .join(' ');

  const hintLabel =
    hintTag === 'both'
      ? 'Both'
      : hintTag === 'neural'
        ? 'v3'
        : hintTag === 'handbook'
          ? 'Rule'
          : null;

  const content = (
    <>
      {hintLabel && <span className={`card-hint-tag card-hint-tag--${hintTag}`}>{hintLabel}</span>}
      <div className="card-corner card-corner--tl">
        <span className="card-rank">{rank.label}</span>
        <span className="card-suit">{suit.symbol}</span>
      </div>

      <div className="card-center" aria-hidden="true">
        <span className="card-center-suit">{suit.symbol}</span>
        {isTrump && <span className="card-trump-dot" title="Trump suit">★</span>}
      </div>

      <div className="card-corner card-corner--br" aria-hidden="true">
        <span className="card-rank">{rank.label}</span>
        <span className="card-suit">{suit.symbol}</span>
      </div>

      {rank.points > 0 && size !== 'mini' && (
        <span className="card-pts-chip" aria-hidden="true">
          {rank.points}
        </span>
      )}
    </>
  );

  if (interactive) {
    const ariaText = `${rank.name} of ${suit.name}${isTrump ? ', trump' : ''}${
      rank.points > 0 ? `, ${rank.points} points` : ''
    }${!playable ? ', not legal to play' : ''}`;
    return (
      <button
        type="button"
        className={classes}
        disabled={!playable}
        aria-label={ariaText}
        onClick={playable ? onClick : undefined}
      >
        {content}
      </button>
    );
  }

  return (
    <div className={classes} aria-label={`${rank.name} of ${suit.name}`}>
      {content}
    </div>
  );
};

export const CardBackFan: React.FC<{
  count: number;
  orientation: 'horizontal' | 'vertical';
}> = ({ count, orientation }) => {
  const shown = Math.min(count, 10);
  if (shown === 0) {
    return <span className="hand-empty-label">0 cards</span>;
  }
  return (
    <div
      className={`card-back-fan card-back-fan--${orientation}`}
      aria-label={`${count} cards remaining`}
    >
      {Array.from({ length: shown }, (_, i) => (
        <span
          key={i}
          className="azulejo-back"
          style={
            orientation === 'horizontal'
              ? { marginLeft: i === 0 ? 0 : -15 }
              : { marginTop: i === 0 ? 0 : -22 }
          }
        />
      ))}
    </div>
  );
};

export default Card;
