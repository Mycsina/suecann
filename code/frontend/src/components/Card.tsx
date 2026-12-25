import React from 'react';
import { COPY, type Locale } from '../i18n';
import { cardRank, cardSuit } from '../types';

export interface CardProps {
  card: number;
  locale: Locale;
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
  locale,
  trumpSuit,
  interactive = false,
  playable = true,
  isWinning = false,
  hintTag = null,
  size = 'hand',
  throwSeat,
  onClick,
}) => {
  const copy = COPY[locale];
  const suit = cardSuit(card, locale);
  const rank = cardRank(card, locale);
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
      ? copy.hintTags.both
      : hintTag === 'neural'
        ? copy.hintTags.neural
        : hintTag === 'handbook'
          ? copy.hintTags.handbook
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
        {isTrump && (
          <span className="card-trump-mark" title={copy.trump}>
            T
          </span>
        )}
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
    return (
      <button
        type="button"
        className={classes}
        disabled={!playable}
        aria-label={copy.cardAria(rank.name, suit.name, isTrump, rank.points, playable)}
        onClick={playable ? onClick : undefined}
      >
        {content}
      </button>
    );
  }

  return (
    <div
      className={classes}
      aria-label={copy.cardAria(rank.name, suit.name, isTrump, rank.points, true)}
    >
      {content}
    </div>
  );
};

export const CardBackFan: React.FC<{
  count: number;
  orientation: 'horizontal' | 'vertical';
  locale: Locale;
}> = ({ count, orientation, locale }) => {
  const copy = COPY[locale];
  const shown = Math.min(count, 10);
  if (shown === 0) {
    return <span className="hand-empty-label">{copy.zeroCards}</span>;
  }
  return (
    <div
      className={`card-back-fan card-back-fan--${orientation}`}
      aria-label={copy.cardsRemaining(count)}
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
