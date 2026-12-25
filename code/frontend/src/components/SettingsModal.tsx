import React, { useState } from 'react';
import { COPY, type Locale } from '../i18n';
import { type BotTypeId, type NeuralLoadStatus, getBotOptions } from '../types';

interface SettingsModalProps {
  locale: Locale;
  botTypes: [BotTypeId, BotTypeId, BotTypeId];
  botDelayMs: number;
  neuralStatus: NeuralLoadStatus;
  onClose: () => void;
  onApply: (config: {
    botTypes: [BotTypeId, BotTypeId, BotTypeId];
    botDelayMs: number;
    customSeed: number | null;
  }) => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  locale,
  botTypes,
  botDelayMs,
  neuralStatus,
  onClose,
  onApply,
}) => {
  const [draftBots, setDraftBots] = useState<[BotTypeId, BotTypeId, BotTypeId]>(botTypes);
  const [draftDelay, setDraftDelay] = useState<number>(botDelayMs);
  const [seedInput, setSeedInput] = useState<string>('');
  const copy = COPY[locale];
  const botOptions = getBotOptions(locale);

  const seats: Array<{ index: 0 | 1 | 2; label: string; role: string }> = [
    { index: 1, label: copy.seats.partner, role: copy.settings.seatRoles.partner },
    { index: 0, label: copy.seats.leftOpp, role: copy.settings.seatRoles.leftOpp },
    { index: 2, label: copy.seats.rightOpp, role: copy.settings.seatRoles.rightOpp },
  ];

  const handleApply = () => {
    const trimmed = seedInput.trim();
    const parsedSeed = trimmed ? Number.parseInt(trimmed, 10) : null;
    onApply({
      botTypes: draftBots,
      botDelayMs: draftDelay,
      customSeed:
        parsedSeed !== null && Number.isFinite(parsedSeed) && parsedSeed >= 0 ? parsedSeed : null,
    });
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={copy.settings.ariaLabel}
    >
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <h2>{copy.settings.heading}</h2>
            <p className="panel-footnote">{copy.settings.subtitle}</p>
          </div>
          <button
            type="button"
            className="icon-close-btn"
            onClick={onClose}
            aria-label={copy.settings.closeAria}
          >
            x
          </button>
        </div>

        <div className="preset-row">
          <button type="button" className="preset-btn" onClick={() => setDraftBots([0, 0, 0])}>
            {copy.settings.presets.allNeural}
          </button>
          <button type="button" className="preset-btn" onClick={() => setDraftBots([1, 1, 1])}>
            {copy.settings.presets.allHandbook}
          </button>
          <button type="button" className="preset-btn" onClick={() => setDraftBots([0, 1, 0])}>
            {copy.settings.presets.handbookPartner}
          </button>
          <button type="button" className="preset-btn" onClick={() => setDraftBots([3, 3, 3])}>
            {copy.settings.presets.legacyWann}
          </button>
        </div>

        <div className="settings-group">
          {seats.map(({ index, label, role }) => (
            <label key={label} className="settings-field">
              <span className="settings-label">
                <strong>{label}</strong>
                <small>{role}</small>
              </span>
              <select
                className="settings-select"
                value={draftBots[index]}
                onChange={(e) => {
                  const next = [...draftBots] as [BotTypeId, BotTypeId, BotTypeId];
                  next[index] = Number(e.target.value) as BotTypeId;
                  setDraftBots(next);
                }}
              >
                {botOptions.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.name} ({opt.badge})
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>

        {neuralStatus !== 'ready' && draftBots.includes(0) && (
          <p className="settings-notice">
            {neuralStatus === 'loading'
              ? copy.settings.neuralLoadingNotice
              : copy.settings.neuralFallbackNotice}
          </p>
        )}

        <div className="settings-row-split">
          <label className="settings-field">
            <span className="settings-label">
              <strong>{copy.settings.botSpeed}</strong>
            </span>
            <select
              className="settings-select"
              value={draftDelay}
              onChange={(e) => setDraftDelay(Number(e.target.value))}
            >
              <option value={320}>{copy.settings.speedFast}</option>
              <option value={620}>{copy.settings.speedNormal}</option>
              <option value={950}>{copy.settings.speedRelaxed}</option>
            </select>
          </label>

          <label className="settings-field">
            <span className="settings-label">
              <strong>{copy.settings.dealSeedOptional}</strong>
            </span>
            <input
              type="text"
              inputMode="numeric"
              className="settings-input"
              placeholder={copy.settings.randomSeedPlaceholder}
              value={seedInput}
              onChange={(e) => setSeedInput(e.target.value.replace(/[^0-9]/g, ''))}
            />
          </label>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onClose}>
            {copy.settings.cancel}
          </button>
          <button type="button" className="btn-primary" onClick={handleApply}>
            {copy.settings.apply}
          </button>
        </div>
      </div>
    </div>
  );
};

export default SettingsModal;
