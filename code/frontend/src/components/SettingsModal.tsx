import React, { useState } from 'react';
import { BOT_OPTIONS, type BotTypeId, type NeuralLoadStatus } from '../types';

interface SettingsModalProps {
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
  botTypes,
  botDelayMs,
  neuralStatus,
  onClose,
  onApply,
}) => {
  const [draftBots, setDraftBots] = useState<[BotTypeId, BotTypeId, BotTypeId]>(botTypes);
  const [draftDelay, setDraftDelay] = useState<number>(botDelayMs);
  const [seedInput, setSeedInput] = useState<string>('');

  const seats: Array<{ index: 0 | 1 | 2; label: string; role: string }> = [
    { index: 1, label: 'Partner', role: 'Seat 2 (Top · Your team)' },
    { index: 0, label: 'Opponent L', role: 'Seat 1 (Left)' },
    { index: 2, label: 'Opponent R', role: 'Seat 3 (Right)' },
  ];

  const handleApply = () => {
    const trimmed = seedInput.trim();
    const parsedSeed = trimmed ? Number.parseInt(trimmed, 10) : null;
    onApply({
      botTypes: draftBots,
      botDelayMs: draftDelay,
      customSeed: parsedSeed !== null && Number.isFinite(parsedSeed) && parsedSeed >= 0 ? parsedSeed : null,
    });
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Table settings">
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <h2>Table Configuration</h2>
            <p className="panel-footnote">
              Bots are pinned for the entire deal so opponents never switch mid-hand.
            </p>
          </div>
          <button type="button" className="icon-close-btn" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>

        <div className="preset-row">
          <button
            type="button"
            className="preset-btn"
            onClick={() => setDraftBots([0, 0, 0])}
          >
            All Neural v3
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => setDraftBots([1, 1, 1])}
          >
            All Handbook
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => setDraftBots([0, 1, 0])}
          >
            Handbook Partner vs Neural
          </button>
          <button
            type="button"
            className="preset-btn"
            onClick={() => setDraftBots([3, 3, 3])}
          >
            Legacy WANN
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
                {BOT_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.name} — {opt.badge}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>

        {neuralStatus !== 'ready' && draftBots.includes(0) && (
          <p className="settings-notice">
            {neuralStatus === 'loading'
              ? 'Neural v3 weights (2.4 MB) are still downloading; deals use Handbook until ready.'
              : 'Neural v3 weights failed to load; seats assigned to Neural v3 will play Handbook (F+Clean2).'}
          </p>
        )}

        <div className="settings-row-split">
          <label className="settings-field">
            <span className="settings-label">
              <strong>Bot Pace</strong>
            </span>
            <select
              className="settings-select"
              value={draftDelay}
              onChange={(e) => setDraftDelay(Number(e.target.value))}
            >
              <option value={320}>Fast (0.3s)</option>
              <option value={620}>Normal (0.6s)</option>
              <option value={950}>Relaxed (1.0s)</option>
            </select>
          </label>

          <label className="settings-field">
            <span className="settings-label">
              <strong>Deal Seed (optional)</strong>
            </span>
            <input
              type="text"
              inputMode="numeric"
              className="settings-input"
              placeholder="Random seed"
              value={seedInput}
              onChange={(e) => setSeedInput(e.target.value.replace(/[^0-9]/g, ''))}
            />
          </label>
        </div>

        <div className="modal-actions">
          <button type="button" className="btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="btn-primary" onClick={handleApply}>
            Apply &amp; Deal New Hand
          </button>
        </div>
      </div>
    </div>
  );
};

export default SettingsModal;
