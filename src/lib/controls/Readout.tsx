import React from 'react';

export interface ReadoutProps {
  label: string;
  value: string | number;
  accent?: 'none' | 'primary' | 'secondary';
}

export const Readout: React.FC<ReadoutProps> = ({ label, value, accent = 'none' }) => {
  const accentClass =
    accent === 'primary'
      ? 'accent-primary'
      : accent === 'secondary'
        ? 'accent-secondary'
        : '';

  return (
    <span className="av-readout">
      <span className="av-readout-label">{label}</span>
      <span className={`av-readout-value ${accentClass}`}>{value}</span>
    </span>
  );
};

export const ReadoutGroup: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <div className="av-readout-group">{children}</div>
);
