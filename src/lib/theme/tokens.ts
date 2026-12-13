/**
 * Swiss Instrument — Core Design Tokens
 * Pure white canvas, zero-noise background, sharp 0px geometry,
 * Oscilloscope Teal (#0F728A) & Amber (#B45D0E) signal accents.
 */
export const SWISS_INSTRUMENT_TOKENS = {
  name: 'Swiss Instrument',
  colors: {
    bg: '#FFFFFF',
    surface: '#F6F7F9',
    canvasBg: '#FFFFFF',
    ink: '#111315',
    inkMuted: '#5B626B',
    inkSubtle: '#8E96A0',
    border: 'rgba(17, 19, 21, 0.10)',
    borderStrong: 'rgba(17, 19, 21, 0.26)',
    accentPrimary: '#0F728A',
    accentSecondary: '#B45D0E',
    accentTertiary: '#3E6B96',
    accentSoft: 'rgba(15, 114, 138, 0.11)',
    accentSecondarySoft: 'rgba(180, 93, 14, 0.11)',
  },
  typography: {
    display: "'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif",
    body: "'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif",
    mono: "'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif",
  },
  strokes: {
    fine: 1.0,
    main: 1.75,
    bold: 2.5,
  },
  radius: {
    sm: '0px',
    md: '0px',
    lg: '0px',
  },
} as const;

export type VizTokens = typeof SWISS_INSTRUMENT_TOKENS;
