import type { TextStyle } from 'react-native';

/**
 * Design tokens for the Long-COVID Support app.
 *
 * Single source of truth for colour, spacing, radius and type. Screens and
 * components import from here instead of redeclaring a local COLORS object.
 */

export const colors = {
  /* Surfaces */
  background: '#0F1311',
  chrome: '#131816',
  surface: '#171C19',
  inset: '#1E2522',
  line: '#262E2A',
  lineStrong: '#2C3531',
  divider: '#232A27',

  /* Ink */
  text: '#E9EFEB',
  textMuted: '#9EAAA4',
  textFaint: '#7B8882',
  textDim: '#6C7A74',

  /* Risk scale — reserved for risk and severity, never decorative */
  low: '#3FB27C',
  lowTint: '#163024',
  elevated: '#D9A441',
  elevatedTint: '#33280F',
  high: '#DB6A62',
  highTint: '#341C1A',

  /* Empty gauge zones, so an unreached zone still hints at its colour */
  elevatedTrack: '#23201A',
  highTrack: '#241B1A',

  /* Neutral mark for magnitude-only charts, so the risk hues stay reserved */
  chartMark: '#8FA79C',

  /* Ink that sits on a filled accent */
  onAccent: '#0B1A13',

  /* States */
  disabledSurface: '#1B241F',
  disabledText: '#6C8477',
  noticeText: '#E4B65A',
  noticeSurface: '#33280F',
  noticeBorder: '#574616',
} as const;

export const radius = {
  chip: 8,
  step: 10,
  input: 12,
  card: 16,
  pill: 999,
} as const;

export const space = {
  xs: 4,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 20,
  xxl: 24,
  xxxl: 32,
} as const;

/** Platform system font throughout; every figure uses tabular numerals. */
export const type = {
  metric: { fontSize: 46, fontWeight: '700', letterSpacing: -1.8, lineHeight: 48 },
  screenTitle: { fontSize: 26, fontWeight: '700', letterSpacing: -0.6, lineHeight: 30 },
  navTitle: { fontSize: 17, fontWeight: '600', letterSpacing: -0.2 },
  cardTitle: { fontSize: 16, fontWeight: '600', letterSpacing: -0.1 },
  body: { fontSize: 14, fontWeight: '400', lineHeight: 20 },
  label: { fontSize: 13, fontWeight: '600' },
  caption: { fontSize: 12, fontWeight: '400' },
  eyebrow: { fontSize: 11, fontWeight: '700', letterSpacing: 1 },
} as const;

export const tabular: TextStyle = { fontVariant: ['tabular-nums'] };

export type RiskLevel = 'low' | 'elevated' | 'high';

/**
 * Risk thresholds, unchanged from the original RiskBadge: 70%+ is high,
 * 30%-70% elevated, below 30% low.
 */
export function riskLevel(score: number): RiskLevel {
  if (score >= 0.7) return 'high';
  if (score >= 0.3) return 'elevated';
  return 'low';
}

/** Symptom scale is 1-6: 1-2 low, 3 elevated, 4 and up high. */
export function severityLevel(value: number): RiskLevel {
  if (value <= 2) return 'low';
  if (value <= 3) return 'elevated';
  return 'high';
}

export const riskColor: Record<RiskLevel, string> = {
  low: colors.low,
  elevated: colors.elevated,
  high: colors.high,
};

export const riskTint: Record<RiskLevel, string> = {
  low: colors.lowTint,
  elevated: colors.elevatedTint,
  high: colors.highTint,
};

export const riskName: Record<RiskLevel, string> = {
  low: 'Low',
  elevated: 'Elevated',
  high: 'High',
};

export const SEVERITY_LABELS: Record<number, string> = {
  1: 'None',
  2: 'Very mild',
  3: 'Mild',
  4: 'Moderate',
  5: 'Severe',
  6: 'Extreme',
};
