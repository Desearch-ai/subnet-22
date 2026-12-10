import type { ActivityFilters } from '@/api/queries/keys'
import type { Kind } from '@/api/types'
import { DEFAULT_KIND, KIND_PARAM } from './kinds'
import { ACTIVITY_PATH } from './paths'

export type Preset = '1h' | '6h' | '24h' | '7d'

export const PRESETS: readonly { value: Preset; label: string; hours: number }[] = [
  { value: '1h', label: 'Last hour', hours: 1 },
  { value: '6h', label: '6 hours', hours: 6 },
  { value: '24h', label: '24 hours', hours: 24 },
  { value: '7d', label: '7 days', hours: 168 },
]

export const DEFAULT_PRESET: Preset = '1h'
export const PRESET_PARAM = 'last'
export const FROM_PARAM = 'from'
export const TO_PARAM = 'to'
export const MAX_WINDOW_S = 168 * 3600

/** Either the last few hours up to now, or a fixed period in seconds. */
export type TimeWindow = { preset: Preset } | { since: number; until: number }

const UTC_PARAM = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})Z$/

/** A time in a link, in UTC so a shared link means the same period everywhere: 2026-10-22T18:00Z. */
export function formatUtcParam(seconds: number): string {
  return `${new Date(seconds * 1000).toISOString().slice(0, 16)}Z`
}

export function parseUtcParam(text: string | null): number | null {
  const parts = text === null ? null : UTC_PARAM.exec(text)
  if (parts === null) return null
  const [year, month, day, hour, minute] = parts.slice(1).map(Number)
  return Date.UTC(Number(year), Number(month) - 1, day, hour, minute) / 1000
}

/** What a datetime-local input shows for a time, in UTC. */
export function toUtcInput(seconds: number): string {
  return new Date(seconds * 1000).toISOString().slice(0, 16)
}

export function fromUtcInput(text: string): number | null {
  const at = Date.parse(`${text}Z`)
  return text === '' || Number.isNaN(at) ? null : Math.floor(at / 1000)
}

export function isPeriod(since: number | null, until: number | null): boolean {
  return since !== null && until !== null && since < until && until - since <= MAX_WINDOW_S
}

export function readWindow(params: URLSearchParams): TimeWindow {
  const since = parseUtcParam(params.get(FROM_PARAM))
  const until = parseUtcParam(params.get(TO_PARAM))
  if (since !== null && until !== null && isPeriod(since, until)) return { since, until }
  const preset = PRESETS.find((each) => each.value === params.get(PRESET_PARAM))
  return { preset: preset?.value ?? DEFAULT_PRESET }
}

/** Writes a window into the link, leaving its other parameters alone. */
export function writeWindow(params: URLSearchParams, window: TimeWindow): URLSearchParams {
  const updated = new URLSearchParams(params)
  for (const name of [PRESET_PARAM, FROM_PARAM, TO_PARAM]) updated.delete(name)
  if ('preset' in window) {
    if (window.preset !== DEFAULT_PRESET) updated.set(PRESET_PARAM, window.preset)
  } else {
    updated.set(FROM_PARAM, formatUtcParam(window.since))
    updated.set(TO_PARAM, formatUtcParam(window.until))
  }
  return updated
}

export function windowFilters(
  window: TimeWindow,
): Pick<ActivityFilters, 'hours' | 'since' | 'until'> {
  if ('since' in window) return { since: window.since, until: window.until }
  const hours = PRESETS.find((each) => each.value === window.preset)?.hours ?? 1
  return { hours }
}

export function activityPath(kind: Kind, window: TimeWindow): string {
  const params = writeWindow(
    new URLSearchParams(kind === DEFAULT_KIND ? {} : { [KIND_PARAM]: kind }),
    window,
  )
  const query = params.toString()
  return query === '' ? ACTIVITY_PATH : `${ACTIVITY_PATH}?${query}`
}

const periodFormat = new Intl.DateTimeFormat('en-GB', {
  day: '2-digit',
  month: 'short',
  hour: '2-digit',
  minute: '2-digit',
  timeZone: 'UTC',
})

export function formatPeriod(since: number, until: number): string {
  return `${periodFormat.formatRange(new Date(since * 1000), new Date(until * 1000))} UTC`
}
