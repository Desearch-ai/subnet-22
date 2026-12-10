import { describe, expect, it } from 'vitest'
import {
  activityPath,
  formatPeriod,
  formatUtcParam,
  fromUtcInput,
  parseUtcParam,
  readWindow,
  toUtcInput,
  windowFilters,
  writeWindow,
} from './window'

const EVENING = Date.UTC(2026, 9, 22, 18, 0) / 1000

describe('UTC link times', () => {
  it('round-trips a minute in UTC and rejects anything else', () => {
    expect(formatUtcParam(EVENING)).toBe('2026-10-22T18:00Z')
    expect(parseUtcParam('2026-10-22T18:00Z')).toBe(EVENING)
    expect(parseUtcParam('2026-10-22 18:00')).toBeNull()
    expect(parseUtcParam(null)).toBeNull()
  })

  it('shows and reads a datetime-local input in UTC', () => {
    expect(toUtcInput(EVENING)).toBe('2026-10-22T18:00')
    expect(fromUtcInput('2026-10-22T18:00')).toBe(EVENING)
    expect(fromUtcInput('')).toBeNull()
  })
})

describe('the window in the link', () => {
  it('is a fixed period when both ends are valid, else the chosen or default preset', () => {
    const period = new URLSearchParams('from=2026-10-22T18:00Z&to=2026-10-22T18:25Z&kind=embed')
    expect(readWindow(period)).toEqual({ since: EVENING, until: EVENING + 25 * 60 })
    expect(readWindow(new URLSearchParams('last=24h'))).toEqual({ preset: '24h' })
    expect(readWindow(new URLSearchParams('from=2026-10-22T18:25Z&to=2026-10-22T18:00Z'))).toEqual({
      preset: '1h',
    })
    expect(readWindow(new URLSearchParams('last=forever'))).toEqual({ preset: '1h' })
  })

  it('writes one form or the other and keeps unrelated parameters', () => {
    const before = new URLSearchParams('kind=embed&last=6h')
    const period = writeWindow(before, { since: EVENING, until: EVENING + 900 })
    expect(period.toString()).toBe('kind=embed&from=2026-10-22T18%3A00Z&to=2026-10-22T18%3A15Z')
    expect(writeWindow(period, { preset: '1h' }).toString()).toBe('kind=embed')
    expect(writeWindow(period, { preset: '7d' }).get('last')).toBe('7d')
  })

  it('asks the API for hours back from now, or a fixed period', () => {
    expect(windowFilters({ preset: '24h' })).toEqual({ hours: 24 })
    expect(windowFilters({ since: 1, until: 2 })).toEqual({ since: 1, until: 2 })
  })
})

describe('links and labels', () => {
  it('links to the activity page with only the parameters that differ from the defaults', () => {
    expect(activityPath('crawl', { preset: '1h' })).toBe('/activity')
    expect(activityPath('embed', { preset: '24h' })).toBe('/activity?kind=embed&last=24h')
  })

  it('names a period in UTC', () => {
    expect(formatPeriod(EVENING, EVENING + 25 * 60)).toBe('22 Oct, 18:00–18:25 UTC')
  })
})
