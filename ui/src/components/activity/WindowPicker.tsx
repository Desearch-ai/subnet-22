import { type SubmitEvent, useState } from 'react'
import { Button } from '@/components/ui/Button'
import { Input } from '@/components/ui/Input'
import { type Segment, SegmentedControl } from '@/components/ui/SegmentedControl'
import {
  fromUtcInput,
  isPeriod,
  PRESETS,
  type Preset,
  type TimeWindow,
  toUtcInput,
} from '@/lib/window'

const CUSTOM = 'custom'
const HOUR_S = 3600

interface WindowPickerProps {
  window: TimeWindow
  shown: { since: number; until: number } | undefined
  onChange: (window: TimeWindow) => void
}

/** Presets that follow the clock, or a fixed period typed in UTC. */
export function WindowPicker({ window, shown, onChange }: WindowPickerProps) {
  const fixed = 'since' in window ? window : undefined
  const start = fixed ?? shown
  const [from, setFrom] = useState(() => (start ? toUtcInput(start.since) : ''))
  const [to, setTo] = useState(() => (start ? toUtcInput(start.until) : ''))
  const since = fromUtcInput(from)
  const until = fromUtcInput(to)
  const valid = isPeriod(since, until)
  const segments: Segment<Preset | typeof CUSTOM>[] = [
    ...PRESETS.map(({ value, label }) => ({ value, label })),
    ...(fixed ? [{ value: CUSTOM, label: 'Period' } as const] : []),
  ]
  const submit = (event: SubmitEvent) => {
    event.preventDefault()
    if (since !== null && until !== null && valid) onChange({ since, until })
  }
  return (
    <div className="flex flex-wrap items-center gap-2">
      <SegmentedControl
        label="Period"
        segments={segments}
        value={'preset' in window ? window.preset : CUSTOM}
        onChange={(value) => {
          if (value !== CUSTOM) onChange({ preset: value })
        }}
      />
      <form onSubmit={submit} className="flex flex-wrap items-center gap-2">
        <Input
          type="datetime-local"
          aria-label="From"
          value={from}
          onChange={(event) => {
            setFrom(event.target.value)
            const next = fromUtcInput(event.target.value)
            if (next !== null && (until === null || until <= next)) setTo(toUtcInput(next + HOUR_S))
          }}
        />
        <span className="text-ink-faint text-xs">to</span>
        <Input
          type="datetime-local"
          aria-label="To"
          value={to}
          onChange={(event) => {
            setTo(event.target.value)
          }}
        />
        <span className="text-ink-faint text-xs">UTC</span>
        <Button
          type="submit"
          disabled={!valid}
          title={valid ? undefined : 'Up to 7 days, start before end'}
        >
          Show
        </Button>
      </form>
    </div>
  )
}
