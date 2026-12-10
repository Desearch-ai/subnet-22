import type { ActivityMiner, ClaimCounts } from '@/api/types'
import { ratio } from './format'

/** Far enough under everyone's share, on enough claims, to stand out. */
const LOW_SHARE = 0.8
const MIN_CLAIMS_JUDGED = 20
const UNREGISTERED = 'unregistered'

export type ClaimKey = keyof ClaimCounts

export const CLAIM_HINTS: Record<ClaimKey, string> = {
  claimed: 'Tasks handed out in this period',
  completed: 'Of the tasks claimed in this period, those uploaded',
  handed_back: 'Of the tasks claimed in this period, those given back before an upload',
  expired: 'Of the tasks claimed in this period, those whose claim ran out of time',
}

export interface Operator extends ClaimCounts {
  coldkey: string | null
  miners: ActivityMiner[]
}

function sum(rows: readonly ClaimCounts[]): ClaimCounts {
  return rows.reduce(
    (total, row) => ({
      claimed: total.claimed + row.claimed,
      completed: total.completed + row.completed,
      handed_back: total.handed_back + row.handed_back,
      expired: total.expired + row.expired,
    }),
    { claimed: 0, completed: 0, handed_back: 0, expired: 0 },
  )
}

/** Miners grouped under their coldkey; hotkeys no longer on the subnet have none and share one group. */
export function byColdkey(miners: readonly ActivityMiner[]): Operator[] {
  const groups = new Map<string, ActivityMiner[]>()
  for (const miner of miners) {
    const key = miner.coldkey ?? UNREGISTERED
    groups.set(key, [...(groups.get(key) ?? []), miner])
  }
  return [...groups.values()].map((members) => ({
    coldkey: members[0]?.coldkey ?? null,
    miners: members,
    ...sum(members),
  }))
}

export function share(counts: ClaimCounts): number | null {
  return ratio(counts.completed, counts.claimed)
}

export function isLow(counts: ClaimCounts, everyone: number | null): boolean {
  const own = share(counts)
  return (
    own !== null &&
    everyone !== null &&
    counts.claimed >= MIN_CLAIMS_JUDGED &&
    own < everyone * LOW_SHARE
  )
}
