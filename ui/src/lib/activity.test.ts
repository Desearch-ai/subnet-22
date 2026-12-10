import { describe, expect, it } from 'vitest'
import type { ActivityMiner } from '@/api/types'
import { byColdkey, isLow } from './activity'

function miner(
  hotkey: string,
  coldkey: string | null,
  claimed: number,
  completed: number,
): ActivityMiner {
  return { hotkey, coldkey, uid: null, claimed, completed, handed_back: 0, expired: 0 }
}

describe('byColdkey', () => {
  it('sums each coldkey and puts hotkeys no longer on the subnet together', () => {
    const operators = byColdkey([
      miner('h1', 'ck', 10, 9),
      miner('h2', null, 5, 5),
      miner('h3', 'ck', 4, 1),
      miner('h4', null, 2, 2),
    ])
    expect(operators.map((o) => [o.coldkey, o.miners.length, o.claimed, o.completed])).toEqual([
      ['ck', 2, 14, 10],
      [null, 2, 7, 7],
    ])
  })
})

describe('isLow', () => {
  it('marks a share far under everyone else, only on enough claims', () => {
    expect(isLow(miner('h', 'ck', 231, 92), 0.97)).toBe(true)
    expect(isLow(miner('h', 'ck', 1448, 1114), 0.95)).toBe(false)
    expect(isLow(miner('h', 'ck', 10, 0), 0.97)).toBe(false)
    expect(isLow(miner('h', 'ck', 0, 0), 0.97)).toBe(false)
  })
})
