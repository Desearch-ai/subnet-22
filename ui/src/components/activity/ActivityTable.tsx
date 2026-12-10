import { Fragment, useState } from 'react'
import type { ActivityMiner, ClaimCounts, Kind } from '@/api/types'
import { Identifier } from '@/components/ui/Identifier'
import { SortTh } from '@/components/ui/SortTh'
import { Table, Td, Th, Tr } from '@/components/ui/Table'
import { byColdkey, CLAIM_HINTS, type ClaimKey, isLow, type Operator, share } from '@/lib/activity'
import { cn } from '@/lib/cn'
import { formatInt, formatPercent } from '@/lib/format'
import { minerPath, withKind } from '@/lib/paths'
import { nextSort, sortRows, type SortState, type SortValue } from '@/lib/sort'

type SortKey = ClaimKey | 'share' | 'hotkeys'

const DEFAULT_SORT: SortState<SortKey> = { key: 'claimed', direction: 'desc' }
const UNREGISTERED_HINT = 'Hotkeys no longer on the subnet, so their coldkey is not known'

function sortValue(operator: Operator, key: SortKey): SortValue {
  if (key === 'share') return share(operator)
  if (key === 'hotkeys') return operator.miners.length
  return operator[key]
}

function Counts({ counts, low }: { counts: ClaimCounts; low: boolean }) {
  return (
    <>
      <Td numeric>{formatInt(counts.claimed)}</Td>
      <Td numeric>{formatInt(counts.completed)}</Td>
      <Td numeric className={cn(low ? 'text-fail font-medium' : null)}>
        {formatPercent(share(counts), 0)}
      </Td>
      <Td numeric className={cn(counts.handed_back > 0 ? 'text-warn' : null)}>
        {formatInt(counts.handed_back)}
      </Td>
      <Td numeric className={cn(counts.expired > 0 ? 'text-warn' : null)}>
        {formatInt(counts.expired)}
      </Td>
    </>
  )
}

interface ActivityTableProps {
  miners: readonly ActivityMiner[]
  everyone: number | null
  kind: Kind
}

export function ActivityTable({ miners, everyone, kind }: ActivityTableProps) {
  const [sort, setSort] = useState(DEFAULT_SORT)
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set())
  const column = {
    sort,
    onSort: (key: SortKey) => {
      setSort(nextSort(sort, key))
    },
  }
  const operators = sortRows(byColdkey(miners), sort, sortValue)
  const toggle = (key: string) => {
    const next = new Set(open)
    if (!next.delete(key)) next.add(key)
    setOpen(next)
  }
  return (
    <Table>
      <thead>
        <tr>
          <Th>Coldkey</Th>
          <SortTh
            {...column}
            sortKey="hotkeys"
            label="Hotkeys"
            hint="Hotkeys of this coldkey that claimed a task in this period"
          />
          <SortTh {...column} sortKey="claimed" label="Claimed" hint={CLAIM_HINTS.claimed} />
          <SortTh {...column} sortKey="completed" label="Completed" hint={CLAIM_HINTS.completed} />
          <SortTh
            {...column}
            sortKey="share"
            label="Completed share"
            hint="Completed over claimed. Tasks still being worked on count only as claimed"
          />
          <SortTh
            {...column}
            sortKey="handed_back"
            label="Handed back"
            hint={CLAIM_HINTS.handed_back}
          />
          <SortTh {...column} sortKey="expired" label="Expired" hint={CLAIM_HINTS.expired} />
        </tr>
      </thead>
      <tbody>
        {operators.map((operator) => {
          const key = operator.coldkey ?? ''
          const expanded = open.has(key)
          const low = isLow(operator, everyone)
          return (
            <Fragment key={key}>
              <Tr className={cn(low ? 'bg-fail-wash' : null)}>
                <Td>
                  <span className="inline-flex items-center gap-1.5">
                    <button
                      type="button"
                      aria-expanded={expanded}
                      aria-label={expanded ? 'Hide its hotkeys' : 'Show its hotkeys'}
                      onClick={() => {
                        toggle(key)
                      }}
                      className="text-ink-faint hover:text-ink w-3 font-mono text-xs"
                    >
                      {expanded ? '▾' : '▸'}
                    </button>
                    {operator.coldkey === null ? (
                      <span
                        className="text-ink-faint cursor-help text-xs"
                        title={UNREGISTERED_HINT}
                      >
                        No longer registered
                      </span>
                    ) : (
                      <Identifier value={operator.coldkey} label="coldkey" />
                    )}
                  </span>
                </Td>
                <Td numeric>{formatInt(operator.miners.length)}</Td>
                <Counts counts={operator} low={low} />
              </Tr>
              {expanded
                ? operator.miners.map((miner) => (
                    <Tr key={miner.hotkey} className="text-ink-muted">
                      <Td className="pl-9">
                        <Identifier
                          value={miner.hotkey}
                          label="miner hotkey"
                          uid={miner.uid}
                          to={withKind(minerPath(miner.hotkey), kind)}
                        />
                      </Td>
                      <Td />
                      <Counts counts={miner} low={isLow(miner, everyone)} />
                    </Tr>
                  ))
                : null}
            </Fragment>
          )
        })}
      </tbody>
    </Table>
  )
}
