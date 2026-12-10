import type { ClaimCounts } from '@/api/types'
import { Stat } from '@/components/ui/Stat'
import { CLAIM_HINTS, share } from '@/lib/activity'
import { formatInt, formatPercent, ratio } from '@/lib/format'

interface ActivitySummaryProps {
  counts: ClaimCounts
  everyone?: ClaimCounts | undefined
}

/** Claims and how they ended, beside everyone's completed share when given. */
export function ActivitySummary({ counts, everyone }: ActivitySummaryProps) {
  const compared = everyone ? ` · all miners ${formatPercent(share(everyone), 0)}` : ''
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
      <Stat label="Claimed" value={formatInt(counts.claimed)} detail={CLAIM_HINTS.claimed} />
      <Stat
        label="Completed"
        value={formatInt(counts.completed)}
        detail={`${formatPercent(share(counts), 0)} of claimed${compared}`}
      />
      <Stat
        label="Handed back"
        value={formatInt(counts.handed_back)}
        detail={`${formatPercent(ratio(counts.handed_back, counts.claimed), 0)} of claimed`}
      />
      <Stat
        label="Expired"
        value={formatInt(counts.expired)}
        detail={`${formatPercent(ratio(counts.expired, counts.claimed), 0)} of claimed`}
      />
    </div>
  )
}
