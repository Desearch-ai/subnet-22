import { Link } from 'react-router'
import { useActivity } from '@/api/queries/activity'
import type { Kind } from '@/api/types'
import { Card, CardHeader } from '@/components/ui/Card'
import { QueryState } from '@/components/ui/QueryState'
import { KIND_LABEL } from '@/lib/kinds'
import { activityPath } from '@/lib/window'
import { ActivitySummary } from './ActivitySummary'

const HOURS = 24

/** One miner's claims over the last day, beside everyone's completed share for the same day. */
export function MinerActivity({ hotkey, kind }: { hotkey: string; kind: Kind }) {
  const own = useActivity({ kind, miner: hotkey, hours: HOURS })
  const everyone = useActivity({ kind, hours: HOURS })
  return (
    <Card>
      <CardHeader
        title="Claims"
        description={`${KIND_LABEL[kind]} tasks claimed in the last ${HOURS} hours and how they ended`}
        actions={
          <Link
            to={activityPath(kind, { preset: '24h' })}
            className="text-accent text-xs hover:underline"
          >
            Compare with all miners
          </Link>
        }
      />
      <QueryState query={own}>
        {(activity) => (
          <div className="p-4">
            <ActivitySummary counts={activity.total} everyone={everyone.data?.total} />
          </div>
        )}
      </QueryState>
    </Card>
  )
}
