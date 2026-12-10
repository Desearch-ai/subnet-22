import { useActivity } from '@/api/queries/activity'
import { ActivitySummary } from '@/components/activity/ActivitySummary'
import { ActivityTable } from '@/components/activity/ActivityTable'
import { WindowPicker } from '@/components/activity/WindowPicker'
import { Card, CardHeader } from '@/components/ui/Card'
import { KindSwitch } from '@/components/ui/KindSwitch'
import { PageHeader } from '@/components/ui/PageHeader'
import { QueryState } from '@/components/ui/QueryState'
import { EmptyState } from '@/components/ui/States'
import { useKindParam } from '@/hooks/useKindParam'
import { useWindowParam } from '@/hooks/useWindowParam'
import { share } from '@/lib/activity'
import { formatPeriod, windowFilters } from '@/lib/window'

export function ActivityPage() {
  const [kind, setKind] = useKindParam()
  const [window, setWindow] = useWindowParam()
  const query = useActivity({ kind, ...windowFilters(window) })
  const shown = query.data ? { since: query.data.since, until: query.data.until } : undefined
  const pickerKey =
    'since' in window
      ? `${window.since}-${window.until}`
      : `${window.preset}-${shown ? 'shown' : ''}`
  return (
    <div className="space-y-4">
      <PageHeader
        title="Activity"
        description="Tasks claimed in a period and how those claims ended: completed, handed back or expired. The page's link keeps the period, so it can be shared."
      >
        <KindSwitch kind={kind} onChange={setKind} />
      </PageHeader>
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
          <WindowPicker key={pickerKey} window={window} shown={shown} onChange={setWindow} />
          {shown ? (
            <span className="text-ink-muted font-mono text-xs">
              {formatPeriod(shown.since, shown.until)}
            </span>
          ) : null}
        </div>
      </Card>
      <QueryState query={query}>
        {(activity) => (
          <>
            <section aria-label="All miners" className="space-y-2">
              <h2 className="text-ink-muted text-xs">All miners</h2>
              <ActivitySummary counts={activity.total} />
            </section>
            <Card>
              <CardHeader
                title="By coldkey"
                description="Each coldkey's hotkeys together; open a row to see them. Rows completing far less than all miners are marked red."
              />
              {activity.miners.length === 0 ? (
                <EmptyState title="No miner claimed a task in this period." />
              ) : (
                <ActivityTable
                  miners={activity.miners}
                  everyone={share(activity.total)}
                  kind={kind}
                />
              )}
            </Card>
          </>
        )}
      </QueryState>
    </div>
  )
}
