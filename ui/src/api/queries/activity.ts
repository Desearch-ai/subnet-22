import { useQuery } from '@tanstack/react-query'
import { apiGet } from '../client'
import { POLL_INTERVAL_MS } from '../config'
import type { Activity } from '../types'
import { type ActivityFilters, queryKeys } from './keys'

/** A window that ends now keeps refreshing; one with a fixed end never changes. */
export function useActivity(filters: ActivityFilters) {
  return useQuery({
    queryKey: queryKeys.activity(filters),
    queryFn: ({ signal }) => apiGet<Activity>('/v1/activity', { ...filters }, signal),
    refetchInterval: filters.until === undefined ? POLL_INTERVAL_MS : false,
  })
}
