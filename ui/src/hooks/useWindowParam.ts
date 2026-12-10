import { useSearchParams } from 'react-router'
import { readWindow, type TimeWindow, writeWindow } from '@/lib/window'

export function useWindowParam(): [TimeWindow, (window: TimeWindow) => void] {
  const [params, setParams] = useSearchParams()
  const setWindow = (next: TimeWindow) => {
    setParams((current) => writeWindow(current, next))
  }
  return [readWindow(params), setWindow]
}
