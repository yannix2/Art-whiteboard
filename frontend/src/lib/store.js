import { useSyncExternalStore } from 'react'

/** A value that changes many times per second. Only the components that read it
 * redraw, not the whole page. */
export function createStore(value) {
  const listeners = new Set()
  return {
    get: () => value,
    set(next) {
      value = next
      listeners.forEach((f) => f())
    },
    subscribe(f) {
      listeners.add(f)
      return () => listeners.delete(f)
    },
  }
}

export const useStore = (store) => useSyncExternalStore(store.subscribe, store.get)
