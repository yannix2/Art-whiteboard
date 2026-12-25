import { useCallback, useEffect, useRef, useState } from 'react'

const put = (items, item) =>
  items.some((i) => i.id === item.id)
    ? items.map((i) => (i.id === item.id ? item : i))
    : [...items, item]

const change = (items, m) => {
  if (m.type === 'put') return put(items, m.item)
  if (m.type === 'remove') return items.filter((i) => i.id !== m.id)
  if (m.type === 'clear') return []
  return items
}

/** Live copy of a shared board. Changes made offline are sent on reconnection. */
export function useRoom(roomId) {
  const [items, setItems] = useState([])
  const [live, setLive] = useState([])
  const [people, setPeople] = useState(1)
  const [online, setOnline] = useState(false)
  const socket = useRef(null)
  const outbox = useRef([])

  useEffect(() => {
    let closed = false
    let timer
    const connect = () => {
      const scheme = location.protocol === 'https:' ? 'wss' : 'ws'
      const ws = new WebSocket(`${scheme}://${location.host}/ws/rooms/${roomId}`)
      socket.current = ws
      ws.onmessage = (event) => {
        const m = JSON.parse(event.data)
        if (m.type === 'state') {
          const waiting = outbox.current.splice(0)
          waiting.forEach((w) => ws.send(JSON.stringify(w)))
          setItems(waiting.reduce(change, m.items))
          setOnline(true)
        } else if (m.type === 'people') setPeople(m.count)
        else if (m.type === 'live') setLive(m.strokes)
        else setItems((old) => change(old, m))
      }
      ws.onclose = () => {
        if (closed) return
        setOnline(false)
        setLive([])
        timer = setTimeout(connect, 1000)
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(timer)
      socket.current?.close()
    }
  }, [roomId])

  const send = useCallback((message) => {
    const open = socket.current?.readyState === WebSocket.OPEN
    if (message.type === 'live') {
      if (open) socket.current.send(JSON.stringify(message))
      return
    }
    setItems((old) => change(old, message))
    if (open) socket.current.send(JSON.stringify(message))
    else outbox.current.push(message)
  }, [])

  return { items, live, people, online, send }
}
