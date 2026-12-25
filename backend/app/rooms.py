"""Shared boards, kept in memory: the server must run as a single process."""

import asyncio
import json
import secrets
from typing import Annotated, Literal

from fastapi import WebSocket
from pydantic import Field, TypeAdapter

from backend.app.schemas import Item, Strict, Stroke

MAX_ROOMS, MAX_ITEMS, MAX_CLIENTS, MAX_MESSAGE = 200, 2000, 50, 200_000


class Put(Strict):
    """Add an item, or replace the one with the same id."""

    type: Literal["put"]
    item: Item


class Remove(Strict):
    type: Literal["remove"]
    id: str = Field(max_length=40)


class Clear(Strict):
    type: Literal["clear"]


class Live(Strict):
    """The stroke being written now. Forwarded, never stored."""

    type: Literal["live"]
    strokes: list[Stroke] = Field(max_length=50)


Message = TypeAdapter(Annotated[Put | Remove | Clear | Live, Field(discriminator="type")])


class Room:
    def __init__(self):
        self.items: dict[str, Item] = {}
        self.clients: set[WebSocket] = set()

    def apply(self, message) -> bool:
        """Update the board. Returns False if the change is refused."""
        if isinstance(message, Put):
            if message.item.id not in self.items and len(self.items) >= MAX_ITEMS:
                return False
            self.items[message.item.id] = message.item
        elif isinstance(message, Remove):
            self.items.pop(message.id, None)
        elif isinstance(message, Clear):
            self.items.clear()
        return True

    async def send(self, payload: dict, skip: WebSocket | None = None):
        text = json.dumps(payload)

        async def deliver(client):
            try:
                await asyncio.wait_for(client.send_text(text), 2)
            except Exception:  # a dead or frozen client must not block the others
                self.clients.discard(client)

        await asyncio.gather(*(deliver(c) for c in list(self.clients) if c is not skip))

    async def announce(self):
        await self.send({"type": "people", "count": len(self.clients)})


class Rooms:
    def __init__(self):
        self.rooms: dict[str, Room] = {}

    def create(self) -> str:
        room_id = secrets.token_urlsafe(9)
        self.get(room_id)
        return room_id

    def get(self, room_id: str) -> Room | None:
        """Find a room, or open it: links keep working after a server restart."""
        if room_id not in self.rooms:
            if len(self.rooms) >= MAX_ROOMS:
                empty = next((k for k, r in self.rooms.items() if not r.clients), None)
                if empty is None:
                    return None
                del self.rooms[empty]
            self.rooms[room_id] = Room()
        return self.rooms[room_id]
