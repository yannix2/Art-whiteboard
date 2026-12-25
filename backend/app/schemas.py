"""Every payload that enters or leaves the API."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["auto", "letters", "digits"]
ModelName = Literal["cnn", "vit", "both"]
Coordinate = Annotated[float, Field(ge=-10_000, le=10_000, allow_inf_nan=False)]
Point = tuple[Coordinate, Coordinate]
Stroke = Annotated[list[Point], Field(min_length=1, max_length=2000)]
Strokes = Annotated[list[Stroke], Field(min_length=1, max_length=50)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Health(Strict):
    status: Literal["ok", "loading"]
    gpu: bool
    models: list[str]
    version: str


class ModelInfo(Strict):
    name: str
    architecture: str
    parameters: int
    metrics: dict[str, float]


class Metadata(Strict):
    classes: list[str]
    input_size: int
    default: str
    models: list[ModelInfo]


class Score(Strict):
    label: str
    probability: float = Field(ge=0, le=1)


class Prediction(Strict):
    label: str
    scores: list[Score]
    model: str
    inference_ms: float


class StrokesRequest(Strict):
    strokes: Strokes
    mode: Mode = "auto"
    model: ModelName | None = None


class Recording(Strict):
    writer: str = Field(pattern=r"^[A-Za-z0-9_-]{1,20}$")
    label: str = Field(pattern=r"^[0-9A-Z]$")
    raw: Strokes
    smooth: Strokes


class Room(Strict):
    id: str


class Item(Strict):
    """Something on the board: a recognised character or free ink."""

    id: str = Field(pattern=r"^[\w-]{1,40}$")
    kind: Literal["char", "ink"]
    x: Coordinate
    y: Coordinate
    w: Coordinate
    h: Coordinate
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    text: str = Field(default="", max_length=1)
    strokes: list[Stroke] = Field(default=[], max_length=50)
