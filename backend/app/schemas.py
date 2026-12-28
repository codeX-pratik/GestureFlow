"""Pydantic API schemas aligned with frontend/src/types/detection.ts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DetectionKind = Literal["object", "gesture"]
DetectionMode = Literal["both", "gesture", "object"]
InferenceEngineName = Literal["device", "server"]


class BoundingBoxSchema(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(ge=0.0, le=1.0)
    height: float = Field(ge=0.0, le=1.0)


class DetectionSchema(BaseModel):
    id: str
    kind: DetectionKind
    label: str
    classId: int
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBoxSchema


class ImageSizeSchema(BaseModel):
    width: int
    height: int


class InferenceMsSchema(BaseModel):
    gesture: float | None
    object: float | None
    total: float


class DetectionResponseSchema(BaseModel):
    mode: DetectionMode
    engine: InferenceEngineName
    image: ImageSizeSchema
    inferenceMs: InferenceMsSchema
    detections: list[DetectionSchema]


class ModelMetaSchema(BaseModel):
    name: str
    filename: str
    task: DetectionKind
    inputSize: int
    classCount: int
    labels: list[str]
    loaded: bool


class ModelsResponseSchema(BaseModel):
    object: ModelMetaSchema
    gesture: ModelMetaSchema


class HealthResponseSchema(BaseModel):
    status: Literal["ok"]
    modelsLoaded: bool
    runtime: Literal["onnxruntime"]
    providers: list[str]
    models: dict[str, bool]
