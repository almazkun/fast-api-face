from pydantic import BaseModel, Field
from typing import List, Dict


class Landmark(BaseModel):
    x: float
    y: float


class FacialCropRequest(BaseModel):
    image: str = Field(description="Base64 encoded original image")
    landmarks: List[List[Landmark]] = Field(
        description="Facial landmarks as nested array"
    )
    segmentation_map: str = Field(description="Base64 encoded segmentation map")


class FacialCropResponse(BaseModel):
    svg: str = Field(description="Base64 encoded SVG")
    mask_contours: Dict[int, List[List[float]]] = Field(
        description="Contour coordinates for each region"
    )
