from logging import getLogger
from fastapi import FastAPI, HTTPException
from api.schemas import FacialCropRequest, FacialCropResponse
from api.services import process_facial_regions

logger = getLogger(__name__)
app = FastAPI(title="Facial Region Segmentation API", version="1.0.0")


@app.post("/api/v1/frontal/crop/submit", response_model=FacialCropResponse)
async def submit_frontal_crop(request: FacialCropRequest):
    try:
        svg_base64, mask_contours = process_facial_regions(
            request.image, request.segmentation_map, request.landmarks
        )
        return FacialCropResponse(svg=svg_base64, mask_contours=mask_contours)
    except ValueError as e:
        logger.exception(e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")
