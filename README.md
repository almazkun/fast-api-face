# FastAPI Facial Contour SVG Service

This is a small FastAPI showcase app that generates an SVG with facial regions drawn as contour masks from a portrait image.

The service accepts an image as a **base64-encoded string** and returns an SVG with regions like the forehead, under-eyes, lower face, nose, and ears highlighted.

## Demo Images

<img src=".docs/result.png">  
Example output with contours drawn: forehead, left under-eye, right under-eye, lower face, nose, right ear, left ear.  

<img src=".docs/segmentation_map.png">  
Segmentation map of the face.  

<img src=".docs/original_image.png">  
Some input images may be rotated; outputs will be aligned.  

<img src=".docs/landmark_annotations.jpg">  
Landmarks correspond to indices shown on Gal Gadot, CC BY-SA 3.0, by Cage Skidmore.  

## Endpoint

### POST `/api/v1/frontal/crop/submit`

This endpoint accepts a JSON payload containing:

```json
{
    "image": "base64str",
    "landmarks": [[{"x": 482.634, "y": 732.615}, {"x": 515.773, "y": 661.898}, ...]],
    "segmentation_map": "base64str"
}
```

* **image**: Base64-encoded portrait of the face.
* **landmarks**: Array of facial landmark coordinates.
* **segmentation_map**: Base64-encoded segmentation map.

### Response

Returns a success response with the SVG and mask contours:

```json
{
    "svg": "base64str",
    "mask_contours": { 1: [...] }
}
```


# Challenges
- Image rotation, some images are not aligned upright
- No-face image -> 422
- Segmentation regions are intelligently cropped( ie no overlaps, correctly reached the boundaries) 
- Segmentation regions are beautifully presented (dashed outline, transparent fill) 
- Segmentation regions are smoothed
- Handle obscured faces
- Original image and segmentation map dimensions miss match
- Incomplete landmarks
- Unconventional face elements Resulting image with regions overlaid on the face: [(1, forehead), (2, left under eye), (3, right under eye), (4, lower face (cheeks and mouth)), (5, nose), (6, right ear), (7, left ear)]
