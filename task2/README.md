# Task 2: Classical Photo Instance Finder

## Run

From this directory, install the lightweight Task 2 dependencies and start its standalone API and page:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8002
```

Open `http://127.0.0.1:8002`. Upload a photo, select **Use camera** and **Take photo**, or click **Try sample**. The sample is synthetic and contains four apples and four oranges.

## Classical vision approach

The detector uses only OpenCV: hand-set HSV masks propose apple-like red/green and orange-colored regions; morphology cleans the masks; distance-transform local maxima seed watershed to split touching objects; contour size, aspect ratio, circularity, and solidity filter candidates. It loads no YOLO, pretrained model, or detector weights.

The reported score is a color/shape match score, not a calibrated probability. The method is lightweight and works best when objects have distinct colors, even lighting, visible boundaries, and a plain background. The sample is a repeatable algorithm check, not a real photograph.

The standalone API accepts JPEG/PNG bytes at `/api/task2/detect` and provides the synthetic image at `/api/task2/sample`. Uploads are limited to 12 MB and 24 megapixels.

## Approach (Short)

1. Convert the photo to HSV and use color ranges to propose apple-like and orange-like regions.
2. Clean each mask, use distance-transform peaks and watershed to separate touching fruit, then filter candidates by size and shape.
3. Label the remaining regions with numbered boxes and check the result against the 4-apple / 4-orange sample.

## In My Own Words

This task was about finding every fruit in one photo without labeled training data or a pretrained detector. I treated color as the first clue, then used each region's shape to reject background noise. Because touching fruit can merge into one color patch, I used watershed to try to split neighboring instances before drawing labels. I expected lighting and background changes to be the main weakness, so I included a clear synthetic test image and kept the method light enough to run with OpenCV on a CPU.

## Tests and artifacts

Run the Task 2 tests from this directory:

```powershell
python -m unittest backend.test_classical_cv
```

- [Synthetic sample image](artifacts/task2-fruit-sample.png)
- [Annotated detection result](artifacts/task2-fruit-annotated.png)
- [Photo lab screenshot](artifacts/task2-photo-lab.png)