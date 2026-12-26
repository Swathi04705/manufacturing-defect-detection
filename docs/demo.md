# Local demo

Page to inspect one hazelnut photo with the saved models. Nothing is trained, and no result is changed.

| File | Purpose |
|---|---|
| `demo/inspector.py` | Loads the saved models and inspects a photo. Run directly, it checks the demo against the saved test results. |
| `demo/app.py` | The page itself |
| `.streamlit/config.toml` | Only this Mac can open the page, and no usage statistics are sent |

New package: Streamlit 1.69.0. Start the page with `.venv/bin/streamlit run demo/app.py`, stop it with Control-C.

## Verdict

| Classifier | PatchCore | Verdict |
|---|---|---|
| Good | Looks good | No defect found |
| Defective | Unusual | Defective |
| Good | Unusual | Unusual: check by hand |
| Defective | Looks good | The methods disagree: check by hand |

For a photo from outside the dataset, 'Defective' is replaced by 'Both methods reacted: check by hand', because the
models cannot recognise that a picture shows no hazelnut.

The thresholds are those of the finished experiments. The combined verdict is a simple rule that was not tested as a
method of its own, so do not report it as a result.

## Which classifier is used

- Official test photo: the model of the round that never saw the photo.
- Any other photo: the model of round 1, fixed in advance because it is the first, not the best.

## Check

`.venv/bin/python demo/inspector.py` compares the demo with the saved results. On 25 December 2026 it gave the same
answers on all 110 test photos.

## Limits

- The models know one product and one camera setup. Results for other photos are untested.
- Any picture gets an answer, even one that shows no hazelnut.
- Grad-CAM shows areas that raised the score. It is not an outline of the defect.
