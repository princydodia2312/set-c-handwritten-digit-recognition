# Handwritten Digit Recognition | Set C

K-nearest neighbors classified **354 of 360** held-out digits correctly (**98.33% accuracy**, **98.30% macro F1**). The most frequent error was predicting 1 for an 8, which occurred twice.

[Open the live digit demo](https://digit-study-set-c-princy.modestrhubarb16.chatgpt.site). Choose a held-out sample to see the prediction and all five training neighbors. Sample 8 illustrates the recurring error discussed below.

The demo runs in the browser. To rebuild it from the fitted pipeline, run `python demo/build_demo.py` and open `demo/index.html`.

## Run locally

Use Python 3.14 to reproduce the pinned environment. Training and prediction run on CPU and the dataset ships with scikit-learn.

```sh
python -m pip install -r requirements.txt
python train.py
python predict.py artifacts/example.json
```

The example is a training image of digit 3. Prediction prints the digit and probabilities for labels 0 through 9. Supply a JSON matrix with eight rows of eight numeric values between 0 and 16 inclusive. KNN probabilities are vote fractions among five neighbors.

## Run the prediction API

Start the API from the project directory. It loads the fitted pipeline once at startup.

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal, post the same matrix used by the CLI. On macOS or Linux, use `curl` in place of `curl.exe`.

```sh
curl.exe -H "Content-Type: application/json" --data-binary "@artifacts/example.json" http://127.0.0.1:8000/predict
```

`POST /predict` returns the digit and class probabilities. Invalid dimensions, values outside 0 to 16, and non-numeric pixels return HTTP 422. `GET /health` reports readiness after the model loads. Interactive API documentation is served at `/docs`.

Run `python -m unittest -v` to check the saved model through both interfaces and verify input rejection.

## Data and evaluation

The scikit-learn Digits dataset contains 1,797 labeled images across ten classes. Each image is an 8 x 8 grayscale grid, flattened row by row into 64 input features. [Dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

![One training image per digit](artifacts/examples.png)

Training classes are roughly balanced. Many pixel values are zero, consistent with the dark background visible in the examples. [Class frequencies and pixel intensities](artifacts/distributions.png)

The stratified 80/20 split uses seed 42 and yields 1,437 training and 360 test images. Model selection uses five shuffled stratified training folds with seed 42. Logistic regression fits its scaler inside each fold. KNN uses raw intensities because every pixel shares the same units and range. The selected pipeline is refit on all training data before the final test evaluation.

| Model | CV macro F1 (mean +/- SD) | CV accuracy | Mean fit time | Mean validation scoring time |
|---|---:|---:|---:|---:|
| Most-frequent dummy | 0.0183 +/- 0.0000 | 10.09% | 1.1 ms | 3.9 ms |
| KNN (k=5) | **0.9875 +/- 0.0074** | **98.75%** | 1.4 ms | 320.6 ms |
| Standardized logistic regression | 0.9679 +/- 0.0073 | 96.80% | 24.6 ms | 3.2 ms |

Macro F1 weights all ten digit classes equally. KNN was selected by mean CV macro F1. KNN fits quickly and explains a prediction through its neighbors, but spends more time computing distances during scoring. Logistic regression scores more quickly in this run and its class coefficients describe how standardized pixels affect class scores. Timings are indicative and vary by machine.

| Held-out metric | Value |
|---|---:|
| Accuracy | 98.33% |
| Macro precision | 98.34% |
| Macro recall | 98.31% |
| Macro F1 | 98.30% |

![Confusion matrix with true labels on rows and predictions on columns](artifacts/confusion_matrix.png)

## What the model missed

![All six held-out errors, labeled with true and predicted digits](artifacts/misclassifications.png)

Digit 8 had the lowest recall at 32 of 35. In both 8-to-1 errors, the upper region is bright and the lower loop lacks a clearly enclosed dark center. One example has a nearly straight bright stroke down the middle. Those shapes may make the images closer to some training 1s in pixel distance. The other four errors each occurred once.

![Two held-out 8s beside the five closest training digits and their Euclidean distances](artifacts/neighbor_cases.png)

All five training neighbors of the first 8 were labeled 1. For the second, one 8 ranked third closest (distance 21.2) and four 1s won the vote. The model assigned vote shares of 100% and 80% to the wrong label, respectively. A high vote share alone would have failed to flag either mistake at an 80% cutoff. This analysis was done after model selection, and these cases were not used to tune the model or a rejection rule.

A phone-camera photo has a different size, intensity range and often different background, contrast and alignment. A compatible workflow would isolate and center a digit, normalize the background and polarity, resize to 8 x 8, and map values to 0 through 16. Its accuracy would need separate evaluation on representative phone images. The held-out result measures performance on this dataset.

## Artifacts and disclosure

- [Fitted inference pipeline](artifacts/model.joblib)
- [Detailed metrics and error counts](artifacts/metrics.json)
- [Example prediction input](artifacts/example.json)

OpenAI Codex provided substantive assistance implementing the scripts, running the evaluation, inspecting the errors and drafting this README.
