# Explain My Model

Upload a photo and see which parts of it a neural network used to decide what it
was looking at.

You choose the model and the layer. The app shows the top five predictions, a
Grad-CAM heatmap over your photo, and what the first 16 channels of that layer
picked up. You can change how strong the heatmap looks.

There is no online demo, because it needs Python, PyTorch and about 1 GB of memory.
You can run it on your computer in a few minutes.

## Running it

You need Node.js and Python 3.10 to 3.12.

```bash
git clone https://github.com/iTzMattyz/ExplainMyModel.git
cd ExplainMyModel
```

Start the backend first, because the page asks it for the list of models:

```bash
cd explain-my-model-backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

To check that it works, open [localhost:8000/models](http://localhost:8000/models).

Then, in a second terminal, start the frontend:

```bash
cd explain-my-model-frontend
npm install
npm start
```

The app is at [localhost:3000](http://localhost:3000).

The first time you use a model, its weights are downloaded (about 100 MB for
ResNet-50), so it takes a while. After that they are kept in `~/.cache/torch`.

## Models

ResNet-18, 34, 50 and 101, DenseNet-121 and 169, MobileNet V2 and V3 Large, and
EfficientNet-B0. They are all pretrained on ImageNet, so they only know its 1000
classes.

The models only look at the central square of the photo. The heatmap covers that
part and leaves the rest as it is.

## API

| Endpoint | Method | What it does |
| --- | --- | --- |
| `/models` | GET | Lists the models and their layers |
| `/analyze` | POST | Takes an image, a model and a layer, and returns the results |

```bash
curl -X POST "http://localhost:8000/analyze" \
  -F "file=@dog.jpg" \
  -F "model_name=resnet50" \
  -F "layer=layer4"
```

```json
{
  "predictions": [
    {"class": "golden retriever", "confidence": 0.87},
    {"class": "Labrador retriever", "confidence": 0.09}
  ],
  "gradcam": "data:image/png;base64,...",
  "activations": "data:image/png;base64,...",
  "layer": "layer4",
  "model": "resnet50"
}
```

The real response has five predictions. `gradcam` is a transparent image to put on
top of the photo.

## Code

The backend is a FastAPI app in `explain-my-model-backend/main.py`, with its tests in
`test_main.py` (run them with `python test_main.py`). The frontend is React and
Tailwind, and the whole page is in `explain-my-model-frontend/src/App.js`.

If the backend is not on `localhost:8000`, copy `.env.example` to `.env` in the
frontend folder and set `REACT_APP_API_URL`. The address is fixed when you build, so
build again after changing it.

## License

MIT
