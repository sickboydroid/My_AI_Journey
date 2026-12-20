import argparse
import json
from pathlib import Path

from tensorflow.keras.models import load_model
from drawing_ui import create_drawing_app, APP_CSS

def main():
    root = Path(__file__).resolve().parent
    best = root / "saved_models/best_200.keras"
    parser = argparse.ArgumentParser(description="Try a saved Quick Draw model.")
    parser.add_argument("model", nargs="?", type=Path, default=best)
    args = parser.parse_args()

    model = load_model(args.model, compile=False)
    labels_path = args.model.with_suffix(".labels.json")
    if not labels_path.exists() and model.output_shape[-1] == 345:
        labels_path = root / "saved_models/model_345_best.labels.json"
    if not labels_path.exists():
        parser.error(f"Missing labels: {labels_path}")
    class_names = json.loads(labels_path.read_text())
    print(f"Loaded {args.model.name} ({model.output_shape[-1]} classes)")
    app = create_drawing_app(model, class_names)
    app.launch(inline=True, height=900, footer_links=[], css=APP_CSS)


if __name__ == "__main__":
    main()
