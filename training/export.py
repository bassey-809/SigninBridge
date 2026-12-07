"""Export a trained Keras model to TensorFlow.js (Layers format) plus labels.json."""
from __future__ import annotations

import json
from pathlib import Path


def write_labels(out_dir: Path, meta: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "labels.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def export_tfjs(model, out_dir: Path, h5_path: Path) -> bool:
    """Returns True on success. On failure the .h5 file is already saved and the exact
    command to convert it by hand is printed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import tensorflowjs as tfjs  # type: ignore
    except ImportError:
        print("\n[export] The 'tensorflowjs' package is not installed.")
        print("         Install it (see README), or convert the saved model by hand:")
        print(f"           tensorflowjs_converter --input_format=keras {h5_path} {out_dir}")
        return False
    try:
        tfjs.converters.save_keras_model(model, str(out_dir))
    except Exception as exc:  # converter versions are picky; never lose the trained model
        print(f"\n[export] tensorflowjs failed: {exc}")
        print(f"         The Keras model is saved at {h5_path}. Convert it by hand with:")
        print(f"           tensorflowjs_converter --input_format=keras {h5_path} {out_dir}")
        return False
    print(f"[export] TensorFlow.js model written to {out_dir}")
    return True
