"""Write the machine-readable contract: service/schema/openapi.json and one JSON Schema per message.

    python service/tools/export_schema.py
Run after any change to schemas.py; tests/test_service.py fails while the committed files are stale.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from medirai_xai import schemas  # noqa: E402
from medirai_xai.app import create_app  # noqa: E402
from medirai_xai.config import Settings  # noqa: E402

OUT = HERE.parents[1] / "schema"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "openapi.json").write_text(json.dumps(create_app(settings=Settings(llm=[])).openapi(), indent=1) + "\n",
                                      encoding="utf-8")
    for name in ("PredictOptions", "PredictResponse", "FeedbackRequest", "OutcomeRequest"):
        (OUT / f"{name}.schema.json").write_text(
            json.dumps(getattr(schemas, name).model_json_schema(), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
