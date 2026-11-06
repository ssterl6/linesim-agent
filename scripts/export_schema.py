"""Write the LineSpec JSON Schema to schema/linespec.schema.json.

This schema is what the LLM gets in Week 3 (as the structured-output / tool
schema) so it can only produce a spec the model builder understands.

Run from the repo root:  python scripts/export_schema.py
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from linesim.spec import LineSpec  # noqa: E402

out = ROOT / "schema" / "linespec.schema.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(LineSpec.model_json_schema(), indent=2) + "\n")
print(f"wrote {out}")
