import json, sys
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({"metric": 10}))
