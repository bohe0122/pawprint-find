# No live data download during tests: they run offline on the committed snapshot
import os

os.environ.setdefault("DATA_REFRESH", "0")
