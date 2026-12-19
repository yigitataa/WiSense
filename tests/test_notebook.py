from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Notebook(unittest.TestCase):
    def test_embedded_code_and_backup(self):
        notebook = json.loads((ROOT / "notebooks/WiSense_Training.ipynb").read_text())
        code = []
        for c in notebook["cells"]:
            if c["cell_type"] != "code":
                continue
            src = "".join(line for line in c["source"] if not line.startswith("%"))
            compile(src, "<notebook>", "exec")
            if "from google.colab" in src:
                src = "from zipfile import ZipFile\n" + src[src.index("BASE = "):]
            if "assert tf.config.list_physical_devices" in src:
                src = src.split("assert tf.config.list_physical_devices")[0]
            if "rng = np.random" in src:
                break
            code.append(src)
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "drive/MyDrive/WiSense"
            base.mkdir(parents=True)
            (base / "WiSense_data.zip").symlink_to(ROOT / "WiSense_data.zip")
            src = "\n".join(code).replace("/content", t)
            subprocess.run([sys.executable, "-c", "display = lambda *args: None\n" + src], check=True,
                           cwd=t, stdout=subprocess.DEVNULL)
            for p in (ROOT / "ml").glob("*.py"):
                self.assertEqual((Path(t) / "ml" / p.name).read_text(), p.read_text())
            self.assertEqual(len(list(base.glob("*/artifacts/demo/*.npy"))), 117)
