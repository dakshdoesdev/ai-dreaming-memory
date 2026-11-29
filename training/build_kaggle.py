"""Freeze the reviewed pilot source into a self-contained Kaggle notebook."""

import base64
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("memory_lab.py", "training_data.py", "train_memory_lora.py", "training/requirements.txt")


def build(destination=None):
    files = {name: (ROOT / name).read_bytes() for name in SOURCES}
    manifest = {"scope": "synthetic-development-pilot-not-paper-benchmark",
                "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    payload = {name: base64.b64encode(data).decode() for name, data in files.items()}
    setup = """import base64, hashlib, json, sys, subprocess, traceback
from pathlib import Path
root = Path('/kaggle/working/memory-lora-source')
root.mkdir(parents=True, exist_ok=True)
payload = PAYLOAD
manifest = MANIFEST
for name, encoded in payload.items():
    data = base64.b64decode(encoded)
    assert hashlib.sha256(data).hexdigest() == manifest['source_sha256'][name], name
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
(root / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))
print('Verified frozen source:', manifest)
""".replace("payload = PAYLOAD", "payload = " + repr(payload)).replace("manifest = MANIFEST", "manifest = " + repr(manifest))
    install = """out = Path('/kaggle/working/memory-lora-run')
out.mkdir(parents=True, exist_ok=True)
try:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '-r', str(root / 'training/requirements.txt')], check=True)
    subprocess.run([sys.executable, str(root / 'train_memory_lora.py'), '--self-check', '--out', str(out / 'self-check')], cwd=root, check=True)
except Exception as error:
    (out / 'setup-failure.json').write_text(json.dumps({'status':'FAILED_SETUP','error':str(error),'traceback':traceback.format_exc()}, indent=2))
    raise
"""
    run = """subprocess.run([sys.executable, '-u', str(root / 'train_memory_lora.py'), '--out', str(out / 'pilot'), '--steps', '64', '--seed', '42', '--device', 'cuda'], cwd=root, check=True)
metrics = json.loads((out / 'pilot/metrics.json').read_text())
print(json.dumps(metrics, indent=2))
"""
    cells = [{"cell_type": "markdown", "metadata": {}, "source": [
        "# LoRA memory replay: bounded training pilot\n\n",
        "This performs actual adapter training of Qwen2.5-0.5B-Instruct, not full pretraining and not fine-tuning the Token Lab API. It uses synthetic project-label facts, sequential updates, and matched optimizer steps with/without replay.\n\n",
        "The evaluation wording is withheld; the facts themselves are training targets. This tests memory/retention, not unseen-fact generalization or research-paper understanding. One development seed cannot establish superiority.\n\n",
        "Enable Internet and a GPU. The pilot uses cuda:0 only, saves checkpoints and measured results under /kaggle/working, and requires no API secrets. Model source: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0).\n"]}]
    cells.extend({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                  "source": source.splitlines(keepends=True)} for source in (setup, install, run))
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}, "kaggle": {"isInternetEnabled": True, "isGpuEnabled": True, "accelerator": "gpu"}},
                "nbformat": 4, "nbformat_minor": 5}
    for index, cell in enumerate(cells):
        cell["id"] = "memory-lora-" + str(index)
    target = Path(destination) if destination else ROOT / "notebooks/train_memory_lora.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, indent=2) + "\n")
    return target


if __name__ == "__main__":
    print(build())
