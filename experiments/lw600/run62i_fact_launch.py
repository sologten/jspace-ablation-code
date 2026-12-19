"""Single ephemeral H100 run. From the project root with the configured Modal profile:
modal run experiments/lw600/run62i_fact_launch.py
"""

import hashlib
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SCRIPTS = ("run62i_fact.py", "run62h_core.py", "run62f_engine.py", "run62f_stories.py")
app = modal.App("lw600-r62i")
volume = modal.Volume.from_name("jspace-hf-cache")
# Reuse the environment layers of Run 65. No new weights or secrets needed.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.23.0",
        "huggingface_hub",
        "accelerate",
        "safetensors",
        "numpy",
        "scipy",
        "scikit-learn",
        "pyyaml",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
for script in SCRIPTS:
    image = image.add_local_file(str(HERE / script), "/root/r62h/" + script)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=98304,
    volumes={"/cache": volume},
    timeout=900,
    startup_timeout=420,
    scaledown_window=2,
    max_containers=1,
    retries=0,
    block_network=True,
    include_source=True,
)
def execute(data):
    sys.path.insert(0, "/root/r62h")
    from unittest.mock import patch

    import huggingface_hub as hub
    import run62i_fact

    # The project cache includes tokenizer.json, not separate legacy BPE files.
    # Restrict the older engine's snapshot request to the actual text assets.
    fetch = hub.snapshot_download

    def text_snapshot(*args, **kwargs):
        kwargs["allow_patterns"] = [
            "*.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ]
        return fetch(*args, **kwargs)

    with patch.object(hub, "snapshot_download", text_snapshot):
        return run62i_fact.run(data)


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(HERE))
    import run62i_fact

    data = run62i_fact.get_data()
    out = HERE.parents[1] / "results/lw600/run62i/raw.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *(HERE / s for s in SCRIPTS)]
    }
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    res = execute.remote(data)
    res["file_sha256"] = hashes
    res["data_sha256"] = digest
    with out.open("x") as f:
        json.dump(res, f, allow_nan=False, indent=1)
    print("Saved", out, "in", res.get("seconds"), "seconds")
