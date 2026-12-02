"""Check Modal huggingface-secret scope and publish compressed GGUFs directly from Modal Volume."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

from common import EXPORTS_DIR, VOL_PATH, vol

hf_write_secret = modal.Secret.from_name("huggingface-write-secret")

app = modal.App("inkling-compress-hf-publish")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.27", "hf_xet")
    .add_local_python_source("common")
)


@app.function(image=image, secrets=[hf_write_secret], timeout=120)
def check_hf_scope() -> dict:
    from huggingface_hub import HfApi

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        return {"has_token": False}
    info = HfApi(token=tok).whoami()
    at = (info.get("auth") or {}).get("accessToken") or {}
    return {
        "has_token": True,
        "name": info.get("name"),
        "type": info.get("type"),
        "role": at.get("role"),
        "fineGrained": at.get("fineGrained"),
    }


@app.function(
    image=image,
    secrets=[hf_write_secret],
    volumes={VOL_PATH: vol},
    cpu=4,
    memory=8 * 1024,
    timeout=3600,
)
def upload_to_hf(repo_id: str, files_json: str, readme_text: str, private: bool = False) -> dict:
    from huggingface_hub import HfApi

    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        raise RuntimeError("No HF_TOKEN in huggingface-secret")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    uploaded = []
    if readme_text:
        api.upload_file(
            path_or_fileobj=readme_text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
        uploaded.append("README.md")
    files = json.loads(files_json)
    for item in files:
        vol_path = Path(item["vol_path"])
        repo_path = item["repo_path"]
        if not vol_path.exists():
            raise FileNotFoundError(f"Missing on volume: {vol_path}")
        size_gib = vol_path.stat().st_size / (1024**3)
        print(f"[hf-upload] uploading {vol_path} ({size_gib:.3f} GiB) -> {repo_id}/{repo_path}...", flush=True)
        api.upload_file(
            path_or_fileobj=str(vol_path),
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {repo_path} ({size_gib:.2f} GiB)",
        )
        uploaded.append(repo_path)
        print(f"[hf-upload] done: {repo_path}", flush=True)
    return {"repo_id": repo_id, "url": f"https://huggingface.co/{repo_id}", "uploaded": uploaded}


@app.local_entrypoint()
def main(
    check_only: bool = True,
    repo_id: str = "jakemannix/Inkling-2-Mini-Compressed-GGUF",
    files_json: str = "[]",
    readme_file: str = "",
    private: bool = False,
):
    info = check_hf_scope.remote()
    print("MODAL HF SECRET SCOPE:", json.dumps(info, indent=2))
    if check_only:
        return
    readme_text = Path(readme_file).read_text(encoding="utf-8") if readme_file else ""
    res = upload_to_hf.remote(repo_id=repo_id, files_json=files_json, readme_text=readme_text, private=private)
    print("HF UPLOAD RESULT:", json.dumps(res, indent=2))
