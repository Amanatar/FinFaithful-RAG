"""Deploy FinFaithful-RAG interactive static Space to Hugging Face."""

from __future__ import annotations

import io
import os
from pathlib import Path

from huggingface_hub import HfApi, get_token

REPO_ROOT = Path(__file__).resolve().parent


def deploy_static_space(space_name: str = "FinFaithful-RAG") -> str:
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF_TOKEN not found.")

    api = HfApi(token=token)
    username = api.whoami()["name"]
    space_id = f"{username}/{space_name}"
    api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", exist_ok=True, private=False)

    file_map = {
        "space/index.html": "index.html",
        "README.md": "README.md",
        "RESULTS.md": "RESULTS.md",
        "results/summary_metrics.json": "results/summary_metrics.json",
        "results/category_breakdown.csv": "results/category_breakdown.csv",
    }

    for src_rel, dst_repo in file_map.items():
        path = REPO_ROOT / src_rel
        if not path.exists():
            continue
        if src_rel == "README.md":
            txt = path.read_text(encoding="utf-8")
            if not txt.lstrip().startswith("---"):
                header = (
                    "---\n"
                    "title: FinFaithful-RAG Benchmark Explorer\n"
                    "sdk: static\n"
                    "pinned: false\n"
                    "---\n\n"
                )
                txt = header + txt
            obj = io.BytesIO(txt.encode("utf-8"))
        else:
            obj = str(path)

        api.upload_file(
            path_or_fileobj=obj,
            path_in_repo=dst_repo,
            repo_id=space_id,
            repo_type="space",
            commit_message=f"Deploy {dst_repo} to {space_id}",
        )
    return f"https://huggingface.co/spaces/{space_id}"


if __name__ == "__main__":
    url = deploy_static_space()
    print(f"Live FinFaithful-RAG Space: {url}")
