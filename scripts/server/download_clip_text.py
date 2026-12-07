"""Download and verify the CLIP text encoder and tokenizer."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, CLIPTextModelWithProjection

REPO_ID = "openai/clip-vit-base-patch32"
FILES = [
    "config.json",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
]
# 约 0.6 GB；超得多说明不是预期的东西。
MAX_EXPECTED_BYTES = 1 * 1024**3
PROMPTS = [
    "put both the alphabet soup and the tomato sauce in the basket",
    "pick up the black bowl on the stove and place it on the plate",
    "open the top drawer and put the bowl inside",
    "turn on the stove",
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def embed(model, tokenizer, prompts):
    batch = tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
    return model(**batch).text_embeds


@torch.no_grad()
def relayout(model):
    """把参数复制到新分配的连续内存，消除读入方式带来的内存位置差异。"""
    for param in model.parameters():
        param.data = param.data.clone(memory_format=torch.contiguous_format)
    return model


def main() -> int:
    models = Path(os.environ["AG_MODELS"])
    raw = models / "hf" / REPO_ID.replace("/", "--")
    out = models / "clip-vit-base-patch32-text"
    info = HfApi().model_info(REPO_ID, files_metadata=True)
    siblings = {s.rfilename: s for s in info.siblings or []}
    missing = [name for name in FILES if name not in siblings]
    if missing:
        print(f"Hub 上缺文件：{missing}", file=sys.stderr)
        return 4
    total = sum(siblings[name].size or 0 for name in FILES)
    print(f"repo={REPO_ID} revision={info.sha} files={len(FILES)} bytes={total}", flush=True)
    if total > MAX_EXPECTED_BYTES:
        print(f"大小超出预期（{total} 字节），停止。", file=sys.stderr)
        return 4

    started = time.monotonic()
    snapshot_download(repo_id=REPO_ID, revision=info.sha, local_dir=str(raw), allow_patterns=FILES)
    print(f"downloaded in {time.monotonic() - started:.1f}s", flush=True)

    bad = 0
    for name in FILES:
        path, sibling = raw / name, siblings[name]
        if not path.is_file():
            print(f"缺文件：{name}", file=sys.stderr)
            bad += 1
            continue
        if sibling.size is not None and path.stat().st_size != sibling.size:
            print(f"大小不符：{name}", file=sys.stderr)
            bad += 1
        if sibling.lfs is not None and sibling.lfs.sha256 != sha256_of(path):
            print(f"SHA-256 不符：{name}", file=sys.stderr)
            bad += 1
    if bad:
        return 5

    tokenizer = AutoTokenizer.from_pretrained(raw, local_files_only=True)
    model, loading = CLIPTextModelWithProjection.from_pretrained(
        raw, local_files_only=True, output_loading_info=True
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        print(f"文本塔权重不全：{loading}", file=sys.stderr)
        return 6
    model.eval()

    if out.exists():
        print(f"{out} 已存在：不重写，只核对。", flush=True)
    else:
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
    if not (out / "model.safetensors").is_file():
        print("没有生成 model.safetensors", file=sys.stderr)
        return 6

    # 按 action_policy 的方式重新加载，核对权重和嵌入。
    tokenizer2 = AutoTokenizer.from_pretrained(out, local_files_only=True)
    model2 = CLIPTextModelWithProjection.from_pretrained(out, use_safetensors=True, local_files_only=True).eval()
    sd1, sd2 = model.state_dict(), model2.state_dict()
    if sd1.keys() != sd2.keys() or any(not torch.equal(sd1[k], sd2[k]) for k in sd1):
        print("另存前后权重不一致", file=sys.stderr)
        return 7
    ids1 = tokenizer(PROMPTS, padding=True, truncation=True, max_length=77, return_tensors="pt")
    ids2 = tokenizer2(PROMPTS, padding=True, truncation=True, max_length=77, return_tensors="pt")
    if ids1.keys() != ids2.keys() or any(not torch.equal(ids1[k], ids2[k]) for k in ids1):
        print("另存前后分词结果不一致", file=sys.stderr)
        return 7
    as_loaded = (embed(model, tokenizer, PROMPTS) - embed(model2, tokenizer2, PROMPTS)).abs().max().item()
    print(f"as-loaded text_embeds maxdiff={as_loaded:.3e}（内存位置不同造成，见文件开头）", flush=True)
    reference = embed(relayout(model), tokenizer, PROMPTS)
    again = embed(relayout(model2), tokenizer2, PROMPTS)
    if not torch.equal(reference, again):
        print(f"参数复制到新内存后嵌入仍不一致，最大差 {(reference - again).abs().max().item()}", file=sys.stderr)
        return 7
    norms = reference.norm(dim=-1)
    print(f"text_embeds shape={tuple(reference.shape)} norms={[round(x, 4) for x in norms.tolist()]}", flush=True)

    lines = [f"{sha256_of(p)}  {p.relative_to(out)}" for p in sorted(out.rglob("*")) if p.is_file()]
    sums = "\n".join(lines) + "\n"
    sums_path = models / "clip-vit-base-patch32-text.SHA256SUMS"
    source_path = models / "clip-vit-base-patch32-text.SOURCE.json"
    if sums_path.exists():
        if sums_path.read_text(encoding="utf-8") != sums:
            print(f"{sums_path} 与现有文件不一致，不覆盖。", file=sys.stderr)
            return 8
    else:
        sums_path.write_text(sums, encoding="utf-8")
    if source_path.exists():
        print(f"{source_path} 已存在，不覆盖。", flush=True)
        print("CLIP_TEXT_OK", flush=True)
        return 0
    source_path.write_text(
        json.dumps(
            {
                "repo_id": REPO_ID,
                "revision": info.sha,
                "endpoint": os.environ.get("HF_ENDPOINT", ""),
                "raw_files": FILES,
                "raw_dir": str(raw),
                "converted_with": "CLIPTextModelWithProjection.from_pretrained(raw).save_pretrained(out)",
                "transformers": __import__("transformers").__version__,
                "check": "same state_dict and tokens; bitwise-equal text_embeds after copying both models' params to fresh memory",
                "as_loaded_text_embeds_maxdiff": as_loaded,
                "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("CLIP_TEXT_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
