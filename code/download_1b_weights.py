"""
Direct download of gemma-3-1b-it model.safetensors, bypassing the XET rust client.
Uses Python urllib with standard HTTPS, following the HF redirect to the CDN URL.
Writes to the correct HF cache blob path and creates the snapshot symlink.
"""
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path

BLOB_HASH = "3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6"
CACHE_DIR = Path.home() / ".cache/huggingface/hub/models--google--gemma-3-1b-it"
BLOB_PATH = CACHE_DIR / "blobs" / BLOB_HASH
SNAP_PATH = CACHE_DIR / "snapshots/dcc83ea841ab6100d6b47a070329e1ba4cf78752/model.safetensors"
TMP_PATH  = BLOB_PATH.parent / (BLOB_HASH + ".direct_dl")

HF_URL    = "https://huggingface.co/google/gemma-3-1b-it/resolve/main/model.safetensors"
TOTAL     = 1_999_811_208  # bytes
CHUNK     = 8 * 1024 * 1024  # 8MB chunks


def get_token():
    from huggingface_hub import get_token as _get_token
    return _get_token()


def get_cdn_url(token):
    """Follow HF redirect to get the actual CDN URL."""
    req = urllib.request.Request(
        HF_URL,
        headers={"Authorization": f"Bearer {token}"},
        method="GET"
    )
    # Open and immediately close — we just want the redirected URL
    resp = urllib.request.urlopen(req, timeout=30)
    cdn_url = resp.url
    resp.close()
    return cdn_url


def download(cdn_url_fn, token, dest: Path, total: int):
    """Download to dest using sequential chunked reads with auto-retry + resume."""
    import time

    MAX_RETRIES = 50  # enough for a 2GB file at 200MB/attempt

    for attempt in range(MAX_RETRIES):
        existing = dest.stat().st_size if dest.exists() else 0

        if existing >= total:
            print(f"\n  Complete: {existing:,} bytes")
            return True

        # Get a fresh CDN URL each attempt (signed URLs expire)
        try:
            cdn_url = cdn_url_fn()
        except Exception as e:
            print(f"\n  Could not get CDN URL: {e} — retrying in 5s")
            time.sleep(5)
            continue

        headers = {"Authorization": f"Bearer {token}"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            if attempt == 0 or existing % (200 * 1024 * 1024) < CHUNK:
                print(f"\n  [attempt {attempt+1}] Resuming from {existing/1e9:.2f} GB ({existing/total*100:.1f}%)")
        else:
            print(f"\n  [attempt {attempt+1}] Starting fresh download")

        req = urllib.request.Request(cdn_url, headers=headers)

        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            print(f"\n  HTTP {e.code}: {e.reason} — retrying in 3s")
            time.sleep(3)
            continue
        except Exception as e:
            print(f"\n  Connection error: {e} — retrying in 3s")
            time.sleep(3)
            continue

        mode = "ab" if existing > 0 else "wb"
        written = existing

        try:
            with open(dest, mode) as f:
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                    pct = written / total * 100
                    bar = int(pct / 2)
                    print(f"\r  [{('#'*bar).ljust(50)}] {pct:5.1f}%  {written/1e9:.2f}/{total/1e9:.2f} GB",
                          end="", flush=True)
        except Exception as e:
            print(f"\n  Read error at {written/1e9:.2f} GB: {e} — will resume")
            time.sleep(3)
            continue

    print("\n  Max retries reached.")
    return (dest.stat().st_size if dest.exists() else 0) >= total


def main():
    print("=" * 60)
    print("Direct download: google/gemma-3-1b-it model.safetensors")
    print("=" * 60)

    if BLOB_PATH.exists() and BLOB_PATH.stat().st_size >= TOTAL:
        print(f"  Blob already complete ({BLOB_PATH.stat().st_size:,} bytes)")
    else:
        token = get_token()
        print("  Getting CDN URL...")
        try:
            cdn_url = get_cdn_url(token)
            print(f"  CDN URL: {cdn_url[:80]}...")
        except Exception as e:
            print(f"  Failed to get CDN URL: {e}")
            sys.exit(1)

        print(f"  Downloading to {TMP_PATH}")
        ok = download(lambda: get_cdn_url(token), token, TMP_PATH, TOTAL)
        if not ok:
            print("  Download incomplete — will need to retry")
            sys.exit(1)

        # Rename tmp → final blob
        TMP_PATH.rename(BLOB_PATH)
        print(f"  Renamed to {BLOB_PATH}")

    # Create snapshot symlink if missing
    if not SNAP_PATH.exists():
        rel = os.path.relpath(BLOB_PATH, SNAP_PATH.parent)
        SNAP_PATH.symlink_to(rel)
        print(f"  Created symlink: {SNAP_PATH} -> {rel}")
    else:
        print(f"  Symlink already exists: {SNAP_PATH}")

    # Quick sanity test
    print("\n  Testing model load...")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "google/gemma-3-1b-it"
    tok   = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    ids = tok.apply_chat_template(
        [{"role": "user", "content": "What is the capital of France?"}],
        add_generation_prompt=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=30, do_sample=False, temperature=None, top_p=None)
    resp = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"  Sanity check response: {resp}")

    if "paris" in resp.lower():
        print("  SANITY CHECK PASSED — model is working")
        print("\n  Now run: python3 gemma_1b_replication.py")
    else:
        print("  WARNING: sanity check response looks wrong — weights may still be corrupt")

    print("=" * 60)


if __name__ == "__main__":
    main()
