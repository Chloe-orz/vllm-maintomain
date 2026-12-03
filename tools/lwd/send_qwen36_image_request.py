# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Send one Qwen3.6 image request through an LWD edge API endpoint."""

import argparse
import base64
import json
import mimetypes
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Edge API base URL ending in /v1")
    parser.add_argument("model", help="Served model name")
    parser.add_argument("image", type=Path, help="Local PNG or JPEG image")
    args = parser.parse_args()

    mime, _ = mimetypes.guess_type(args.image.name)
    if mime not in {"image/png", "image/jpeg"}:
        parser.error("Expected a PNG or JPEG image")
    encoded = base64.b64encode(args.image.read_bytes()).decode("ascii")
    image_url = f"data:{mime};base64,{encoded}"
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": "请分别描述图像左侧和右侧各有什么。"},
                ],
            }
        ],
        "temperature": 0,
        "max_completion_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    api_key = os.environ.get("VLLM_API_KEY") or "EMPTY"
    request = Request(
        f"{args.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except HTTPError as exc:
        print(exc.read().decode("utf-8", errors="replace"), file=sys.stderr)
        raise SystemExit(f"HTTP {exc.code}") from None


if __name__ == "__main__":
    main()
