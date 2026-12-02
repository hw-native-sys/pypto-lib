# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Greedy text generation with the original Qwen3.5-0.8B chat template."""
import argparse

from transformers import AutoTokenizer

from models.qwen3_5_0_8b.model import Model


def main(model_type=Model):
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    encoded = tokenizer.apply_chat_template([dict(role="user", content=args.prompt)], add_generation_prompt=True,
                                            enable_thinking=False, return_dict=True)
    ids = encoded["input_ids"]
    model = model_type(args.model, len(ids) + args.max_new_tokens, args.device,
                       graph=args.graph, prefill_graph=args.graph)
    try:
        answer = list(model.generate(ids, args.max_new_tokens, tokenizer.eos_token_id))
        print(tokenizer.decode(answer, skip_special_tokens=True))
    finally:
        model.close()


if __name__ == "__main__":
    main()
