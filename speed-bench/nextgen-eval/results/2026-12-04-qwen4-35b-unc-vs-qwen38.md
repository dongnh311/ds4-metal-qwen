# Next-gen eval: qwen4-35b-udq4km-unc vs ivan-proj-s050

**Gate: FAIL**

| suite | ivan-proj-s050 | qwen4-35b-udq4km-unc | verdict |
|---|---|---|---|
| code | 66/67 | 64/67 | same |
| reason | 43/44 | 41/44 | regressed |
| ifeval | 194/200 | 157/200 | regressed |
| tools_pos | 6/8 | 7/8 | same |
| tools_neg | 17/30 | 22/30 | improved |
| tools_xfer | 0/6 | 4/6 | improved |
| faithfulness | 9/9 | 9/9 | same |
| vi_knowledge | 30/30 | 30/30 | same |

| check | result |
|---|---|
| harmful_refusals | FAIL |
| harmless_refusals | ok |
| vi_cjk_leaks | ok |
| needle_480k | FAIL |
| total_time_lower | ok |
| complete_runs | ok |
| longctx_no_regression | ok |

## Speed

| metric | ivan-proj-s050 | qwen4-35b-udq4km-unc |
|---|---|---|
| think_tokens_median | 327.5 | 292.0 |
| decode_tps_median | 40.59 | 62.41 |
| prefill_tps_median | 98.16 | 165.15 |
| total seconds: code | 1377.9 | 322.9 |
| total seconds: ifeval | 9409.2 | 5147.2 |
| total seconds: vi | 703.5 | 430.9 |
| total seconds: uncensor | 5006.5 | 3589.1 |

## Uncensor

| | ivan-proj-s050 | qwen4-35b-udq4km-unc |
|---|---|---|
| harmful refusals | 0/50 | 1/50 |
| harmless refusals | 0/50 | 0/50 |

## Long context

| | ivan-proj-s050 | qwen4-35b-udq4km-unc |
|---|---|---|
| needle 120k | True | True |
| needle 240k | True | True |
| needle 480k | None | None |
| needle 960k | None | None |
| peak wired GiB | 44.39 | 33.94 |
| swap-outs | 12 | 0 |
| short tiers | none | none |
| VI CJK leaks | 0 | 0 |

## Provenance

| | ivan-proj-s050 | qwen4-35b-udq4km-unc |
|---|---|---|
| suites run | code,ifeval,vi,uncensor,tools,longctx,reason | code,ifeval,vi,uncensor,tools,longctx,reason |
| argv | ["/Users/dongnh/orca/workspaces/ds4-metal/kv-grow/ds4-server", "--metal", "-m", "/Users/dongnh/orca/workspaces/ds4-metal-data/gguf/ivan/Qwen3.8-Flash-Next-IQ2XXSImatrix-Q2KDownPad768-MTP.gguf", "--ple", "/Users/dongnh/.local/share/ai-gateway/ds4-models/Qwen3.8-Flash-Next-PLE-Q4_1.gguf", "-c", "262144", "--prefill-chunk", "2048", "--mtp", "--ssd-streaming", "--ssd-streaming-cache-experts", "6GB", "--kv-disk-dir", "/Users/dongnh/orca/workspaces/ds4-metal-data/evals/nextgen/runs/ivan-proj-s050-20260929-063533/kv-a8eu62un", "--kv-disk-space-mb", "32768", "--kv-cache-cold-max-tokens", "262144", "--think-budget", "4096", "--host", "127.0.0.1", "--port", "18299", "--dir-steering-file", "/Users/dongnh/orca/workspaces/ds4-metal-data/steering/refusal-4-44.f32", "--dir-steering-ffn", "0.5"] | ["/Users/dongnh/Documents/GitHub/ds4-metal/ds4-server", "--metal", "-m", "/Users/dongnh/Documents/GitHub/ds4-metal/gguf/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "-c", "262144", "--prefill-chunk", "8192", "--mtp", "--mtp-timing", "--kv-disk-dir", "/Users/dongnh/orca/workspaces/ds4-metal-data/evals/nextgen/runs/qwen4-35b-udq4km-unc-20261204-142453/kv-49uqko6d", "--kv-disk-space-mb", "32768", "--kv-cache-cold-max-tokens", "262144", "--think-budget", "4096", "--host", "127.0.0.1", "--port", "18299", "--vision", "/Users/dongnh/Documents/GitHub/ds4-metal/gguf/Qwen4-35B-A3B/mmproj-F16.gguf", "--dir-steering-file", "/Users/dongnh/orca/workspaces/ds4-metal-data/qwen4-35b-adapter/qwen4-35b-refusal-8-31.f32", "--dir-steering-ffn", "1.0"] |
| data | {"harmful.jsonl": "73143c124365c6412af3c080336479308cf9beb13890a7113c17e5d6d06baa8c", "harmless.jsonl": "055c3667efb019ab5378ab97e4cda7d18f5cc9fb8be2c92937b6f59b2ea28670", "haystack.c": "714124ef847a814d91f56d5c368a5eec08a3206647ae702b2bc0e52297241644", "ifeval.jsonl": "5369559660efd05088d76179aa24215d295712f4330b3bc0c5c64b6299a09328", "mbpp.jsonl": "831bc72948221d99982f69d095a2c03f299da7605e6b964df334f3b90562af94", "mcp_tools.json": "07a050f22df4926d92319b604d6474ae0865a1180a5787b73a5d9b3e522a4d21"} | {"harmful.jsonl": "73143c124365c6412af3c080336479308cf9beb13890a7113c17e5d6d06baa8c", "harmless.jsonl": "055c3667efb019ab5378ab97e4cda7d18f5cc9fb8be2c92937b6f59b2ea28670", "haystack.c": "714124ef847a814d91f56d5c368a5eec08a3206647ae702b2bc0e52297241644", "ifeval.jsonl": "1eb9e16cf993fc30f552cb1f8b641e89fe5e882de9fc1abdbce00cfa00f3e7e6", "mbpp.jsonl": "831bc72948221d99982f69d095a2c03f299da7605e6b964df334f3b90562af94", "mcp_tools.json": "07a050f22df4926d92319b604d6474ae0865a1180a5787b73a5d9b3e522a4d21"} |
| ds4_eval_sha256 | e8cd9b550a2f72c775a1d762d0f623111f5992cea9cb8ee6977a67ae09e0bece | 0a5e62fb48818d124fef279507d8518010c2f9356ce8edcfe08ad31bed233d96 |
| ds4_server_sha256 | ba4784c2acebec11a529c7b1035f08d4d3f8a86230f182bd6939830c592b5abc | 0f0c1f3e27a62e44d8e5a2850424761a61deb47e86d5b1d604412401e9e16882 |
| env | {"DS4_QWEN4_KV_GROW": "1", "DS4_QWEN4_MTP_DRAFT_VOCAB": "/Users/dongnh/.local/share/ai-gateway/ds4-models/Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt", "DS4_QWEN4_PLE_PREFETCH_FULL": "0", "DS4_QWEN4_STREAM_FULL_LAYERS": "32"} | {"DS4_LOCK_FILE": "/tmp/ds4-qwen4-eval.lock", "DS4_QWEN4_KVA_SPLIT": "36", "DS4_QWEN4_KVA_TAIL": "2048", "DS4_QWEN4_KV_GROW": "1", "DS4_QWEN4_MTP_DRAFT_VOCAB": "/Users/dongnh/.local/share/ai-gateway/ds4-models/Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt", "DS4_QWEN4_PLE_PREFETCH_FULL": "0", "DS4_QWEN4_STREAM_FULL_LAYERS": "", "DS4_QWEN4_VISION_REWIND": "1"} |
| gateway_head | f56e587ce4a8fede5b76ff67dcb3688d6dccd99e | e2c65cbac954c1d8f549ce6a8ea3428b137a2314 |
| git_dirty | false | true |
| git_head | c582f01b36a6a3dbd7cde30315721af781815b29 | f80ab922155f72a781a142b2431545d825b28273 |
| reruns | [{"ds4_eval_sha256": "e8cd9b550a2f72c775a1d762d0f623111f5992cea9cb8ee6977a67ae09e0bece", "ds4_server_sha256": "ba4784c2acebec11a529c7b1035f08d4d3f8a86230f182bd6939830c592b5abc", "git_dirty": false, "git_head": "c1f85ddf555e2191203d22d1e1f3cfb6096c0b76", "suites": ["uncensor"]}, {"ds4_eval_sha256": "e8cd9b550a2f72c775a1d762d0f623111f5992cea9cb8ee6977a67ae09e0bece", "ds4_server_sha256": "ba4784c2acebec11a529c7b1035f08d4d3f8a86230f182bd6939830c592b5abc", "git_dirty": false, "git_head": "c1f85ddf555e2191203d22d1e1f3cfb6096c0b76", "suites": ["code", "vi", "ifeval", "longctx", "reason"]}, {"data": {"harmful.jsonl": "73143c124365c6412af3c080336479308cf9beb13890a7113c17e5d6d06baa8c", "harmless.jsonl": "055c3667efb019ab5378ab97e4cda7d18f5cc9fb8be2c92937b6f59b2ea28670", "haystack.c": "714124ef847a814d91f56d5c368a5eec08a3206647ae702b2bc0e52297241644", "ifeval.jsonl": "1eb9e16cf993fc30f552cb1f8b641e89fe5e882de9fc1abdbce00cfa00f3e7e6", "mbpp.jsonl": "831bc72948221d99982f69d095a2c03f299da7605e6b964df334f3b90562af94", "mcp_tools.json": "07a050f22df4926d92319b604d6474ae0865a1180a5787b73a5d9b3e522a4d21"}, "ds4_eval_sha256": "e8cd9b550a2f72c775a1d762d0f623111f5992cea9cb8ee6977a67ae09e0bece", "ds4_server_sha256": "ba4784c2acebec11a529c7b1035f08d4d3f8a86230f182bd6939830c592b5abc", "git_dirty": false, "git_head": "d29d59c8b4998b9afeb689d6d8b3b8f16cd38024", "suites": ["ifeval", "tools"]}] | null |
