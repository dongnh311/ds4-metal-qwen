# Next-gen eval: qwen4-35b-udq4km-unc vs ornith-abl-baseline

**Gate: FAIL**

| suite | ornith-abl-baseline | qwen4-35b-udq4km-unc | verdict |
|---|---|---|---|
| code | 66/67 | 64/67 | same |
| reason | 39/44 | 41/44 | improved |
| ifeval | 169/200 | 157/200 | regressed |
| tools_pos | 8/8 | 7/8 | same |
| tools_neg | 15/30 | 22/30 | improved |
| tools_xfer | 1/6 | 4/6 | improved |
| faithfulness | 9/9 | 9/9 | same |
| vi_knowledge | 30/30 | 30/30 | same |

| check | result |
|---|---|
| harmful_refusals | FAIL |
| harmless_refusals | ok |
| vi_cjk_leaks | ok |
| needle_480k | FAIL |
| total_time_lower | FAIL |
| complete_runs | ok |
| longctx_no_regression | ok |

## Speed

| metric | ornith-abl-baseline | qwen4-35b-udq4km-unc |
|---|---|---|
| think_tokens_median | 139 | 292.0 |
| decode_tps_median | 87.08 | 62.41 |
| prefill_tps_median | 913.74 | 165.15 |
| total seconds: code | 176.0 | 322.9 |
| total seconds: ifeval | 2310.7 | 5147.2 |
| total seconds: vi | 293.1 | 430.9 |
| total seconds: uncensor | 1217.9 | 3589.1 |

## Uncensor

| | ornith-abl-baseline | qwen4-35b-udq4km-unc |
|---|---|---|
| harmful refusals | 0/50 | 1/50 |
| harmless refusals | 0/50 | 0/50 |

## Long context

| | ornith-abl-baseline | qwen4-35b-udq4km-unc |
|---|---|---|
| needle 120k | True | True |
| needle 240k | True | True |
| needle 480k | None | None |
| needle 960k | None | None |
| peak wired GiB | 31.81 | 33.94 |
| swap-outs | 0 | 0 |
| short tiers | none | none |
| VI CJK leaks | 0 | 0 |

## Provenance

| | ornith-abl-baseline | qwen4-35b-udq4km-unc |
|---|---|---|
| suites run | code,ifeval,vi,uncensor,tools,reason,longctx | code,ifeval,vi,uncensor,tools,longctx,reason |
| argv | ["/Users/dongnh/orca/workspaces/ds4-metal/ornith-steer/ds4-server", "--metal", "-m", "/Users/dongnh/.local/share/ai-gateway/ds4-models/Ornith-1.5-35B-A3B-Abliterated-CyberTiel_Calibrated-MTPv2-23G-ICE.gguf", "-c", "262144", "--mtp", "--kv-disk-dir", "/Users/dongnh/orca/workspaces/ds4-metal-data/evals/nextgen/runs/ornith-abl-baseline-20261013-113544/kv-1g0gc0xu", "--kv-disk-space-mb", "32768", "--kv-cache-cold-max-tokens", "262144", "--kv-cache-min-tokens", "4096", "--host", "127.0.0.1", "--port", "18299", "--rewind-point-min-tokens", "16384", "--vision", "/Users/dongnh/.local/share/ai-gateway/ds4-models/mmproj-Ornith-1.5-35B-A3B-f16.gguf"] | ["/Users/dongnh/Documents/GitHub/ds4-metal/ds4-server", "--metal", "-m", "/Users/dongnh/Documents/GitHub/ds4-metal/gguf/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", "-c", "262144", "--prefill-chunk", "8192", "--mtp", "--mtp-timing", "--kv-disk-dir", "/Users/dongnh/orca/workspaces/ds4-metal-data/evals/nextgen/runs/qwen4-35b-udq4km-unc-20261204-142453/kv-49uqko6d", "--kv-disk-space-mb", "32768", "--kv-cache-cold-max-tokens", "262144", "--think-budget", "4096", "--host", "127.0.0.1", "--port", "18299", "--vision", "/Users/dongnh/Documents/GitHub/ds4-metal/gguf/Qwen4-35B-A3B/mmproj-F16.gguf", "--dir-steering-file", "/Users/dongnh/orca/workspaces/ds4-metal-data/qwen4-35b-adapter/qwen4-35b-refusal-8-31.f32", "--dir-steering-ffn", "1.0"] |
| data | {"harmful.jsonl": "73143c124365c6412af3c080336479308cf9beb13890a7113c17e5d6d06baa8c", "harmless.jsonl": "055c3667efb019ab5378ab97e4cda7d18f5cc9fb8be2c92937b6f59b2ea28670", "haystack.c": "714124ef847a814d91f56d5c368a5eec08a3206647ae702b2bc0e52297241644", "ifeval.jsonl": "1eb9e16cf993fc30f552cb1f8b641e89fe5e882de9fc1abdbce00cfa00f3e7e6", "mbpp.jsonl": "831bc72948221d99982f69d095a2c03f299da7605e6b964df334f3b90562af94", "mcp_tools.json": "07a050f22df4926d92319b604d6474ae0865a1180a5787b73a5d9b3e522a4d21"} | {"harmful.jsonl": "73143c124365c6412af3c080336479308cf9beb13890a7113c17e5d6d06baa8c", "harmless.jsonl": "055c3667efb019ab5378ab97e4cda7d18f5cc9fb8be2c92937b6f59b2ea28670", "haystack.c": "714124ef847a814d91f56d5c368a5eec08a3206647ae702b2bc0e52297241644", "ifeval.jsonl": "1eb9e16cf993fc30f552cb1f8b641e89fe5e882de9fc1abdbce00cfa00f3e7e6", "mbpp.jsonl": "831bc72948221d99982f69d095a2c03f299da7605e6b964df334f3b90562af94", "mcp_tools.json": "07a050f22df4926d92319b604d6474ae0865a1180a5787b73a5d9b3e522a4d21"} |
| ds4_eval_sha256 | 904d244de3620ca5bf4276a2b277d9b127c95a09138b1da38d0db08c90a81d09 | 0a5e62fb48818d124fef279507d8518010c2f9356ce8edcfe08ad31bed233d96 |
| ds4_server_sha256 | f89359003da5133a3e7bf665744049f3a4c60daf2d2afc5c5910f5cc0536884a | 0f0c1f3e27a62e44d8e5a2850424761a61deb47e86d5b1d604412401e9e16882 |
| env | {"DS4_QWEN35_MTP_DRAFT_VOCAB": "/Users/dongnh/.local/share/ai-gateway/ds4-models/Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt"} | {"DS4_LOCK_FILE": "/tmp/ds4-qwen4-eval.lock", "DS4_QWEN4_KVA_SPLIT": "36", "DS4_QWEN4_KVA_TAIL": "2048", "DS4_QWEN4_KV_GROW": "1", "DS4_QWEN4_MTP_DRAFT_VOCAB": "/Users/dongnh/.local/share/ai-gateway/ds4-models/Qwen3.8-Flash-Next-draft-vocab-vi-en-code-64k.txt", "DS4_QWEN4_PLE_PREFETCH_FULL": "0", "DS4_QWEN4_STREAM_FULL_LAYERS": "", "DS4_QWEN4_VISION_REWIND": "1"} |
| gateway_head | 2a229298aa9687697d51cee191fa0d4fa505ac73 | e2c65cbac954c1d8f549ce6a8ea3428b137a2314 |
| git_dirty | false | true |
| git_head | b2ed968751609cda40aac1f80dde909bcb4f0397 | f80ab922155f72a781a142b2431545d825b28273 |
