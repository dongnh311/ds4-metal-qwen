"""Model regression: neither bans that are never drawn nor the draft may change sampled text.

A sampled DFlash2 block ends at the first token its verify draws outside the
draft, and that token has to be the next one.  Drawing it again gives every
drafted token a second chance: p(x) becomes p(x) * (2 - P(draft)) for drafted
tokens and p(x) * (1 - P(draft)) for all others, so a text that has begun to
repeat itself hardly gets out.  Requests with a logit_bias did that until
b23bff9f.  A seed must give the same text with and without such bans.

The drafter also knows the noise the verify draws by (sample_from_top_k_noise)
and must not leave a trace in what is drawn: a chain (DS4_QWEN4_DRAFT_TREE=0)
has to give the texts a tree gives.  One may differ now and then: the two round
differently in the last bits and at rare places the logits jump by some tenths
for it, on sessions without a drafter too.  The KV cache is F16 as in production;
the 4-bit one rounds in coarse steps and has a text in ten part.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import urllib.request

# CJK tokens: never among the top 20 of an English text
BANS = {"104794": -100, "101919": -100, "112720": -100}
PROMPT = ("<|im_start|>user\nWrite scripts/count.py with argparse and a --json flag.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\nI have the plan. Let me write it.\n\nOK.\n\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--mtp-model", required=True, type=Path)
    parser.add_argument("--draft-vocab", required=True, type=Path)
    parser.add_argument("--server", type=Path, default=Path(__file__).resolve().parents[1] / "ds4-server")
    parser.add_argument("--port", type=int, default=18091)
    parser.add_argument("--seeds", type=int, default=16)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1/"
    env = dict(os.environ, DS4_QWEN4_DFLASH_VOCAB=str(args.draft_vocab.resolve()), DS4_QWEN4_KV_Q4="0",
               DS4_LOCK_FILE=os.path.join(tempfile.gettempdir(), "ds4-test-bias-spec.lock"))
    log = tempfile.NamedTemporaryFile(prefix="ds4-bias-spec-", suffix=".log", delete=False)

    def text(seed, bias):
        body = {"prompt": PROMPT, "max_tokens": 96, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed}
        if bias:
            body["logit_bias"] = BANS
        request = urllib.request.Request(url + "completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(request, timeout=60))["choices"][0]["text"]

    def texts(extra, *biases):
        """The texts of all seeds from one server, once for each of biases."""
        server = subprocess.Popen(
            [str(args.server.resolve()), "-m", str(args.model.resolve()), "--mtp", "--mtp-model",
             str(args.mtp_model.resolve()), "-c", "4096", "--host", "127.0.0.1", "--port", str(args.port)],
            cwd=args.server.resolve().parent, env=dict(env, **extra), stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(240):
                assert server.poll() is None, f"server exited, see {log.name}"
                try:
                    urllib.request.urlopen(url + "models", timeout=2)
                    break
                except OSError:
                    time.sleep(0.5)
            return [[text(seed, bias) for seed in range(1, args.seeds + 1)] for bias in biases]
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
                server.wait(timeout=60)

    plain, banned = texts({}, False, True)
    assert len(set(plain)) > 1, "the seeds all give one text: nothing was sampled"
    same = sum(a == b for a, b in zip(plain, banned))
    print(f"same text with and without bans: {same} of {args.seeds}")
    assert same == args.seeds, "unused bans changed what was sampled"
    chain, = texts({"DS4_QWEN4_DRAFT_TREE": "0"}, False)
    same = sum(a == b for a, b in zip(plain, chain))
    print(f"same text from a tree and from a chain: {same} of {args.seeds}")
    assert same >= args.seeds * 7 // 8, "the draft changed what was sampled"
    print("PASS")


if __name__ == "__main__":
    main()
