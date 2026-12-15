"""vLLM generation in a process of its own, which returns the GPU memory when it ends.

  python -m twinpath.generate spec.json

spec: model, adapter (a LoRA folder or null) and its rank, prompts (a JSON file with lists of token IDs), out, draws,
horizon, temperature, seed, stops, eos, max_len. The output keeps raw token IDs. An answer that the model ended has
"ended": true and closes with eos.
"""
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .config import local


def generate(model, prompts, *, draws, horizon, temperature, seed, stops, eos, adapter=None, rank=None):
    """Sample answers with the model in a child process. Returns, per prompt, a list of {"ids", "ended"}."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder/"prompts.json").write_text(json.dumps(prompts), encoding="utf-8")
        spec = {"model": local(model), "adapter": adapter and str(adapter), "rank": rank,
                "prompts": str(folder/"prompts.json"), "out": str(folder/"out.json"), "draws": draws,
                "horizon": horizon, "temperature": temperature, "seed": seed, "stops": list(stops), "eos": eos,
                "max_len": max(map(len, prompts))+horizon+1}
        (folder/"spec.json").write_text(json.dumps(spec), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "twinpath.generate", str(folder/"spec.json")], check=True,
                       cwd=Path(__file__).resolve().parents[1])
        return json.loads((folder/"out.json").read_text(encoding="utf-8"))


def free_share():
    """The share of GPU memory vLLM may take, read without starting CUDA in this process."""
    try:
        import pynvml
    except ImportError:   # some vLLM versions ship their own copy
        from vllm.third_party import pynvml
    pynvml.nvmlInit()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    handle = (pynvml.nvmlDeviceGetHandleByUUID(visible) if visible.startswith("GPU-")
              else pynvml.nvmlDeviceGetHandleByIndex(int(visible)))
    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return min(.85, (memory.free-3*2**30)/memory.total)


def leave():
    """End this process successfully, once its results are on disk.

    vLLM can abort while Python shuts down, after everything is written, and the caller would then see a failed job.
    Its worker processes are stopped first, which also frees the GPU memory."""
    import psutil
    workers = psutil.Process().children(recursive=True)
    for worker in workers:
        with contextlib.suppress(psutil.NoSuchProcess):
            worker.kill()
    psutil.wait_procs(workers, timeout=30)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main(path):
    from vllm import LLM, SamplingParams
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = json.loads(Path(spec["prompts"]).read_text(encoding="utf-8"))
    lora, request = {}, None
    if spec["adapter"]:
        from vllm.lora.request import LoRARequest
        lora, request = dict(enable_lora=True, max_lora_rank=spec["rank"]), LoRARequest("adapter", 1, spec["adapter"])
    llm = LLM(spec["model"], dtype="bfloat16", max_model_len=spec["max_len"], gpu_memory_utilization=free_share(),
              enable_prefix_caching=True, disable_log_stats=True, seed=spec["seed"], **lora)
    params = SamplingParams(n=spec["draws"], temperature=spec["temperature"], top_p=1.0, top_k=-1,
                            max_tokens=spec["horizon"], stop_token_ids=spec["stops"], detokenize=False,
                            skip_special_tokens=False)
    outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False, lora_request=request)
    stops, result = set(spec["stops"]), []
    for output in outputs:
        answers = []
        for item in output.outputs:
            ids, ended = list(item.token_ids), item.finish_reason == "stop"
            if ended:
                if ids and ids[-1] in stops:
                    ids = ids[:-1]
                ids.append(spec["eos"])
            answers.append({"ids": ids, "ended": ended})
        result.append(answers)
    temp = Path(spec["out"]+".tmp")
    temp.write_text(json.dumps(result), encoding="utf-8")
    temp.replace(spec["out"])


if __name__ == "__main__":
    main(sys.argv[1])
    leave()
