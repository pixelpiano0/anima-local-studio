import argparse, datetime, json, os, shutil, subprocess, sys
from pathlib import Path

MEMORY_MODES = ("fast", "safe", "eco")


def resolve_runner_options(argv=None, environ=None):
    env = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description="Standalone Anima LoRA training runner")
    parser.add_argument("--test", action="store_true", help="Run a 2-step smoke test in scratch/")
    parser.add_argument("--memory-mode", "--memory_mode", dest="memory_mode", default=None,
                        help="Memory profile: fast, safe, or eco")
    parser.add_argument("--eco", action="store_true", help="Shortcut for --memory-mode eco")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    raw_mode = "eco" if args.eco else (args.memory_mode or env.get("ANIMA_MEMORY_MODE", "")).strip().lower()
    memory_mode = raw_mode or "fast"
    if memory_mode not in MEMORY_MODES:
        raise ValueError(f"Unsupported memory mode: {memory_mode!r}. Expected one of {MEMORY_MODES}.")

    if memory_mode == "eco":
        default_skip = "0"
        default_swap = "8"
        optimizer_type = "AdamW8bit"
        split_attn = True
    elif memory_mode == "safe":
        default_skip = "0"
        default_swap = "0"
        optimizer_type = "AdamW"
        split_attn = True
    else:
        default_skip = "0" if args.test else "6"
        default_swap = "0"
        optimizer_type = "AdamW"
        split_attn = False

    skip_blocks = int(env.get("ANIMA_SKIP_BLOCKS", default_skip))
    if not 0 <= skip_blocks <= 28:
        raise ValueError("ANIMA_SKIP_BLOCKS must be between 0 and 28.")
    blocks_to_swap = int(env.get("ANIMA_BLOCKS_TO_SWAP", default_swap))
    if not 0 <= blocks_to_swap <= 28:
        raise ValueError("ANIMA_BLOCKS_TO_SWAP must be between 0 and 28.")

    return {
        "test": bool(args.test),
        "memory_mode": memory_mode,
        "skip_blocks": skip_blocks,
        "blocks_to_swap": blocks_to_swap,
        "optimizer_type": optimizer_type,
        "split_attn": split_attn,
    }


def build_runner_command_and_env(root, app, config, output, name, options, environ=None):
    py = root / "python" / "python.exe"
    scripts = root / "sd-scripts-main"
    test = options["test"]
    cmd = [
        str(py), str(scripts / "anima_train_network.py"),
        "--pretrained_model_name_or_path", str(app / "models/diffusion_models/anima-base-v1.0.safetensors"),
        "--qwen3", str(app / "models/text_encoders/qwen_3_06b_base.safetensors"),
        "--vae", str(app / "models/vae/qwen_image_vae.safetensors"),
        "--dataset_config", str(config), "--output_dir", str(output), "--output_name", name,
        "--save_model_as", "safetensors", "--network_module", "networks.lora_anima", "--network_dim", "8",
        "--network_train_unet_only", "--learning_rate", "0.0001",
        "--optimizer_type", options["optimizer_type"],
        "--lr_scheduler", "constant", "--timestep_sampling", "sigmoid", "--discrete_flow_shift", "1.0",
        "--max_train_steps", "2" if test else "300", "--mixed_precision", "fp16", "--save_precision", "fp16",
        "--gradient_checkpointing", "--gradient_checkpointing_skip_blocks", str(options["skip_blocks"]),
        "--cache_latents_to_disk", "--cache_text_encoder_outputs_to_disk",
        "--qwen_image_vae_2d", "--max_data_loader_n_workers", "0",
    ]
    if options["blocks_to_swap"] > 0:
        cmd += ["--blocks_to_swap", str(options["blocks_to_swap"])]
    if options["split_attn"]:
        cmd.append("--split_attn")
    if not test:
        cmd += ["--save_every_n_steps", "100"]

    env = dict(os.environ if environ is None else environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.update({
        "HF_HOME": str(root / "cache" / "huggingface"),
        "TEMP": str(root / "scratch"),
        "TMP": str(root / "scratch"),
        "PYTHONUTF8": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    return cmd, env


def main(argv=None):
    root = Path(__file__).resolve().parent
    app = root.parent / "ComfyUI-Local" / "ComfyUI_windows_portable" / "ComfyUI"
    options = resolve_runner_options(argv)
    test = options["test"]
    source_dataset = root / "scratch" / "test_dataset" if test else Path(os.environ.get("ANIMA_DATASET_DIR", str(root / "curated_style")))
    name = "test_only" if test else "anima_lora_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset = source_dataset if test else root / "runs" / name / "dataset"
    output = root / "scratch" / "test_output" if test else app / "models" / "loras"
    source_dataset.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    images = [p for p in source_dataset.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if not images:
        print(f"No images found in {source_dataset}. Add reference images and matching .txt captions first.", flush=True)
        return 2
    missing = [p.name for p in images if not p.with_suffix(".txt").is_file() or not p.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()]
    if missing:
        print("Each image needs a same-name, non-empty UTF-8 .txt caption. Missing:", ", ".join(missing[:20]), flush=True)
        return 2
    if not test:
        dataset.mkdir(parents=True, exist_ok=False)
        for p in images:
            shutil.copy2(p, dataset / p.name)
            shutil.copy2(p.with_suffix(".txt"), dataset / p.with_suffix(".txt").name)
        print(f"Training snapshot: {dataset}", flush=True)
    config = root / "scratch" / ("test_dataset.toml" if test else "dataset_config.toml")
    config.write_text(
        "[general]\ncaption_extension = '.txt'\nshuffle_caption = false\nkeep_tokens = 1\nenable_bucket = true\n\n"
        "[[datasets]]\nresolution = 1024\nbatch_size = 1\n\n[[datasets.subsets]]\n"
        f"image_dir = '{dataset}'\nnum_repeats = 1\n",
        encoding="utf-8",
    )
    scripts = root / "sd-scripts-main"
    print(
        f"Memory mode: {options['memory_mode']} | retained blocks: {options['skip_blocks']} | "
        f"blocks_to_swap: {options['blocks_to_swap']} | optimizer: {options['optimizer_type']} | "
        f"split_attn: {options['split_attn']}",
        flush=True,
    )
    cmd, env = build_runner_command_and_env(root, app, config, output, name, options)
    print(f"Training {len(images)} images. Output: {output / (name + '.safetensors')}", flush=True)
    res = subprocess.run(cmd, cwd=scripts, env=env)
    print("Trainer exit code:", res.returncode, flush=True)
    if res.returncode == 0 and not test:
        import torch
        from safetensors.torch import load_file
        result = output / (name + ".safetensors")
        if not result.exists():
            raise RuntimeError("Training finished but output LoRA was not found.")
        tensors = load_file(str(result), device="cpu")
        if any(not torch.isfinite(t).all().item() for t in tensors.values()):
            raise RuntimeError("Non-finite LoRA weights; do not use this checkpoint.")
        template = root.parent / "ComfyUI-Local" / "Anima-Turbo.json"
        graph = json.loads(template.read_text(encoding="utf-8"))
        nodes = graph["nodes"]
        unet = next(n for n in nodes if n["id"] == 44)
        unet["widgets_values"][0] = "anima-base-v1.0.safetensors"
        unet["outputs"][0]["links"] = [86]
        sampler = next(n for n in nodes if n["id"] == 19)
        sampler["widgets_values"] = [42, "randomize", 30, 4, "euler", "simple", 1]
        positive = next(n for n in nodes if n["id"] == 11)
        trigger_prefix = os.environ.get("ANIMA_TRIGGER_WORD", "").strip()
        positive["widgets_values"][0] = (
            (f"{trigger_prefix}, " if trigger_prefix else "")
            + "masterpiece, best quality, 1girl, solo, long silver hair, blue eyes, white dress, standing in a flower garden, sunlight, detailed background, anime illustration"
        )
        for n in nodes:
            if n["id"] == 1:
                n["widgets_values"] = ["Anima-Style"]
            if n["id"] == 49:
                n["widgets_values"] = ["Anima-Style-HD"]
        nodes.append({
            "id": 50, "type": "LoraLoaderModelOnly", "pos": [350, 40], "size": [280, 84],
            "flags": {}, "order": 1, "mode": 0,
            "inputs": [{"name": "model", "type": "MODEL", "link": 86}],
            "outputs": [{"name": "MODEL", "type": "MODEL", "links": [79]}],
            "properties": {"Node name for S&R": "LoraLoaderModelOnly"},
            "widgets_values": [result.name, 0.8],
        })
        for link in graph["links"]:
            if link[0] == 79:
                link[1] = 50
        graph["links"].append([86, 44, 0, 50, 0, "MODEL"])
        graph["last_node_id"] = 50
        graph["last_link_id"] = 86
        dest = app / "user/default/workflows" / ("Anima-LoRA-" + name + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
        print("LoRA checked. ComfyUI workflow:", dest, flush=True)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
