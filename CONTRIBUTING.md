# Development

```bash
uv run pytest -n 6
```

The tests use fake models and need no GPU. To also check the NVIDIA code against the real library:

```bash
uv run --with diffsynth==2.2.5 pytest tests/test_cuda.py tests/test_qwen_image.py
```

The design is in [docs/design/PLAN.md](docs/design/PLAN.md), and the one for LoRAs in
[docs/design/lora-plan.md](docs/design/lora-plan.md).
