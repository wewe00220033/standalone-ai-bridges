# doko-bridge — Doko (Duck.ai) OpenAI-compatible bridge on `127.0.0.1:8027`

Standalone local bridge in Python that exposes Duck.ai (Doko) models (including GPT Image / GPT-6 Luna image & vision models) via an OpenAI-compatible `/v1/chat/completions` and `/v1/models` API.

## Run

- Windows launcher: `start.bat` (in this folder), or `python start.py`.
- Direct: `python doko_bridge.py` (defaults to `127.0.0.1:8027`).

## Tests

- `py -3.12 -m pytest test_doko_bridge_image_inputs.py test_doko_guards_backoff.py test_doko_visual_judge.py test_v2_suite.py -q`.
- These tests run offline against local mocks and do not hit Duck.ai or live external APIs.

## Notes

- Runtime logs and generated outputs are written under local runtime/output folders relative to the bridge directory; personal machine paths are intentionally not hardcoded.
- Doko vision bridge (`:8027`) is separate from the `doko_img_*` image-generation tools.
