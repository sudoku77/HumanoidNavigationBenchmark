# Browser example

Example 01 runs ACP's public `g1_29dof.xml` G1 robot with an ACP-style
asynchronous random policy locally in the browser with MuJoCo WASM. The
JavaScript libraries come from a CDN; the WASM binary and generated scene are
served from this directory.

The checked-in example is ready to serve:

```bash
python web/serve.py
```

Open <http://localhost:8000/examples/01/>. Drag to orbit, scroll to zoom, and
use **Reset** or **Pause / Resume**. MuJoCo and Three.js are loaded from jsDelivr;
`vendor/mujoco.wasm`, the MJCF scene, and configuration are hosted here. Physics
and rendering run entirely in the browser; the server only serves static files.
Closing the page stops simulation, releases WASM resources, and shuts down this
local server.

Regenerate the scene after changing the sibling HNB task or assets:

```bash
cd ../humanoid_nav_bench
uv run --frozen python tools/export_web_example_01.py --output ../HumanoidNavigationBenchmark/web/assets/01
```

This browser demo is a visualization feature, not an official benchmark
backend. It retains HNB's exported navigation map, but replaces HNB's
37-action `g1_minimal` robot with ACP's 23-actuator G1 visual/physics asset.
Its controller follows ACP Playground's asynchronous
`beforeStep -> policy inference -> physics step` flow, with a seeded random
torque policy in place of ACP's task-specific ONNX policy.
