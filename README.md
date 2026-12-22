# HumanoidNavigationBenchmark

## Browser demo

The demo uses the HNB example-01 map, ACP's public `g1_29dof.xml` visual
robot (23 actuators), MuJoCo WASM, Three.js, and an ACP-style asynchronous
controller with a seeded random torque policy.

```bash
python web/serve.py
```

Open <http://127.0.0.1:8000/examples/01/>. Closing the page stops both the
browser simulation and this local server.
