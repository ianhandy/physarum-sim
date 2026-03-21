# Physarum Transport Networks

Million-agent slime mold simulation creating biological transport networks. WebGL2 GPU-driven.

Based on Jeff Jones 2010: "Characteristics of Pattern Formation and Evolution in Approximations of Physarum Transport Networks"

## Run

Serve the directory with any static file server:

```bash
npx serve .
# or
python3 -m http.server 8000
```

Open in browser. Requires WebGL2 with float texture support (all modern browsers).

## Controls

- **Click** — spawn agent cluster
- **Shift+click** — add food source (high pheromone)
- **H** — toggle control panel
- **Presets** — Organic, Dense Web, Sparse, Pulsating, Spiral, Tendrils, Network, Maze
- **Palettes** — FunForrest, Bioluminescence, Ember, Ocean, Monochrome
- **Save PNG** — export current frame

## Architecture

All computation runs on the GPU via WebGL2:

1. **Agent state** — stored in float textures (1024x1024 = 1M agents max). Each texel: position (RG), heading (B), type (A).
2. **Agent update** — fragment shader: sense pheromone at 3 points, rotate toward strongest, move forward.
3. **Trail deposit** — agents rendered as GL_POINTS with additive blending onto trail map.
4. **Diffusion + decay** — 3x3 mean blur + exponential decay on trail map (dual framebuffer ping-pong).
5. **Display** — trail map rendered with selectable color ramp (5 palettes) and bloom.
