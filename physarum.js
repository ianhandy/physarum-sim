// Physarum Transport Network Simulation
// WebGL2 GPU-driven agent simulation with pheromone trail dynamics

'use strict';

// ─── GLSL Shaders ────────────────────────────────────────────────

const FULLSCREEN_VERT = `#version 300 es
layout(location=0) in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0, 1);
}`;

// Agent update: sense pheromone, rotate, move. Reads/writes agent state texture.
const AGENT_UPDATE_FRAG = `#version 300 es
precision highp float;

uniform sampler2D u_agents;    // agent state: RG = pos, B = heading (0..1 = 0..2π), A = type
uniform sampler2D u_trail;     // pheromone trail map
uniform vec2 u_trailSize;      // trail texture dimensions
uniform vec2 u_agentTexSize;   // agent texture dimensions
uniform float u_sensorAngle;   // radians
uniform float u_sensorDist;    // pixels in trail space
uniform float u_rotSpeed;      // radians per step
uniform float u_moveSpeed;     // pixels per step
uniform float u_random;        // random seed per frame
uniform float u_depositAmt;    // deposit amount (unused here, used in deposit pass)

in vec2 v_uv;
out vec4 fragColor;

// Hash function for pseudo-random
float hash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

void main() {
  vec4 agent = texture(u_agents, v_uv);
  // Pass through inactive agents
  if (agent.a < -0.5) {
    fragColor = agent;
    return;
  }
  vec2 pos = agent.rg;   // normalized [0,1]
  float heading = agent.b * 6.2831853; // decode to radians
  float agentType = agent.a;

  // Sensor positions in trail UV space
  float sensorDistNorm = u_sensorDist / u_trailSize.x;

  vec2 dirC = vec2(cos(heading), sin(heading));
  vec2 dirL = vec2(cos(heading + u_sensorAngle), sin(heading + u_sensorAngle));
  vec2 dirR = vec2(cos(heading - u_sensorAngle), sin(heading - u_sensorAngle));

  vec2 sC = pos + dirC * sensorDistNorm;
  vec2 sL = pos + dirL * sensorDistNorm;
  vec2 sR = pos + dirR * sensorDistNorm;

  // Sample pheromone at sensor positions (wrap around)
  float valC = texture(u_trail, fract(sC)).r;
  float valL = texture(u_trail, fract(sL)).r;
  float valR = texture(u_trail, fract(sR)).r;

  // Random jitter
  float rng = hash(v_uv * 1000.0 + u_random);

  // Rotation logic (Jeff Jones 2010)
  if (valC > valL && valC > valR) {
    // Continue straight — no rotation
  } else if (valC < valL && valC < valR) {
    // Both sides stronger — rotate randomly
    heading += (rng > 0.5 ? 1.0 : -1.0) * u_rotSpeed;
  } else if (valL > valR) {
    heading += u_rotSpeed;
  } else if (valR > valL) {
    heading -= u_rotSpeed;
  }
  // If equal, no rotation

  // Move forward
  float moveNorm = u_moveSpeed / u_trailSize.x;
  vec2 newDir = vec2(cos(heading), sin(heading));
  pos += newDir * moveNorm;

  // Wrap around
  pos = fract(pos);

  // Encode heading back to [0,1]
  float h01 = fract(heading / 6.2831853);

  fragColor = vec4(pos, h01, agentType);
}`;

// Trail deposit: render agent positions as points, additively blend onto trail map
const DEPOSIT_VERT = `#version 300 es
precision highp float;

uniform sampler2D u_agents;
uniform vec2 u_agentTexSize;
uniform float u_depositAmt;

out float v_deposit;

void main() {
  // Compute texcoord for this agent
  int idx = gl_VertexID;
  int texW = int(u_agentTexSize.x);
  ivec2 coord = ivec2(idx % texW, idx / texW);
  vec4 agent = texelFetch(u_agents, coord, 0);

  vec2 pos = agent.rg;
  v_deposit = u_depositAmt;

  // Map [0,1] pos to clip space [-1,1]
  gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}`;

const DEPOSIT_FRAG = `#version 300 es
precision highp float;
in float v_deposit;
out vec4 fragColor;
void main() {
  fragColor = vec4(v_deposit * 0.01, 0, 0, 1);
}`;

// Trail diffusion + decay: 3x3 mean blur with decay
const DIFFUSE_FRAG = `#version 300 es
precision highp float;

uniform sampler2D u_trail;
uniform vec2 u_texelSize;  // 1.0 / trailSize
uniform float u_decayRate;
uniform float u_diffuseWeight; // 0..1, how much blur vs original

in vec2 v_uv;
out vec4 fragColor;

void main() {
  float sum = 0.0;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      sum += texture(u_trail, v_uv + vec2(float(dx), float(dy)) * u_texelSize).r;
    }
  }
  float blurred = sum / 9.0;
  float original = texture(u_trail, v_uv).r;
  float val = mix(original, blurred, u_diffuseWeight);
  val *= u_decayRate;
  fragColor = vec4(val, 0, 0, 1);
}`;

// Display: trail map → selectable color ramp with glow
const DISPLAY_FRAG = `#version 300 es
precision highp float;

uniform sampler2D u_trail;
uniform int u_palette;  // 0=FunForrest, 1=Bioluminescence, 2=Ember, 3=Ocean, 4=Monochrome
in vec2 v_uv;
out vec4 fragColor;

vec3 colorRamp(float t, int palette) {
  vec3 c0, c1, c2, c3;

  if (palette == 1) {
    // Bioluminescence: deep sea → cyan → green → bright aqua
    c0 = vec3(0.0, 0.02, 0.06);
    c1 = vec3(0.0, 0.35, 0.45);
    c2 = vec3(0.1, 0.75, 0.55);
    c3 = vec3(0.6, 1.0, 0.9);
  } else if (palette == 2) {
    // Ember: black → deep red → orange → bright yellow
    c0 = vec3(0.06, 0.01, 0.0);
    c1 = vec3(0.6, 0.1, 0.02);
    c2 = vec3(0.95, 0.45, 0.05);
    c3 = vec3(1.0, 0.95, 0.5);
  } else if (palette == 3) {
    // Ocean: abyss → deep blue → teal → foam white
    c0 = vec3(0.0, 0.02, 0.05);
    c1 = vec3(0.05, 0.15, 0.45);
    c2 = vec3(0.1, 0.5, 0.65);
    c3 = vec3(0.75, 0.95, 1.0);
  } else if (palette == 4) {
    // Monochrome: black → dark gray → light gray → white
    c0 = vec3(0.03);
    c1 = vec3(0.3);
    c2 = vec3(0.65);
    c3 = vec3(0.95);
  } else {
    // FunForrest: dark (#241200) → amber (#DDC165) → gold (#FFE9A3) → white hot
    c0 = vec3(0.141, 0.071, 0.0);
    c1 = vec3(0.867, 0.757, 0.396);
    c2 = vec3(1.0, 0.914, 0.639);
    c3 = vec3(1.0, 0.98, 0.95);
  }

  if (t < 0.33) {
    return mix(c0, c1, t / 0.33);
  } else if (t < 0.66) {
    return mix(c1, c2, (t - 0.33) / 0.33);
  } else {
    return mix(c2, c3, (t - 0.66) / 0.34);
  }
}

vec3 bgColor(int palette) {
  if (palette == 1) return vec3(0.0, 0.01, 0.03);
  if (palette == 2) return vec3(0.03, 0.005, 0.0);
  if (palette == 3) return vec3(0.0, 0.01, 0.025);
  if (palette == 4) return vec3(0.015);
  return vec3(0.141, 0.071, 0.0) * 0.3;
}

void main() {
  float val = texture(u_trail, v_uv).r;

  // Tonemap — bring out low values, compress highs
  float t = 1.0 - exp(-val * 3.0);

  vec3 col = colorRamp(t, u_palette);

  // Subtle glow: sample neighbors for bloom approximation
  vec2 texel = 1.0 / vec2(textureSize(u_trail, 0));
  float bloom = 0.0;
  bloom += texture(u_trail, v_uv + vec2(-2, 0) * texel).r;
  bloom += texture(u_trail, v_uv + vec2( 2, 0) * texel).r;
  bloom += texture(u_trail, v_uv + vec2(0, -2) * texel).r;
  bloom += texture(u_trail, v_uv + vec2(0,  2) * texel).r;
  bloom *= 0.25;
  float bloomT = 1.0 - exp(-bloom * 2.0);
  vec3 bloomCol = colorRamp(bloomT, u_palette) * 0.15;

  col += bloomCol;

  // Background color
  vec3 bg = bgColor(u_palette);
  col = mix(bg, col, smoothstep(0.0, 0.02, t));

  fragColor = vec4(col, 1.0);
}`;

// Food source: renders a bright gaussian deposit at a point
const FOOD_FRAG = `#version 300 es
precision highp float;
uniform vec2 u_center;   // normalized [0,1]
uniform float u_radius;  // normalized
uniform float u_amount;
uniform vec2 u_texelSize;

in vec2 v_uv;
out vec4 fragColor;

void main() {
  float d = distance(v_uv, u_center) / u_radius;
  float deposit = u_amount * exp(-d * d * 4.0);
  fragColor = vec4(deposit * 0.01, 0, 0, 1);
}`;


// ─── Simulation ──────────────────────────────────────────────────

const AGENT_COUNTS = [32768, 65536, 131072, 262144, 524288, 1048576];
const AGENT_LABELS = ['32K', '64K', '128K', '256K', '500K', '1M'];

const PRESETS = {
  organic: {
    sensorAngle: 22.5, sensorDist: 9, rotSpeed: 45,
    moveSpeed: 1.0, deposit: 5, decay: 0.90, diffusion: 1.0
  },
  dense: {
    sensorAngle: 15, sensorDist: 5, rotSpeed: 60,
    moveSpeed: 0.8, deposit: 8, decay: 0.95, diffusion: 0.8
  },
  sparse: {
    sensorAngle: 45, sensorDist: 24, rotSpeed: 30,
    moveSpeed: 1.5, deposit: 3, decay: 0.85, diffusion: 1.0
  },
  pulsating: {
    sensorAngle: 30, sensorDist: 12, rotSpeed: 90,
    moveSpeed: 1.2, deposit: 10, decay: 0.88, diffusion: 0.6
  },
  spiral: {
    sensorAngle: 10, sensorDist: 16, rotSpeed: 20,
    moveSpeed: 1.0, deposit: 6, decay: 0.93, diffusion: 0.9
  },
  tendrils: {
    sensorAngle: 12, sensorDist: 35, rotSpeed: 25,
    moveSpeed: 1.4, deposit: 4, decay: 0.92, diffusion: 0.7
  },
  network: {
    sensorAngle: 15, sensorDist: 15, rotSpeed: 55,
    moveSpeed: 2.0, deposit: 7, decay: 0.94, diffusion: 0.5
  },
  maze: {
    sensorAngle: 15, sensorDist: 10, rotSpeed: 70,
    moveSpeed: 0.6, deposit: 12, decay: 0.96, diffusion: 0.3
  }
};

class PhysarumSim {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance'
    });
    if (!this.gl) throw new Error('WebGL2 not supported');

    const gl = this.gl;

    // Check for float texture support
    const ext1 = gl.getExtension('EXT_color_buffer_float');
    const ext2 = gl.getExtension('OES_texture_float_linear');
    const ext3 = gl.getExtension('EXT_float_blend');
    if (!ext1) throw new Error('EXT_color_buffer_float not supported');
    // ext3 (EXT_float_blend) enables blending on float FBOs — widely available

    // Params
    this.params = { ...PRESETS.organic };
    this.agentCountIdx = 4; // 500K default
    this.trailSize = 2048;
    this.paletteIdx = 0; // 0=FunForrest, 1=Bioluminescence, 2=Ember, 3=Ocean, 4=Monochrome

    this.resize();
    this.initShaders();
    this.initGeometry();
    this.initAgents();
    this.initTrail();

    // FPS tracking
    this.frameTimes = [];
    this.lastTime = performance.now();

    // Interaction state
    this.mouseDown = false;
    this.shiftHeld = false;
    this.mousePos = [0, 0];
    this.setupInteraction();
    this.setupControls();

    // Start loop
    this.frame = 0;
    this.loop();
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio, 2);
    this.canvas.width = Math.floor(window.innerWidth * dpr);
    this.canvas.height = Math.floor(window.innerHeight * dpr);
    this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
  }

  // ─── Shader compilation ──────────────────────────────────

  compileShader(src, type) {
    const gl = this.gl;
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      console.error('Shader error:', gl.getShaderInfoLog(s));
      console.error(src);
      gl.deleteShader(s);
      return null;
    }
    return s;
  }

  createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this.compileShader(vsSrc, gl.VERTEX_SHADER);
    const fs = this.compileShader(fsSrc, gl.FRAGMENT_SHADER);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('Link error:', gl.getProgramInfoLog(prog));
      return null;
    }
    // Cache uniform locations
    prog.uniforms = {};
    const numUniforms = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < numUniforms; i++) {
      const info = gl.getActiveUniform(prog, i);
      prog.uniforms[info.name] = gl.getUniformLocation(prog, info.name);
    }
    return prog;
  }

  initShaders() {
    this.agentUpdateProg = this.createProgram(FULLSCREEN_VERT, AGENT_UPDATE_FRAG);
    this.depositProg = this.createProgram(DEPOSIT_VERT, DEPOSIT_FRAG);
    this.diffuseProg = this.createProgram(FULLSCREEN_VERT, DIFFUSE_FRAG);
    this.displayProg = this.createProgram(FULLSCREEN_VERT, DISPLAY_FRAG);
    this.foodProg = this.createProgram(FULLSCREEN_VERT, FOOD_FRAG);
  }

  // ─── Geometry ────────────────────────────────────────────

  initGeometry() {
    const gl = this.gl;

    // Fullscreen quad
    this.quadVAO = gl.createVertexArray();
    gl.bindVertexArray(this.quadVAO);
    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // Point VAO for deposit (no attributes needed — gl_VertexID only)
    this.pointVAO = gl.createVertexArray();
  }

  // ─── Agent state textures ───────────────────────────────

  createAgentTexture(data) {
    const gl = this.gl;
    const count = AGENT_COUNTS[this.agentCountIdx];
    const texW = Math.ceil(Math.sqrt(count));
    this.agentTexW = texW;
    this.agentTexH = texW;
    this.activeAgents = count;

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, texW, texW, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  generateAgentData() {
    const count = AGENT_COUNTS[this.agentCountIdx];
    const texW = Math.ceil(Math.sqrt(count));
    const totalTexels = texW * texW;
    const data = new Float32Array(totalTexels * 4);

    for (let i = 0; i < count; i++) {
      const base = i * 4;
      // Random position in circle around center
      const angle = Math.random() * Math.PI * 2;
      const r = Math.random() * 0.35 + 0.05;
      data[base + 0] = 0.5 + Math.cos(angle) * r; // x
      data[base + 1] = 0.5 + Math.sin(angle) * r; // y
      data[base + 2] = Math.random();               // heading [0,1]
      data[base + 3] = 0.0;                         // type
    }
    // Zero out unused texels
    for (let i = count; i < totalTexels; i++) {
      const base = i * 4;
      data[base + 0] = -1; // offscreen
      data[base + 1] = -1;
      data[base + 2] = 0;
      data[base + 3] = -1; // inactive marker
    }
    return data;
  }

  initAgents() {
    const gl = this.gl;
    const data = this.generateAgentData();
    this.agentTex = [
      this.createAgentTexture(data),
      this.createAgentTexture(null) // empty, same size
    ];
    this.agentFBO = this.agentTex.map(tex => {
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return fbo;
    });
    this.agentIdx = 0;
  }

  // ─── Trail map textures ─────────────────────────────────

  createTrailTexture() {
    const gl = this.gl;
    const size = this.trailSize;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, size, size, 0, gl.RED, gl.FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    return tex;
  }

  initTrail() {
    const gl = this.gl;
    this.trailTex = [this.createTrailTexture(), this.createTrailTexture()];
    this.trailFBO = this.trailTex.map(tex => {
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return fbo;
    });
    this.trailIdx = 0;
  }

  // ─── Render passes ──────────────────────────────────────

  drawQuad() {
    const gl = this.gl;
    gl.bindVertexArray(this.quadVAO);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  passAgentUpdate() {
    const gl = this.gl;
    const prog = this.agentUpdateProg;
    const src = this.agentIdx;
    const dst = 1 - src;
    const p = this.params;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.agentFBO[dst]);
    gl.viewport(0, 0, this.agentTexW, this.agentTexH);
    gl.useProgram(prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.agentTex[src]);
    gl.uniform1i(prog.uniforms.u_agents, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.trailTex[this.trailIdx]);
    gl.uniform1i(prog.uniforms.u_trail, 1);

    gl.uniform2f(prog.uniforms.u_trailSize, this.trailSize, this.trailSize);
    gl.uniform2f(prog.uniforms.u_agentTexSize, this.agentTexW, this.agentTexH);
    gl.uniform1f(prog.uniforms.u_sensorAngle, p.sensorAngle * Math.PI / 180);
    gl.uniform1f(prog.uniforms.u_sensorDist, p.sensorDist);
    gl.uniform1f(prog.uniforms.u_rotSpeed, p.rotSpeed * Math.PI / 180);
    gl.uniform1f(prog.uniforms.u_moveSpeed, p.moveSpeed);
    gl.uniform1f(prog.uniforms.u_random, Math.random() * 1000);

    this.drawQuad();
    this.agentIdx = dst;
  }

  passDeposit() {
    const gl = this.gl;
    const prog = this.depositProg;
    const trailDst = 1 - this.trailIdx;

    // Copy current trail to destination first (so we add on top)
    // Actually, we'll use additive blending onto current trail
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFBO[this.trailIdx]);
    gl.viewport(0, 0, this.trailSize, this.trailSize);

    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.agentTex[this.agentIdx]);
    gl.uniform1i(prog.uniforms.u_agents, 0);
    gl.uniform2f(prog.uniforms.u_agentTexSize, this.agentTexW, this.agentTexH);
    gl.uniform1f(prog.uniforms.u_depositAmt, this.params.deposit);

    // Additive blending
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    gl.bindVertexArray(this.pointVAO);
    gl.drawArrays(gl.POINTS, 0, this.activeAgents);

    gl.disable(gl.BLEND);
  }

  passDiffuse() {
    const gl = this.gl;
    const prog = this.diffuseProg;
    const src = this.trailIdx;
    const dst = 1 - src;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFBO[dst]);
    gl.viewport(0, 0, this.trailSize, this.trailSize);
    gl.useProgram(prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.trailTex[src]);
    gl.uniform1i(prog.uniforms.u_trail, 0);

    gl.uniform2f(prog.uniforms.u_texelSize, 1 / this.trailSize, 1 / this.trailSize);
    gl.uniform1f(prog.uniforms.u_decayRate, this.params.decay);
    gl.uniform1f(prog.uniforms.u_diffuseWeight, this.params.diffusion);

    this.drawQuad();
    this.trailIdx = dst;
  }

  passDisplay() {
    const gl = this.gl;
    const prog = this.displayProg;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.trailTex[this.trailIdx]);
    gl.uniform1i(prog.uniforms.u_trail, 0);
    gl.uniform1i(prog.uniforms.u_palette, this.paletteIdx);

    this.drawQuad();
  }

  exportPNG() {
    // Render one frame to get current state on the canvas
    this.passDisplay();
    const gl = this.gl;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const pixels = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

    // Flip vertically (WebGL reads bottom-up)
    const rowSize = w * 4;
    const tmp = new Uint8Array(rowSize);
    for (let y = 0; y < h / 2; y++) {
      const topOff = y * rowSize;
      const botOff = (h - 1 - y) * rowSize;
      tmp.set(pixels.subarray(topOff, topOff + rowSize));
      pixels.copyWithin(topOff, botOff, botOff + rowSize);
      pixels.set(tmp, botOff);
    }

    const c2d = document.createElement('canvas');
    c2d.width = w;
    c2d.height = h;
    const ctx = c2d.getContext('2d');
    const imgData = ctx.createImageData(w, h);
    imgData.data.set(pixels);
    ctx.putImageData(imgData, 0, 0);

    const link = document.createElement('a');
    link.download = 'physarum-' + Date.now() + '.png';
    link.href = c2d.toDataURL('image/png');
    link.click();
  }

  addFood(normX, normY) {
    const gl = this.gl;
    const prog = this.foodProg;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFBO[this.trailIdx]);
    gl.viewport(0, 0, this.trailSize, this.trailSize);
    gl.useProgram(prog);

    gl.uniform2f(prog.uniforms.u_center, normX, normY);
    gl.uniform1f(prog.uniforms.u_radius, 0.05);
    gl.uniform1f(prog.uniforms.u_amount, 80);
    gl.uniform2f(prog.uniforms.u_texelSize, 1 / this.trailSize, 1 / this.trailSize);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    this.drawQuad();
    gl.disable(gl.BLEND);
  }

  spawnAgents(normX, normY, count = 5000) {
    const gl = this.gl;
    // Read current agent data, add new agents in a cluster
    // For performance, we write directly to a small region of the texture
    const data = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const r = Math.random() * 0.03;
      data[i * 4 + 0] = normX + Math.cos(angle) * r;
      data[i * 4 + 1] = normY + Math.sin(angle) * r;
      data[i * 4 + 2] = Math.random(); // random heading
      data[i * 4 + 3] = 0;
    }

    // Overwrite a random block in the agent texture
    const blockW = Math.ceil(Math.sqrt(count));
    const maxStart = this.agentTexW - blockW;
    const startX = Math.floor(Math.random() * Math.max(1, maxStart));
    const startY = Math.floor(Math.random() * Math.max(1, maxStart));

    gl.bindTexture(gl.TEXTURE_2D, this.agentTex[this.agentIdx]);
    // Upload as rows
    for (let row = 0; row < blockW; row++) {
      const rowStart = row * blockW;
      const rowEnd = Math.min(rowStart + blockW, count);
      const rowLen = rowEnd - rowStart;
      if (rowLen <= 0) break;
      gl.texSubImage2D(
        gl.TEXTURE_2D, 0,
        startX, startY + row,
        rowLen, 1,
        gl.RGBA, gl.FLOAT,
        data.subarray(rowStart * 4, (rowStart + rowLen) * 4)
      );
    }
  }

  // ─── Simulation loop ────────────────────────────────────

  loop() {
    const now = performance.now();
    this.frameTimes.push(now);
    while (this.frameTimes.length > 0 && this.frameTimes[0] < now - 1000) {
      this.frameTimes.shift();
    }

    if (this.frame % 15 === 0) {
      document.getElementById('fps').textContent = this.frameTimes.length + ' fps';
    }

    // Handle continuous mouse interaction
    if (this.mouseDown) {
      const [mx, my] = this.mousePos;
      if (this.shiftHeld) {
        this.addFood(mx, my);
      } else {
        this.spawnAgents(mx, my, 2000);
      }
    }

    // Simulation passes (multiple steps per frame for faster network formation)
    const stepsPerFrame = 3;
    for (let i = 0; i < stepsPerFrame; i++) {
      this.passAgentUpdate();
      this.passDeposit();
      this.passDiffuse();
    }
    this.passDisplay();

    this.frame++;
    requestAnimationFrame(() => this.loop());
  }

  // ─── Interaction ────────────────────────────────────────

  setupInteraction() {
    const canvas = this.canvas;

    const getNormPos = (e) => {
      const rect = canvas.getBoundingClientRect();
      return [
        (e.clientX - rect.left) / rect.width,
        1 - (e.clientY - rect.top) / rect.height // flip Y
      ];
    };

    canvas.addEventListener('mousedown', (e) => {
      this.mouseDown = true;
      this.shiftHeld = e.shiftKey;
      this.mousePos = getNormPos(e);
    });

    canvas.addEventListener('mousemove', (e) => {
      if (this.mouseDown) {
        this.mousePos = getNormPos(e);
        this.shiftHeld = e.shiftKey;
      }
    });

    canvas.addEventListener('mouseup', () => { this.mouseDown = false; });
    canvas.addEventListener('mouseleave', () => { this.mouseDown = false; });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'h' || e.key === 'H') {
        document.getElementById('controls').classList.toggle('hidden');
      }
    });

    window.addEventListener('resize', () => {
      this.resize();
    });
  }

  // ─── Controls ───────────────────────────────────────────

  setupControls() {
    const sliders = {
      pSensorAngle: { key: 'sensorAngle', label: 'vSensorAngle', fmt: v => v + '°' },
      pSensorDist:  { key: 'sensorDist',  label: 'vSensorDist',  fmt: v => parseFloat(v).toFixed(1) },
      pRotSpeed:    { key: 'rotSpeed',     label: 'vRotSpeed',    fmt: v => v + '°' },
      pMoveSpeed:   { key: 'moveSpeed',    label: 'vMoveSpeed',   fmt: v => parseFloat(v).toFixed(1) },
      pDeposit:     { key: 'deposit',      label: 'vDeposit',     fmt: v => parseFloat(v).toFixed(1) },
      pDecay:       { key: 'decay',        label: 'vDecay',       fmt: v => parseFloat(v).toFixed(3) },
      pDiffusion:   { key: 'diffusion',    label: 'vDiffusion',   fmt: v => parseFloat(v).toFixed(2) },
    };

    for (const [id, cfg] of Object.entries(sliders)) {
      const el = document.getElementById(id);
      if (!el) continue;
      el.addEventListener('input', () => {
        this.params[cfg.key] = parseFloat(el.value);
        document.getElementById(cfg.label).textContent = cfg.fmt(el.value);
      });
    }

    // Agent count slider
    const agentSlider = document.getElementById('pAgents');
    agentSlider.addEventListener('change', () => {
      this.agentCountIdx = parseInt(agentSlider.value);
      document.getElementById('vAgents').textContent = AGENT_LABELS[this.agentCountIdx];
      document.getElementById('agentCount').textContent =
        AGENT_LABELS[this.agentCountIdx] + ' agents';
      this.resetAgents();
    });

    // Presets
    document.querySelectorAll('#presets button').forEach(btn => {
      btn.addEventListener('click', () => {
        const preset = btn.dataset.preset;
        if (!PRESETS[preset]) return;
        this.applyPreset(preset);
        document.querySelectorAll('#presets button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // Palettes
    document.querySelectorAll('#palettes button').forEach(btn => {
      btn.addEventListener('click', () => {
        this.paletteIdx = parseInt(btn.dataset.palette);
        document.querySelectorAll('#palettes button').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // Export
    const exportBtn = document.getElementById('exportBtn');
    if (exportBtn) {
      exportBtn.addEventListener('click', () => this.exportPNG());
    }

    // Initialize display
    this.syncControls();
    document.getElementById('agentCount').textContent =
      AGENT_LABELS[this.agentCountIdx] + ' agents';

    // Fade hint after 5s
    setTimeout(() => {
      const hint = document.getElementById('hint');
      if (hint) hint.style.opacity = '0';
    }, 5000);
  }

  applyPreset(name) {
    this.params = { ...PRESETS[name] };
    this.syncControls();
    // Reset trail for dramatic preset change
    this.resetTrail();
    this.resetAgents();
  }

  syncControls() {
    const p = this.params;
    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.value = val;
    };
    set('pSensorAngle', p.sensorAngle);
    set('pSensorDist', p.sensorDist);
    set('pRotSpeed', p.rotSpeed);
    set('pMoveSpeed', p.moveSpeed);
    set('pDeposit', p.deposit);
    set('pDecay', p.decay);
    set('pDiffusion', p.diffusion);

    document.getElementById('vSensorAngle').textContent = p.sensorAngle + '°';
    document.getElementById('vSensorDist').textContent = p.sensorDist.toFixed(1);
    document.getElementById('vRotSpeed').textContent = p.rotSpeed + '°';
    document.getElementById('vMoveSpeed').textContent = p.moveSpeed.toFixed(1);
    document.getElementById('vDeposit').textContent = p.deposit.toFixed(1);
    document.getElementById('vDecay').textContent = p.decay.toFixed(3);
    document.getElementById('vDiffusion').textContent = p.diffusion.toFixed(2);
  }

  resetAgents() {
    const gl = this.gl;
    // Delete old textures and FBOs
    this.agentTex.forEach(t => gl.deleteTexture(t));
    this.agentFBO.forEach(f => gl.deleteFramebuffer(f));
    this.initAgents();
  }

  resetTrail() {
    const gl = this.gl;
    const size = this.trailSize;
    // Clear both trail textures
    for (let i = 0; i < 2; i++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.trailFBO[i]);
      gl.viewport(0, 0, size, size);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
  }
}

// ─── Init ──────────────────────────────────────────────────────

window.addEventListener('DOMContentLoaded', () => {
  try {
    const canvas = document.getElementById('canvas');
    window.sim = new PhysarumSim(canvas);
  } catch (e) {
    document.body.innerHTML = `<div style="color:#DDC165;padding:40px;font-family:monospace">
      <h2>WebGL2 Error</h2><p>${e.message}</p>
      <p>This simulation requires WebGL2 with float texture support.</p>
    </div>`;
  }
});
