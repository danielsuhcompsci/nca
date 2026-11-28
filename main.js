// Minimal WebGPU Self-Healing Neural Cellular Automata (100x100)

const RESET_WGSL = /* wgsl */ `
struct Params {
  step: u32,
  grid_size: u32,
  seed_x: u32,
  seed_y: u32,
};

@group(0) @binding(0) var<storage, read_write> state_out: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = params.grid_size;
  if (gid.x >= g || gid.y >= g) { return; }
  let base = (gid.y * g + gid.x) * 4u;
  if (gid.x == params.seed_x && gid.y == params.seed_y) {
    state_out[base + 0u] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    state_out[base + 1u] = vec4<f32>(1.0);
    state_out[base + 2u] = vec4<f32>(1.0);
    state_out[base + 3u] = vec4<f32>(1.0);
  } else {
    state_out[base + 0u] = vec4<f32>(0.0);
    state_out[base + 1u] = vec4<f32>(0.0);
    state_out[base + 2u] = vec4<f32>(0.0);
    state_out[base + 3u] = vec4<f32>(0.0);
  }
}
`;

const UPDATE_WGSL = /* wgsl */ `
struct Params {
  step: u32,
  grid_size: u32,
  seed_x: u32,
  seed_y: u32,
};

@group(0) @binding(0) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> state_out: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w1: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;

fn pcg_hash(v_in: u32) -> u32 {
  let state = v_in * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn read_cell(ix: i32, iy: i32, c4: u32) -> vec4<f32> {
  let g = i32(params.grid_size);
  if (ix < 0 || ix >= g || iy < 0 || iy >= g) {
    return vec4<f32>(0.0);
  }
  return state_in[(u32(iy) * params.grid_size + u32(ix)) * 4u + c4];
}

fn is_alive(ix: i32, iy: i32) -> bool {
  let g = i32(params.grid_size);
  var max_a = -1e9;
  for (var dy = -1; dy <= 1; dy++) {
    let ny = iy + dy;
    if (ny < 0 || ny >= g) { continue; }
    for (var dx = -1; dx <= 1; dx++) {
      let nx = ix + dx;
      if (nx < 0 || nx >= g) { continue; }
      let idx = (u32(ny) * params.grid_size + u32(nx)) * 4u;
      max_a = max(max_a, state_in[idx].w);
    }
  }
  return max_a > 0.1;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = params.grid_size;
  if (gid.x >= g || gid.y >= g) { return; }

  let ix = i32(gid.x);
  let iy = i32(gid.y);
  let base = (gid.y * g + gid.x) * 4u;

  if (!is_alive(ix, iy)) {
    state_out[base + 0u] = vec4<f32>(0.0);
    state_out[base + 1u] = vec4<f32>(0.0);
    state_out[base + 2u] = vec4<f32>(0.0);
    state_out[base + 3u] = vec4<f32>(0.0);
    return;
  }

  let h_rng = pcg_hash(pcg_hash(gid.x | (gid.y << 16u)) ^ (params.step * 2654435761u));
  if ((h_rng & 1u) != 0u) {
    state_out[base + 0u] = state_in[base + 0u];
    state_out[base + 1u] = state_in[base + 1u];
    state_out[base + 2u] = state_in[base + 2u];
    state_out[base + 3u] = state_in[base + 3u];
    return;
  }

  var perc: array<vec4<f32>, 16>;
  for (var c4 = 0u; c4 < 4u; c4++) {
    let nw = read_cell(ix - 1, iy - 1, c4);
    let n  = read_cell(ix,     iy - 1, c4);
    let ne = read_cell(ix + 1, iy - 1, c4);
    let w  = read_cell(ix - 1, iy,     c4);
    let c  = read_cell(ix,     iy,     c4);
    let e  = read_cell(ix + 1, iy,     c4);
    let sw = read_cell(ix - 1, iy + 1, c4);
    let s  = read_cell(ix,     iy + 1, c4);
    let se = read_cell(ix + 1, iy + 1, c4);

    let sx = (-nw + ne - 2.0 * w + 2.0 * e - sw + se) * 0.125;
    let sy = (-nw - 2.0 * n - ne + sw + 2.0 * s + se) * 0.125;
    let lp = (nw + 2.0 * n + ne + 2.0 * w - 12.0 * c + 2.0 * e + sw + 2.0 * s + se) * 0.0625;

    perc[c4]       = c;
    perc[4u + c4]  = sx;
    perc[8u + c4]  = sy;
    perc[12u + c4] = lp;
  }

  var hid: array<f32, 128>;
  for (var h = 0u; h < 128u; h++) {
    var acc = b1[h];
    let row = h * 16u;
    for (var k = 0u; k < 16u; k++) {
      acc += dot(w1[row + k], perc[k]);
    }
    hid[h] = max(acc, 0.0);
  }

  var dx: array<f32, 16>;
  for (var o = 0u; o < 16u; o++) {
    var acc = 0.0;
    let row = o * 128u;
    for (var h = 0u; h < 128u; h++) {
      acc += w2[row + h] * hid[h];
    }
    dx[o] = acc;
  }

  state_out[base + 0u] = state_in[base + 0u] + vec4<f32>(dx[0],  dx[1],  dx[2],  dx[3]);
  state_out[base + 1u] = state_in[base + 1u] + vec4<f32>(dx[4],  dx[5],  dx[6],  dx[7]);
  state_out[base + 2u] = state_in[base + 2u] + vec4<f32>(dx[8],  dx[9],  dx[10], dx[11]);
  state_out[base + 3u] = state_in[base + 3u] + vec4<f32>(dx[12], dx[13], dx[14], dx[15]);
}
`;

const POST_ALIVE_WGSL = /* wgsl */ `
struct Params {
  step: u32,
  grid_size: u32,
  seed_x: u32,
  seed_y: u32,
};

@group(0) @binding(0) var<storage, read> state_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> state_out: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> alive_count: atomic<u32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = params.grid_size;
  if (gid.x >= g || gid.y >= g) { return; }

  let ix = i32(gid.x);
  let iy = i32(gid.y);
  let gi = i32(g);
  var max_a = -1e9;
  for (var dy = -1; dy <= 1; dy++) {
    let ny = iy + dy;
    if (ny < 0 || ny >= gi) { continue; }
    for (var dx = -1; dx <= 1; dx++) {
      let nx = ix + dx;
      if (nx < 0 || nx >= gi) { continue; }
      let idx = (u32(ny) * g + u32(nx)) * 4u;
      max_a = max(max_a, state_in[idx].w);
    }
  }

  let base = (gid.y * g + gid.x) * 4u;
  if (max_a > 0.1) {
    let c0 = state_in[base + 0u];
    state_out[base + 0u] = c0;
    state_out[base + 1u] = state_in[base + 1u];
    state_out[base + 2u] = state_in[base + 2u];
    state_out[base + 3u] = state_in[base + 3u];
    if (c0.w > 0.1) {
      atomicAdd(&alive_count, 1u);
    }
  } else {
    state_out[base + 0u] = vec4<f32>(0.0);
    state_out[base + 1u] = vec4<f32>(0.0);
    state_out[base + 2u] = vec4<f32>(0.0);
    state_out[base + 3u] = vec4<f32>(0.0);
  }
}
`;

const RESEED_IF_EMPTY_WGSL = /* wgsl */ `
struct Params {
  step: u32,
  grid_size: u32,
  seed_x: u32,
  seed_y: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> alive_count: u32;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(1)
fn main() {
  if (alive_count == 0u) {
    let base = (params.seed_y * params.grid_size + params.seed_x) * 4u;
    state[base + 0u] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    state[base + 1u] = vec4<f32>(1.0);
    state[base + 2u] = vec4<f32>(1.0);
    state[base + 3u] = vec4<f32>(1.0);
  }
}
`;

const SLICE_WGSL = /* wgsl */ `
struct SliceParams {
  x0: f32,
  y0: f32,
  x1: f32,
  y1: f32,
  radius: f32,
  grid_size: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> sp: SliceParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = u32(sp.grid_size);
  if (gid.x >= g || gid.y >= g) { return; }

  let p = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
  let a = vec2<f32>(sp.x0, sp.y0);
  let b = vec2<f32>(sp.x1, sp.y1);
  let ab = b - a;
  let len2 = dot(ab, ab);
  var t = 0.0;
  if (len2 > 1e-6) {
    t = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
  }
  let d = p - (a + t * ab);
  if (dot(d, d) <= sp.radius * sp.radius) {
    let base = (gid.y * g + gid.x) * 4u;
    state[base + 0u] = vec4<f32>(0.0);
    state[base + 1u] = vec4<f32>(0.0);
    state[base + 2u] = vec4<f32>(0.0);
    state[base + 3u] = vec4<f32>(0.0);
  }
}
`;

const RENDER_WGSL = /* wgsl */ `
struct Params {
  step: u32,
  grid_size: u32,
  seed_x: u32,
  seed_y: u32,
};

@group(0) @binding(0) var<storage, read> state: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: Params;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let g = params.grid_size;
  let gx = min(u32(in.uv.x * f32(g)), g - 1u);
  let gy = min(u32(in.uv.y * f32(g)), g - 1u);
  let rgba = state[(gy * g + gx) * 4u];

  let rgb = clamp(rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
  let a = clamp(rgba.a, 0.0, 1.0);
  let bg = vec3<f32>(0.08, 0.08, 0.09);
  let color = clamp(rgb + bg * (1.0 - a), vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(color, 1.0);
}
`;

function showError(msg) {
  const canvas = document.getElementById("grid");
  const resetBtn = document.getElementById("reset");
  const err = document.getElementById("err");
  canvas.style.display = "none";
  if (resetBtn) resetBtn.style.display = "none";
  err.style.display = "block";
  err.textContent = msg;
}

async function init() {
  if (!navigator.gpu) {
    showError("WebGPU is not supported in this browser.");
    return;
  }

  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })) ||
    (await navigator.gpu.requestAdapter());
  if (!adapter) {
    showError("No WebGPU adapter available.");
    return;
  }
  const device = await adapter.requestDevice();

  const canvas = document.getElementById("grid");
  const ctx = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.configure({ device, format, alphaMode: "opaque" });
  }
  resize();
  window.addEventListener("resize", resize);

  // Resolve active weights file (immutable versioned .bin under ./weights/)
  const qsWeights = new URLSearchParams(window.location.search).get("w");
  let weightsUrl = "./weights.bin";
  if (qsWeights && /^[a-zA-Z0-9._-]+$/.test(qsWeights)) {
    weightsUrl = `./weights/${qsWeights}`;
  } else {
    const activeResp = await fetch("./weights/active.json", { cache: "no-store" });
    if (activeResp.ok) {
      const active = await activeResp.json();
      if (active && active.file) weightsUrl = `./weights/${active.file}`;
    }
  }

  const resp = await fetch(weightsUrl, { cache: "no-store" });
  if (!resp.ok) {
    showError(`Failed to load ${weightsUrl} (${resp.status})`);
    return;
  }
  const raw = await resp.arrayBuffer();
  const header = new Uint32Array(raw, 0, 4);
  const gridSize = header[0];
  const channels = header[1];
  const hiddenDim = header[2];
  const seedX = header[3] & 0xffff;
  const seedY = header[3] >>> 16;

  const w1Count = hiddenDim * channels * 4;
  const b1Count = hiddenDim;
  const w2Count = channels * hiddenDim;

  const w1Data = new Float32Array(raw, 16, w1Count);
  const b1Data = new Float32Array(raw, 16 + w1Count * 4, b1Count);
  const w2Data = new Float32Array(raw, 16 + (w1Count + b1Count) * 4, w2Count);

  const makeStorage = (data, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
    const buf = device.createBuffer({ size: data.byteLength, usage });
    device.queue.writeBuffer(buf, 0, data);
    return buf;
  };

  const w1Buf = makeStorage(w1Data);
  const b1Buf = makeStorage(b1Data);
  const w2Buf = makeStorage(w2Data);

  const stateBytes = gridSize * gridSize * channels * 4;
  const stateA = device.createBuffer({ size: stateBytes, usage: GPUBufferUsage.STORAGE });
  const stateB = device.createBuffer({ size: stateBytes, usage: GPUBufferUsage.STORAGE });
  const aliveBuf = device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  const paramsBuf = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const sliceBuf = device.createBuffer({
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const resetPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: RESET_WGSL }), entryPoint: "main" },
  });
  const updatePipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: UPDATE_WGSL }), entryPoint: "main" },
  });
  const postPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: POST_ALIVE_WGSL }), entryPoint: "main" },
  });
  const reseedPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: RESEED_IF_EMPTY_WGSL }), entryPoint: "main" },
  });
  const slicePipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code: SLICE_WGSL }), entryPoint: "main" },
  });
  const renderMod = device.createShaderModule({ code: RENDER_WGSL });
  const renderPipe = device.createRenderPipeline({
    layout: "auto",
    vertex: { module: renderMod, entryPoint: "vs_main" },
    fragment: { module: renderMod, entryPoint: "fs_main", targets: [{ format }] },
    primitive: { topology: "triangle-list" },
  });

  const resetBG = device.createBindGroup({
    layout: resetPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateA } },
      { binding: 1, resource: { buffer: paramsBuf } },
    ],
  });
  const updateBG = device.createBindGroup({
    layout: updatePipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateA } },
      { binding: 1, resource: { buffer: stateB } },
      { binding: 2, resource: { buffer: w1Buf } },
      { binding: 3, resource: { buffer: b1Buf } },
      { binding: 4, resource: { buffer: w2Buf } },
      { binding: 5, resource: { buffer: paramsBuf } },
    ],
  });
  const postBG = device.createBindGroup({
    layout: postPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateB } },
      { binding: 1, resource: { buffer: stateA } },
      { binding: 2, resource: { buffer: paramsBuf } },
      { binding: 3, resource: { buffer: aliveBuf } },
    ],
  });
  const reseedBG = device.createBindGroup({
    layout: reseedPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateA } },
      { binding: 1, resource: { buffer: aliveBuf } },
      { binding: 2, resource: { buffer: paramsBuf } },
    ],
  });
  const sliceBG = device.createBindGroup({
    layout: slicePipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateA } },
      { binding: 1, resource: { buffer: sliceBuf } },
    ],
  });
  const renderBG = device.createBindGroup({
    layout: renderPipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: stateA } },
      { binding: 1, resource: { buffer: paramsBuf } },
    ],
  });

  const wg = Math.ceil(gridSize / 8);
  let stepCount = 0;

  function writeParams() {
    device.queue.writeBuffer(paramsBuf, 0, new Uint32Array([stepCount, gridSize, seedX, seedY]));
  }

  function resetSeed() {
    stepCount = 0;
    writeParams();
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(resetPipe);
    pass.setBindGroup(0, resetBG);
    pass.dispatchWorkgroups(wg, wg);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  function applySlice(x0, y0, x1, y1, radius = gridSize * 0.055) {
    device.queue.writeBuffer(
      sliceBuf,
      0,
      new Float32Array([x0, y0, x1, y1, radius, gridSize, 0, 0])
    );
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(slicePipe);
    pass.setBindGroup(0, sliceBG);
    pass.dispatchWorkgroups(wg, wg);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  // Pointer slicing interaction
  let slicing = false;
  let lastPt = null;
  let lastSliceEnd = 0;

  function toGrid(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * gridSize,
      y: ((e.clientY - rect.top) / rect.height) * gridSize,
    };
  }

  canvas.addEventListener("pointerdown", (e) => {
    slicing = true;
    canvas.setPointerCapture(e.pointerId);
    lastPt = toGrid(e);
    applySlice(lastPt.x, lastPt.y, lastPt.x, lastPt.y);
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!slicing || !lastPt) return;
    const pt = toGrid(e);
    applySlice(lastPt.x, lastPt.y, pt.x, pt.y);
    lastPt = pt;
  });

  const endSlice = () => {
    if (slicing) lastSliceEnd = performance.now();
    slicing = false;
    lastPt = null;
  };
  canvas.addEventListener("pointerup", endSlice);
  canvas.addEventListener("pointercancel", endSlice);

  window.addEventListener("keydown", (e) => {
    if (e.key === "r" || e.key === "R") resetSeed();
  });

  const resetBtn = document.getElementById("reset");
  if (resetBtn) {
    resetBtn.addEventListener("click", resetSeed);
  }

  resetSeed();

  // Fixed-rate simulation loop (60 NCA steps / sec)
  const STEP_MS = 1000 / 60;
  let lastTime = performance.now();
  let accum = 0;

  function frame(now) {
    accum = Math.min(accum + (now - lastTime), STEP_MS * 4);
    lastTime = now;

    const allowReseed = !slicing && now - lastSliceEnd > 300;

    while (accum >= STEP_MS) {
      stepCount++;
      writeParams();
      const enc = device.createCommandEncoder();
      enc.clearBuffer(aliveBuf);

      const p1 = enc.beginComputePass();
      p1.setPipeline(updatePipe);
      p1.setBindGroup(0, updateBG);
      p1.dispatchWorkgroups(wg, wg);
      p1.end();

      const p2 = enc.beginComputePass();
      p2.setPipeline(postPipe);
      p2.setBindGroup(0, postBG);
      p2.dispatchWorkgroups(wg, wg);
      p2.end();

      if (allowReseed) {
        const p3 = enc.beginComputePass();
        p3.setPipeline(reseedPipe);
        p3.setBindGroup(0, reseedBG);
        p3.dispatchWorkgroups(1);
        p3.end();
      }

      device.queue.submit([enc.finish()]);
      accum -= STEP_MS;
    }

    const enc = device.createCommandEncoder();
    const rpass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: ctx.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.08, g: 0.08, b: 0.09, a: 1.0 },
        },
      ],
    });
    rpass.setPipeline(renderPipe);
    rpass.setBindGroup(0, renderBG);
    rpass.draw(3);
    rpass.end();
    device.queue.submit([enc.finish()]);

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

init().catch((err) => showError(String(err)));
