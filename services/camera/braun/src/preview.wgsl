// Vulkan compute preview ISP for braun: reads raw 10-bit Bayer frames
// (Qualcomm packed MIPI RAW10 or MediaTek unpacked 16-bit LE S*14 >> 4),
// applies lens shading, white balance, digital gain lift, clipped-light
// highlight rolloff, CCM + look, filmic tone LUT, rotation/mirror, and
// gathers AE/AWB statistics in a single pass.

struct Params {
    // [width, height, out_width, out_height]
    dims0: vec4<u32>,
    // [stride, first_x, first_y, step]
    dims1: vec4<u32>,
    // [cells_x, cells_y, rotation, flags]
    // flags: bit 0 = mirror, bit 1 = is_mtk, bit 2 = has_shading, bit 3 = cleanup, bit 4 = monochrome
    dims2: vec4<u32>,
    // Bayer cell offsets for [R, G1, G2, B]
    cell_dx: vec4<u32>,
    cell_dy: vec4<u32>,
    // [black, scale, clip, knee]
    levels: vec4<f32>,
    // [wb_r, wb_g, wb_b, digital]
    wb_dig: vec4<f32>,
    // 3x3 colour correction matrix (rows), ccm0.w = noise strength
    ccm0: vec4<f32>,
    ccm1: vec4<f32>,
    ccm2: vec4<f32>,
    // 17x13 = 221 lens shading nodes [r, g, b, 0]
    shading: array<vec4<f32>, 221>,
}

@group(0) @binding(0) var<storage, read> raw_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_bgra: array<u32>;
// stats layout (1028 u32s):
//   [0..256]: 256-bin highlight histogram
//   [256..1024]: 16x12 zones, 4 u32s each: [r_q16, g_q16, b_q16, count]
//   [1024]: total luminance scaled by 512
@group(0) @binding(2) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> tone_lut: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

// 16x16 transpose tile (+1 padding column avoids bank conflicts).
var<workgroup> tile: array<u32, 272>;

const ZONES_X: u32 = 16u;
const ZONES_Y: u32 = 12u;
const SHADING_COLS: u32 = 17u;
const SHADING_ROWS: u32 = 13u;
const CLIP_RAMP: f32 = 120.0;
const NEUTRAL_FROM: f32 = 0.2;
const NEUTRAL_TO: f32 = 0.4;
const TONE_RANGE: f32 = 4.0;
const TONE_BIT_BASE: u32 = 0x39000000u;
const TONE_BIT_SHIFT: u32 = 16u;

fn read_byte(off: u32) -> u32 {
    return (raw_words[off >> 2u] >> ((off & 3u) * 8u)) & 0xffu;
}

fn read_sample_qcom(row_off: u32, x: u32) -> f32 {
    let group = row_off + (x >> 2u) * 5u;
    let sub = x & 3u;
    let hi = read_byte(group + sub);
    let lo = (read_byte(group + 4u) >> (sub * 2u)) & 3u;
    return f32((hi << 2u) | lo);
}

fn pick4(p00: f32, p10: f32, p01: f32, p11: f32, dx: u32, dy: u32) -> f32 {
    let top = select(p00, p10, dx != 0u);
    let bot = select(p01, p11, dx != 0u);
    return select(top, bot, dy != 0u);
}

fn shading_at(cell_x: u32, cell_y: u32, cells_x: u32, cells_y: u32) -> vec3<f32> {
    let u = (f32(cell_x) + 0.5) / f32(cells_x) * f32(SHADING_COLS - 1u);
    let v = (f32(cell_y) + 0.5) / f32(cells_y) * f32(SHADING_ROWS - 1u);
    let lx = min(u32(u), SHADING_COLS - 2u);
    let ty = min(u32(v), SHADING_ROWS - 2u);
    let fx = u - f32(lx);
    let fy = v - f32(ty);
    let i00 = ty * SHADING_COLS + lx;
    let i10 = i00 + 1u;
    let i01 = i00 + SHADING_COLS;
    let i11 = i01 + 1u;
    let top = mix(params.shading[i00].xyz, params.shading[i10].xyz, fx);
    let bot = mix(params.shading[i01].xyz, params.shading[i11].xyz, fx);
    return mix(top, bot, fy);
}

fn lift_rgb(v: vec3<f32>, digital: f32) -> vec3<f32> {
    return v * digital / (vec3<f32>(1.0) + (digital - 1.0) * max(v, vec3<f32>(0.0)));
}

fn tone_lookup(v: f32) -> u32 {
    if !(v > 0.0) {
        return tone_lut[0u];
    }
    let bits = bitcast<u32>(min(v, TONE_RANGE));
    if bits <= TONE_BIT_BASE {
        return tone_lut[0u];
    }
    let idx = min((bits - TONE_BIT_BASE) >> TONE_BIT_SHIFT, 1920u);
    return tone_lut[idx];
}

// Dispatched in input (x, y) 16x16 tiles so raw reads are always coalesced
// along sensor rows; 90/270-degree rotations transpose through shared memory
// so output BGRA writes are also contiguous cache lines.
@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let width = params.dims0.x;
    let height = params.dims0.y;
    let out_width = params.dims0.z;
    let rotation = params.dims2.z;
    let flags = params.dims2.w;
    let offset = select(0u, width * height, (flags & 8u) != 0u);
    let mirror = (flags & 1u) != 0u;
    let is_mtk = (flags & 2u) != 0u;
    let has_shading = (flags & 4u) != 0u;

    let x = wid.x * 16u + lid.x;
    let y = wid.y * 16u + lid.y;
    var pixel: u32 = 0xff000000u;

    if x < width && y < height {
        let stride = params.dims1.x;
        let first_x = params.dims1.y;
        let first_y = params.dims1.z;
        let step = params.dims1.w;
        let cells_x = params.dims2.x;
        let cells_y = params.dims2.y;

        let cell_x = first_x + x * step;
        let cell_y = first_y + y * step;
        let left = cell_x * 2u;
        let top = cell_y * 2u;
        let row0 = top * stride;
        let row1 = (top + 1u) * stride;

        var r0: f32;
        var g1: f32;
        var g2: f32;
        var b0: f32;
        if is_mtk {
            // Average matching Bayer sites before the black clamp and tone curve.
            // A partial block at the crop edge is already excluded by floor(seen / step).
            let side = min(step, 3u);
            var sum = vec4<u32>(0u);
            for (var dy = 0u; dy < side; dy++) {
                let base = ((top + 2u * dy) * stride + left * 2u) >> 2u;
                for (var dx = 0u; dx < side; dx++) {
                    let a = raw_words[base + dx];
                    let b = raw_words[base + dx + (stride >> 2u)];
                    let codes = vec4<u32>((a & 0xffffu) >> 4u, a >> 20u,
                                          (b & 0xffffu) >> 4u, b >> 20u);
                    sum += min(codes, vec4<u32>(1023u));
                }
            }
            let mean = vec4<f32>(sum) / f32(side * side);
            let p00 = mean.x;
            let p10 = mean.y;
            let p01 = mean.z;
            let p11 = mean.w;
            r0 = pick4(p00, p10, p01, p11, params.cell_dx.x, params.cell_dy.x);
            g1 = pick4(p00, p10, p01, p11, params.cell_dx.y, params.cell_dy.y);
            g2 = pick4(p00, p10, p01, p11, params.cell_dx.z, params.cell_dy.z);
            b0 = pick4(p00, p10, p01, p11, params.cell_dx.w, params.cell_dy.w);
        } else {
            let r_row = select(row0, row1, params.cell_dy.x != 0u);
            let g1_row = select(row0, row1, params.cell_dy.y != 0u);
            let g2_row = select(row0, row1, params.cell_dy.z != 0u);
            let b_row = select(row0, row1, params.cell_dy.w != 0u);
            r0 = read_sample_qcom(r_row, left + params.cell_dx.x);
            g1 = read_sample_qcom(g1_row, left + params.cell_dx.y);
            g2 = read_sample_qcom(g2_row, left + params.cell_dx.z);
            b0 = read_sample_qcom(b_row, left + params.cell_dx.w);
        }
        if (flags & 16u) != 0u {
            let y0 = round((r0 + g1 + g2 + b0) * 0.25);
            r0 = y0;
            g1 = y0;
            g2 = y0;
            b0 = y0;
        }
        let brightest = max(max(r0, g1), max(g2, b0));

        let black = params.levels.x;
        let scale = params.levels.y;
        let clip = params.levels.z;
        let knee = params.levels.w;

        var shade = vec3<f32>(1.0);
        if has_shading {
            shade = shading_at(cell_x, cell_y, cells_x, cells_y);
        }

        let r = max(r0 - black, 0.0) * scale * shade.x;
        let g = max((g1 + g2) * 0.5 - black, 0.0) * scale * shade.y;
        let b = max(b0 - black, 0.0) * scale * shade.z;

        let wb = params.wb_dig.xyz;
        let digital = params.wb_dig.w;
        var rgb = lift_rgb(vec3<f32>(r, g, b) * wb, digital);

        // Sample AE/AWB statistics on a 4x4 grid (~15k-32k cells per frame).
        if ((x & 3u) == 0u) && ((y & 3u) == 0u) {
            let luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
            atomicAdd(&stats[1024u], u32(clamp(luma, 0.0, TONE_RANGE) * 512.0 + 0.5));
            let hbin = min(u32(max(brightest - black, 0.0) * scale * 255.0), 255u);
            atomicAdd(&stats[hbin], 1u);
            if brightest < clip {
                let zx = x * ZONES_X / width;
                let zy = y * ZONES_Y / height;
                let base = 256u + (zy * ZONES_X + zx) * 4u;
                atomicAdd(&stats[base + 0u], u32(r * 65536.0 + 0.5));
                atomicAdd(&stats[base + 1u], u32(g * 65536.0 + 0.5));
                atomicAdd(&stats[base + 2u], u32(b * 65536.0 + 0.5));
                atomicAdd(&stats[base + 3u], 1u);
            }
        }

        if brightest > knee {
            let clipping = clamp((brightest - knee) / CLIP_RAMP, 0.0, 1.0);
            let cr = r0 >= knee;
            let cg = g1 >= knee || g2 >= knee;
            let cb = b0 >= knee;
            var held = 0.0;
            if !cr { held = max(held, rgb.x); }
            if !cg { held = max(held, rgb.y); }
            if !cb { held = max(held, rgb.z); }
            if cr { rgb.x = max(rgb.x, held); }
            if cg { rgb.y = max(rgb.y, held); }
            if cb { rgb.z = max(rgb.z, held); }
            let strongest = max(max(rgb.x, rgb.y), rgb.z);
            let weakest = min(min(rgb.x, rgb.y), rgb.z);
            let grey = clamp((weakest / max(strongest, 1e-6) - NEUTRAL_FROM) / (NEUTRAL_TO - NEUTRAL_FROM), 0.0, 1.0);
            let white = clipping * grey * grey * (3.0 - 2.0 * grey);
            rgb = rgb + (vec3<f32>(TONE_RANGE) - rgb) * white;
        }

        let cr_out = dot(params.ccm0.xyz, rgb);
        let cg_out = dot(params.ccm1.xyz, rgb);
        let cb_out = dot(params.ccm2.xyz, rgb);
        let red = tone_lookup(cr_out);
        let green = tone_lookup(cg_out);
        let blue = tone_lookup(cb_out);

        pixel = (0xffu << 24u) | (red << 16u) | (green << 8u) | blue;
    }

    if rotation == 90u || rotation == 270u {
        tile[lid.y * 17u + lid.x] = pixel;
        workgroupBarrier();
        let tx = wid.x * 16u + lid.y;
        let ty = wid.y * 16u + lid.x;
        if tx < width && ty < height {
            var ox = select(ty, height - 1u - ty, rotation == 90u);
            let oy = select(width - 1u - tx, tx, rotation == 90u);
            if mirror {
                ox = out_width - 1u - ox;
            }
            out_bgra[offset + oy * out_width + ox] = tile[lid.x * 17u + lid.y];
        }
    } else if x < width && y < height {
        var ox = select(x, width - 1u - x, rotation == 180u);
        let oy = select(y, height - 1u - y, rotation == 180u);
        if mirror {
            ox = out_width - 1u - ox;
        }
        out_bgra[offset + oy * out_width + ox] = pixel;
    }
}

// Same symmetric transform as finish::filter. Work in display codes and
// keep the source plane immutable, including across workgroup boundaries.
fn channels(i: u32) -> vec3<f32> {
    let c = unpack4x8unorm(out_bgra[i]).xyz * 255.0;
    return vec3<f32>(round(dot(c, vec3<f32>(0.25, 0.5, 0.25))),
                     c.x - c.z, 2.0 * c.y - c.x - c.z);
}

@compute @workgroup_size(16, 16, 1)
fn cleanup(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = params.dims0.z;
    let h = params.dims0.w;
    if id.x >= w || id.y >= h { return; }
    let dst = id.y * w + id.x;
    let src = dst + w * h;
    let pixel = out_bgra[src];
    if id.x < 2u || id.y < 2u || id.x + 2u >= w || id.y + 2u >= h {
        out_bgra[dst] = pixel;
        return;
    }
    let limit = 6.0 + floor(params.ccm0.w * 18.0);
    let centre = channels(src);
    var sum = vec3<f32>(0.0);
    var weight = 2.0;
    var fringe = vec2<f32>(0.0);
    var edge = false;
    for (var axis = 0u; axis < 2u; axis++) {
        let d = select(1u, w, axis == 1u);
        let a = channels(src - 2u*d);
        let b = channels(src + 2u*d);
        let diff = abs(a - b);
        if diff.x > 44.0 && diff.y + diff.z < 32.0 {
            fringe = 0.5 * (a.yz + b.yz) - centre.yz;
            edge = true;
        }
        for (var side = 0u; side < 2u; side++) {
            let delta = channels(select(src - d, src + d, side == 1u)) - centre;
            let ad = abs(delta);
            let accept = ad.x <= 2.0 * limit + 12.0 && ad.y + ad.z < 96.0;
            sum += select(vec3<f32>(0.0), delta, vec3<bool>(ad.x <= limit, accept, accept));
            weight += select(0.0, 1.0, accept);
        }
    }
    let uv = select(sum.yz / weight, fringe, edge) * vec2<f32>(0.5, 0.25);
    let delta = vec3<f32>(uv.x - uv.y, uv.y, -uv.x - uv.y) + vec3<f32>(sum.x / 6.0);
    out_bgra[dst] = pack4x8unorm(unpack4x8unorm(pixel) + vec4<f32>(delta / 255.0, 0.0));
}
