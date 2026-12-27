//! Optional edge-aware cleanup after rendering. Work in display codes so the
//! thresholds apply equally to the preview and the merged, tone-mapped JPEG.

// YCoCg with a symmetric red and blue weight also accepts BGRA previews.
#[inline]
fn split(pixel: &[u8]) -> [i32; 3] {
    let (a, g, b) = (pixel[0] as i32, pixel[1] as i32, pixel[2] as i32);
    [(a + 2 * g + b + 2) >> 2, a - b, 2 * g - a - b]
}

/// Smooth small luminance fluctuations while retaining the centre's brightness
/// at edges. A thin colour fringe between two near-neutral regions can have
/// much stronger chroma than either side. Only suppress it when opposite
/// samples agree on chroma and disagree on brightness.
pub fn filter<const N: usize>(src: &[u8], dst: &mut Vec<u8>, width: usize, noise: f32) {
    let stride = width * N;
    dst.clear();
    dst.extend_from_slice(src);
    if width < 5 || src.len() < stride * 5 {
        return;
    }
    let threshold = 6 + (noise.clamp(0., 1.) * 18.) as i32;
    // Give workers disjoint output rows and a shared, immutable two-row halo.
    let rows = src.len() / stride - 4;
    let band = rows.div_ceil(4).max(64) * stride;
    std::thread::scope(|scope| {
        for (i, out) in dst[2 * stride..(rows + 2) * stride]
            .chunks_mut(band)
            .enumerate()
        {
            scope.spawn(move || {
                let start = i * band + 2 * stride;
                for (y, line) in out.chunks_exact_mut(stride).enumerate() {
                    for x in 2..width - 2 {
                        let at = start + y * stride + x * N;
                        let [l, co, cg] = split(&src[at..]);
                        let mut dl = 0;
                        let mut c = [co * 2, cg * 2];
                        let mut weight = 2;
                        let mut fringe = None;
                        for d in [N, stride] {
                            let a = split(&src[at - 2 * d..]);
                            let b = split(&src[at + 2 * d..]);
                            if (a[0] - b[0]).abs() > 44
                                && (a[1] - b[1]).abs() + (a[2] - b[2]).abs() < 32
                            {
                                fringe = Some([(a[1] + b[1]) / 2, (a[2] + b[2]) / 2]);
                            }
                            for pos in [at - d, at + d] {
                                let [near, u, v] = split(&src[pos..]);
                                let delta = near - l;
                                if delta.abs() <= threshold {
                                    dl += delta;
                                }
                                if delta.abs() <= 2 * threshold + 12
                                    && (u - co).abs() + (v - cg).abs() < 96
                                {
                                    c[0] += u;
                                    c[1] += v;
                                    weight += 1;
                                }
                            }
                        }
                        let [u, v] = fringe.unwrap_or_else(|| [c[0] / weight, c[1] / weight]);
                        // Add only the correction to avoid a rounding bias on flat colours.
                        let dy = dl / 6;
                        let du = (u - co) / 2;
                        let dv = (v - cg) / 4;
                        for (i, delta) in [dy + du - dv, dy + dv, dy - du - dv]
                            .into_iter()
                            .enumerate()
                        {
                            line[x * N + i] = (src[at + i] as i32 + delta).clamp(0, 255) as u8;
                        }
                    }
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_purple_fringe_without_blurring_a_step() {
        let mut src = vec![0; 7 * 7 * 3];
        for (i, p) in src.chunks_mut(3).enumerate() {
            p.copy_from_slice(match i % 7 {
                0..=2 => &[20, 20, 20],
                3 => &[160, 80, 160],
                _ => &[220, 220, 220],
            });
        }
        let mut dst = Vec::new();
        filter::<3>(&src, &mut dst, 7, 1.0);
        assert_eq!(&dst[69..78], &[20, 20, 20, 120, 120, 120, 220, 220, 220]);
    }

    #[test]
    fn preserves_alpha_and_flat_colour_and_reduces_shadow_noise() {
        let mut src = [30, 45, 62, 255].repeat(49);
        let mut dst = Vec::new();
        filter::<4>(&src, &mut dst, 7, 0.5);
        assert_eq!(src, dst);
        src[96..100].copy_from_slice(&[44, 53, 80, 255]);
        filter::<4>(&src, &mut dst, 7, 1.0);
        assert!(dst[96] < 44 && dst[98] < 80);
        assert_eq!(dst[99], 255);
    }
}
