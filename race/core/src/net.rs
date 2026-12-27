//! The letter net, one frame at a time. Port of live/live_net.py; the weights come from `LiveNet.dump()` there.
pub const CLASSES: usize = 29; // 0 = nothing typed, a-z, space, one unused
pub type Odds = [f32; CLASSES];

struct Take<'a>(&'a [f32]);
impl Take<'_> {
    fn next(&mut self, n: usize) -> Result<Vec<f32>, String> {
        if self.0.len() < n {
            return Err("net file is too short".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a.to_vec())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0f32; 8]; // eight running sums: the compiler turns these into SIMD
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for k in 0..8 {
            sum[k] += x[k] * y[k];
        }
    }
    sum.iter().sum::<f32>() + rest
}

fn times(w: &[f32], x: &[f32], b: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(row, b)| dot(row, x) + b).collect()
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// Kernel 5 with dilation d: answers 2d frames late.
struct Conv {
    w: Vec<f32>,
    b: Vec<f32>,
    d: usize,
    ring: Vec<Vec<f32>>,
    i: usize,
}

impl Conv {
    fn new(take: &mut Take, n_in: usize, n_out: usize, d: usize) -> Result<Self, String> {
        Ok(Self { w: take.next(n_out * 5 * n_in)?, b: take.next(n_out)?, d, ring: vec![vec![0.0; n_in]; 4 * d + 1], i: 0 })
    }
    fn reset(&mut self) {
        self.ring.iter_mut().for_each(|r| r.fill(0.0));
        self.i = 0;
    }
    fn push(&mut self, x: &[f32]) -> Vec<f32> {
        let n = self.ring.len();
        self.ring[self.i % n].copy_from_slice(x);
        let past: Vec<f32> = (0..5).rev().flat_map(|k| &self.ring[(self.i + n - k * self.d) % n]).copied().collect();
        self.i += 1;
        times(&self.w, &past, &self.b)
    }
}

struct Block {
    scale: Vec<f32>,
    shift: Vec<f32>,
    conv: Conv,
    late: Vec<Vec<f32>>, // the input, waiting for the conv
}

pub struct Net {
    peek: usize,
    inp: Conv,
    blocks: Vec<Block>,
    pool: [Vec<f32>; 2],
    pool_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
    n: usize,
    even: Vec<f32>,
}

impl Net {
    /// Little-endian: n_in, width, n_out, peek as u32, then every weight as f32.
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || bytes.len() % 4 != 0 {
            return Err("not a net file".into());
        }
        let word = |i: usize| <[u8; 4]>::try_from(&bytes[4 * i..4 * i + 4]).unwrap();
        let [n_in, width, n_out, peek] = [0, 1, 2, 3].map(|i| u32::from_le_bytes(word(i)) as usize);
        if n_in != 80 || n_out != CLASSES || peek >= 16 || width == 0 || width > 4096 {
            return Err(format!("this page cannot run a net of {n_in} in, {width} wide, {n_out} out, peek {peek}"));
        }
        let floats: Vec<f32> = (4..bytes.len() / 4).map(|i| f32::from_le_bytes(word(i))).collect();
        let mut take = Take(&floats);
        let inp = Conv::new(&mut take, n_in, width, 1)?;
        let mut blocks = vec![];
        for d in [1, 2, 4] {
            blocks.push(Block { scale: take.next(width)?, shift: take.next(width)?, conv: Conv::new(&mut take, width, width, d)?, late: vec![vec![0.0; width]; 2 * d + 1] });
        }
        let pool = [take.next(width * width)?, take.next(width * width)?];
        let (pool_b, out_w, out_b) = (take.next(width)?, take.next(n_out * width)?, take.next(n_out)?);
        if !take.0.is_empty() {
            return Err("net file is too long".into());
        }
        Ok(Self { peek, inp, blocks, pool, pool_b, out_w, out_b, n: 0, even: vec![] })
    }

    /// Forget history: the next frame starts a new clip.
    pub fn reset(&mut self) {
        self.inp.reset();
        for b in &mut self.blocks {
            b.conv.reset();
            b.late.iter_mut().for_each(|r| r.fill(0.0));
        }
        self.n = 0;
    }

    fn step(&mut self, x: &[f32]) -> Option<Vec<f32>> {
        let n = self.n;
        self.n += 1;
        let (mut h, mut delay) = (self.inp.push(x), 2);
        if n < delay {
            return None;
        }
        for b in &mut self.blocks {
            let ring = b.late.len();
            b.late[(n - delay) % ring].copy_from_slice(&h);
            let mean = h.iter().sum::<f32>() / h.len() as f32;
            let dev = (h.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / h.len() as f32 + 1e-5).sqrt();
            let g: Vec<f32> = h.iter().zip(b.scale.iter().zip(&b.shift)).map(|(v, (w, s))| gelu((v - mean) / dev * w + s)).collect();
            let y = b.conv.push(&g);
            delay += ring - 1;
            if n < delay {
                return None;
            }
            h = b.late[(n - delay) % ring].iter().zip(&y).map(|(a, b)| a + b).collect();
        }
        Some(h)
    }

    /// -> log odds for input frames `i` and `i + 1` once `peek` frames more were seen, with `i` counted since the reset
    pub fn push(&mut self, x: &[f32]) -> Option<(usize, Odds)> {
        if self.n == 0 {
            for _ in 0..16 - self.peek {
                self.step(x);
            }
        }
        let h = self.step(x)?;
        let t = self.n.checked_sub(17)?;
        if t % 2 == 0 {
            self.even = h;
            return None;
        }
        let (a, b) = (times(&self.pool[0], &self.even, &self.pool_b), times(&self.pool[1], &h, &vec![0.0; h.len()]));
        let mid: Vec<f32> = a.iter().zip(&b).map(|(a, b)| gelu(a + b)).collect();
        let z = times(&self.out_w, &mid, &self.out_b);
        let top = z.iter().copied().fold(f32::MIN, f32::max);
        let all = z.iter().map(|v| (v - top).exp()).sum::<f32>().ln();
        Some((t - 1, std::array::from_fn(|i| z[i] - top - all)))
    }
}
