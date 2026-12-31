//! Sparse regularization paths and inference. Losses are normalized by row count.
mod inference;
mod path;
pub use inference::*;
pub use path::*;

pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Debug)]
pub struct Csc {
    n: usize,
    ptr: Vec<usize>,
    row: Vec<usize>,
    val: Vec<f64>,
    binary: bool,
}
impl Csc {
    /// Zero-based canonical CSC, with strictly increasing row indices per column.
    pub fn new(n: usize, ptr: Vec<usize>, row: Vec<usize>, val: Vec<f64>) -> Result<Self> {
        if n == 0
            || ptr.len() < 2
            || ptr[0] != 0
            || ptr.last() != Some(&row.len())
            || row.len() != val.len()
            || ptr.windows(2).any(|w| w[0] > w[1])
            || row.iter().any(|&i| i >= n)
            || val.iter().any(|a| !a.is_finite())
            || ptr
                .windows(2)
                .any(|w| row[w[0]..w[1]].windows(2).any(|v| v[0] >= v[1]))
        {
            return Err("invalid CSC");
        }
        let binary = val.iter().all(|&a| a == 1.);
        Ok(Self {
            n,
            ptr,
            row,
            val,
            binary,
        })
    }
    pub fn columns(cols: &[Vec<f64>]) -> Result<Self> {
        let n = cols.first().ok_or("no columns")?.len();
        let (mut ptr, mut row, mut val) = (vec![0], vec![], vec![]);
        for c in cols {
            if c.len() != n {
                return Err("ragged matrix");
            }
            for (i, &a) in c.iter().enumerate() {
                if a != 0. {
                    row.push(i);
                    val.push(a)
                }
            }
            ptr.push(row.len())
        }
        Self::new(n, ptr, row, val)
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.n, self.p())
    }
    fn p(&self) -> usize {
        self.ptr.len() - 1
    }
    fn col(&self, j: usize) -> (&[usize], &[f64]) {
        let r = self.ptr[j]..self.ptr[j + 1];
        (&self.row[r.clone()], &self.val[r])
    }
    #[inline]
    fn dot(&self, j: usize, y: &[f64]) -> f64 {
        let (r, v) = self.col(j);
        if self.binary {
            let mut sums = [0.; 4];
            let (chunks, tail) = r.as_chunks::<4>();
            for a in chunks {
                for k in 0..4 {
                    sums[k] += y[a[k]]
                }
            }
            sums.iter().sum::<f64>() + tail.iter().map(|&i| y[i]).sum::<f64>()
        } else {
            r.iter().zip(v).map(|(&i, &a)| a * y[i]).sum()
        }
    }
    #[inline]
    fn add(&self, j: usize, d: f64, y: &mut [f64]) {
        let (r, v) = self.col(j);
        if self.binary {
            for &i in r {
                y[i] += d
            }
        } else {
            for (&i, &a) in r.iter().zip(v) {
                y[i] += a * d
            }
        }
    }
    fn norm(&self, j: usize, w: &[f64]) -> f64 {
        let (r, v) = self.col(j);
        if w.is_empty() {
            if self.binary {
                r.len() as f64
            } else {
                sq(v)
            }
        } else {
            r.iter().zip(v).map(|(&i, &a)| w[i] * a * a).sum()
        }
    }
    pub fn predict(&self, b: &[f64], intercept: f64) -> Result<Vec<f64>> {
        if b.len() != self.p() {
            return Err("coefficient dimension");
        }
        let mut out = vec![intercept; self.n];
        for (j, &a) in b.iter().enumerate() {
            if a != 0. {
                self.add(j, a, &mut out)
            }
        }
        Ok(out)
    }
}
fn sq(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum()
}
fn soft(x: f64, t: f64) -> f64 {
    x.signum() * (x.abs() - t).max(0.)
}
fn response(x: &Csc, y: &[f64]) -> Result<()> {
    if y.len() != x.n || y.iter().any(|a| !a.is_finite()) {
        Err("invalid response")
    } else {
        Ok(())
    }
}
