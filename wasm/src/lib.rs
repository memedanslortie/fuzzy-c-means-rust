//! WebAssembly build of `fuzzy-c-means`, for the browser.
//! No wasm-bindgen: plain exported functions working on the module's memory.
//!
//! JavaScript copies the pixels in (`alloc`), calls `start`, then `step` once per
//! iteration, so the page can show the segmentation converging. `centers` and
//! `render` read the current state back.

use std::cell::RefCell;

use fuzzy_c_means::{get_max_membership_index, FuzzyCMeans};
use ndarray::Array2;

thread_local! {
    static RUN: RefCell<Option<FuzzyCMeans>> = const { RefCell::new(None) };
}

/// Reserves `len` bytes in the module's memory and returns their address,
/// aligned on 8 bytes so the block can also hold f64.
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u64>::with_capacity(len.div_ceil(8));
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr as *mut u8
}

/// Frees memory obtained from `alloc`.
///
/// # Safety
/// `ptr` and `len` must come from the same `alloc` call.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Vec::from_raw_parts(ptr as *mut u64, 0, len.div_ceil(8)));
}

/// xorshift32: there is no system randomness here, and a seed makes runs repeatable.
struct XorShift(u32);

impl XorShift {
    fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x as f64 / 4_294_967_296.0
    }
}

/// Starts a run on `n` RGBA pixels read at `rgba`: random memberships, normalized
/// per row as in the command-line version, then a first center update.
///
/// # Safety
/// `rgba` must hold `n * 4` bytes.
#[no_mangle]
pub unsafe extern "C" fn start(rgba: *const u8, n: usize, k: usize, m: f64, eps: f64, seed: u32) {
    let pixels = std::slice::from_raw_parts(rgba, n * 4);
    let mut data = Array2::<f64>::zeros((n, 3));
    for i in 0..n {
        for c in 0..3 {
            data[[i, c]] = pixels[i * 4 + c] as f64;
        }
    }

    let mut rng = XorShift(seed.max(1));
    let mut memberships = Array2::<f64>::zeros((n, k));
    for mut row in memberships.rows_mut() {
        row.mapv_inplace(|_| rng.uniform());
        let row_sum: f64 = row.sum();
        if row_sum > 0.0 {
            row /= row_sum;
        }
    }

    let fcm = FuzzyCMeans::with_memberships(k, m, eps, data, memberships);
    RUN.with(|run| *run.borrow_mut() = Some(fcm));
}

/// One iteration (centers, then memberships). Returns the largest membership change,
/// to compare with epsilon as `FuzzyCMeans::run` does; -1 if no run was started.
#[no_mangle]
pub extern "C" fn step() -> f64 {
    RUN.with(|run| run.borrow_mut().as_mut().map_or(-1.0, |fcm| fcm.step()))
}

/// Writes the current centers (k rows of R, G, B) to `out`.
///
/// # Safety
/// `out` must hold `k * 3` f64.
#[no_mangle]
pub unsafe extern "C" fn centers(out: *mut f64) {
    RUN.with(|run| {
        if let Some(fcm) = run.borrow().as_ref() {
            let c = fcm.centers();
            let out = std::slice::from_raw_parts_mut(out, c.len());
            for (o, v) in out.iter_mut().zip(c.iter()) {
                *o = *v;
            }
        }
    });
}

/// Writes the segmented image (RGBA): each pixel takes the color of its
/// highest-membership center, as in `save_segmented_image`.
///
/// # Safety
/// `out` must hold `n * 4` bytes, `n` being the pixel count given to `start`.
#[no_mangle]
pub unsafe extern "C" fn render(out: *mut u8) {
    RUN.with(|run| {
        if let Some(fcm) = run.borrow().as_ref() {
            let centers = fcm.centers();
            let memberships = fcm.memberships();
            let out = std::slice::from_raw_parts_mut(out, memberships.nrows() * 4);
            for (i, row) in memberships.rows().into_iter().enumerate() {
                let j = get_max_membership_index(&row);
                for c in 0..3 {
                    out[i * 4 + c] = centers[[j, c]].round().clamp(0.0, 255.0) as u8;
                }
                out[i * 4 + 3] = 255;
            }
        }
    });
}
