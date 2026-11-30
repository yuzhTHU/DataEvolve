use std::{slice, thread};

// This C ABI receives a borrowed contiguous NumPy float32 buffer and writes two vectors.
#[no_mangle]
pub unsafe extern "C" fn bounds(
    data: *const f32, rows: usize, cols: usize, low: *mut f32, high: *mut f32,
) -> i32 {
    let x = slice::from_raw_parts(data, rows * cols);
    let low = slice::from_raw_parts_mut(low, cols);
    let high = slice::from_raw_parts_mut(high, cols);
    low.fill(f32::INFINITY);
    high.fill(f32::NEG_INFINITY);
    let workers = rows.min(8);
    let partials = thread::scope(|scope| {
        let mut jobs = Vec::new();
        for w in 0..workers {
            let block = &x[(rows*w/workers)*cols..(rows*(w+1)/workers)*cols];
            jobs.push(scope.spawn(move || {
                let mut lo = vec![f32::INFINITY; cols];
                let mut hi = vec![f32::NEG_INFINITY; cols];
                let mut invalid = false;
                for row in block.chunks_exact(cols) {
                    for ((a, b), &v) in lo.iter_mut().zip(&mut hi).zip(row) {
                        invalid |= !v.is_finite();
                        *a = if v < *a { v } else { *a };
                        *b = if v > *b { v } else { *b };
                    }
                }
                (lo, hi, invalid)
            }));
        }
        jobs.into_iter().map(|job| job.join().unwrap()).collect::<Vec<_>>()
    });
    for (lo, hi, invalid) in partials {
        if invalid {
            low.fill(f32::NAN);
            high.fill(f32::NAN);
            break;
        }
        for j in 0..cols {
            low[j] = low[j].min(lo[j]);
            high[j] = high[j].max(hi[j]);
        }
    }
    0
}
