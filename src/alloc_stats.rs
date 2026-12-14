//! Resettable peak-heap tracking allocator.
//!
//! Install it as `#[global_allocator]` only in the benchmark binary. All four
//! `GlobalAlloc` methods are instrumented so `Vec` growth via `realloc` or
//! zeroed allocations never make the counter drift or underflow.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Wraps [`System`] and tracks current and peak live heap bytes.
pub struct CountingAllocator {
    current: AtomicUsize,
    peak: AtomicUsize,
}

impl CountingAllocator {
    pub const fn new() -> Self {
        CountingAllocator {
            current: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    /// Live heap bytes right now.
    pub fn current(&self) -> usize {
        self.current.load(Relaxed)
    }

    /// High-water mark since the last [`Self::reset_peak`].
    pub fn peak(&self) -> usize {
        self.peak.load(Relaxed)
    }

    /// Set `PEAK = CURRENT` and return that value as the baseline.
    pub fn reset_peak(&self) -> usize {
        let cur = self.current.load(Relaxed);
        self.peak.store(cur, Relaxed);
        cur
    }

    #[inline]
    fn add(&self, n: usize) {
        let new = self.current.fetch_add(n, Relaxed) + n;
        self.peak.fetch_max(new, Relaxed);
    }

    #[inline]
    fn sub(&self, n: usize) {
        self.current.fetch_sub(n, Relaxed);
    }
}

impl Default for CountingAllocator {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            self.add(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            self.add(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        self.sub(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            let old = layout.size();
            if new_size >= old {
                self.add(new_size - old);
            } else {
                self.sub(old - new_size);
            }
        }
        p
    }
}
