//! Thin Metal layer: device, queue, precompiled kernels, buffers, one compute encoder per command buffer.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

pub type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Encoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type CmdBuf = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

pub static METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.metallib"));
/// Verify cost in decode steps for T = 1..=8 rows (the last token plus T - 1 drafts), accept included
/// as measured on Apple silicon. T = 2, 3 use qmvr, T >= 4 the MMA kernel.
pub const VERIFY_COST_2B: [f64; 8] = [1.0, 1.57, 2.1, 2.6, 2.6, 2.6, 2.65, 2.65];
pub const VERIFY_COST_4B: [f64; 8] = [1.0, 1.6, 2.15, 2.8, 2.85, 2.9, 2.95, 3.0];

/// Prompt tokens per prefill submission.
pub const PREFILL_ROWS: usize = 256;
pub const MAX_PREFILL_ROWS: usize = PREFILL_ROWS + 16;
pub const SMALL_ATTN_ROWS: usize = 1;
/// Accepting a whole verify swaps the candidate state buffers in instead of copying them.
pub const SWAP_STATES: bool = true;

/// All kernels as built, for identifying saved states made with other kernels.
pub static KERNEL_BLOB: &[u8] = METALLIB;

/// A file mapped read-only: pointer, mapped bytes (whole pages) and file bytes.
pub struct Mapping(*mut c_void, usize, usize);

/// Maps `path`, so its bytes never pass through the heap (macOS keeps freed large allocations resident).
pub fn map_file(path: &std::path::Path) -> Result<Mapping, String> {
    use std::os::fd::AsRawFd;
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len() as usize;
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let map_len = len.div_ceil(page) * page;
    let ptr = unsafe { libc::mmap(std::ptr::null_mut(), map_len, libc::PROT_READ, libc::MAP_SHARED, f.as_raw_fd(), 0) };
    if ptr == libc::MAP_FAILED {
        return Err(format!("{}: mmap failed", path.display()));
    }
    Ok(Mapping(ptr, map_len, len))
}

impl std::ops::Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.0 as *const u8, self.2) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.0, self.1) };
    }
}

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<&'static str, Pipeline>,
}

const KERNELS: &[&str] = &[
    "norm_rotate", "swiglu_rotate", "gate_rotate", "gated_norm_rotate", "embed", "qmv4", "qmv3", "qmvr", "qmvxm",
    "qmm", "gdn_ab", "gdn_conv", "conv_state", "gdn_recurrent", "attn_prep", "attn_split", "attn_combine", "argmax1",
    "argmax2",
];

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no queue")?;
        let data = dispatch2::DispatchData::from_bytes(METALLIB);
        let lib = device
            .newLibraryWithData_error(&data)
            .map_err(|e| format!("metallib: {e:?}"))?;
        let mut pipes = HashMap::new();
        for &name in KERNELS {
            let f = lib
                .newFunctionWithName(&objc2_foundation::NSString::from_str(name))
                .ok_or_else(|| format!("missing kernel {name}"))?;
            let p = device
                .newComputePipelineStateWithFunction_error(&f)
                .map_err(|e| format!("{name}: {e:?}"))?;
            pipes.insert(name, p);
        }
        Ok(Gpu {
            device,
            queue,
            pipes,
        })
    }

    pub fn buffer(&self, bytes: usize) -> Buffer {
        self.device
            .newBufferWithLength_options(bytes.max(16), MTLResourceOptions::StorageModeShared)
            .expect("buffer alloc")
    }

    /// Wraps page-aligned memory (an mmap) without copying.
    pub unsafe fn buffer_no_copy(&self, ptr: *mut c_void, len: usize) -> Buffer {
        self.device
            .newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr).unwrap(),
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
            .expect("no-copy buffer")
    }

    /// Same as `buffer` on Metal (all memory is shared); host-visible memory on Vulkan.
    pub fn io_buffer(&self, bytes: usize) -> Buffer {
        self.buffer(bytes)
    }

    pub fn verify_cost(&self, hidden: usize) -> &'static [f64; 8] {
        if hidden <= 2048 { &VERIFY_COST_2B } else { &VERIFY_COST_4B }
    }

    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Maps `path` and wraps it as one zero-copy buffer. `regions` (file offset, bytes) stay where they are.
    /// Returns the buffer and the mapping, which must outlive it.
    pub fn map_weights(&self, path: &std::path::Path, _regions: &mut [(usize, usize)]) -> Result<(Buffer, Mapping), String> {
        let map = map_file(path)?;
        let buf = unsafe { self.buffer_no_copy(map.0, map.1) };
        Ok((buf, map))
    }

    pub fn begin(&self) -> Cmd<'_> {
        let cb = self.queue.commandBuffer().expect("command buffer");
        let enc = cb.computeCommandEncoder().expect("encoder");
        Cmd {
            gpu: self,
            cb,
            enc: Some(enc),
        }
    }
}

pub fn contents<T>(b: &Buffer) -> *mut T {
    b.contents().as_ptr() as *mut T
}

/// Lets `f` write the first `len` bytes of a buffer, zeros before.
pub fn fill<R>(b: &Buffer, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    let bytes = unsafe { std::slice::from_raw_parts_mut(contents::<u8>(b), len) };
    bytes.fill(0);
    f(bytes)
}

/// Host to buffer copy.
pub fn write(b: &Buffer, off: usize, data: &[u8]) {
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), contents::<u8>(b).add(off), data.len()) };
}

/// Appends the first `len` bytes of a buffer to `out`.
pub fn read(b: &Buffer, len: usize, out: &mut Vec<u8>) {
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(contents::<u8>(b), len) });
}

/// Zeroes the first `len` bytes.
pub fn zero(b: &Buffer, len: usize) {
    unsafe { std::ptr::write_bytes(contents::<u8>(b), 0, len) };
}

/// A buffer binding: buffer plus byte offset.
#[derive(Clone, Copy)]
pub struct B<'a>(pub &'a Buffer, pub usize);

pub enum Arg<'a> {
    Buf(B<'a>),
    U32(u32),
}

impl<'a> From<B<'a>> for Arg<'a> {
    fn from(b: B<'a>) -> Self {
        Arg::Buf(b)
    }
}
impl<'a> From<u32> for Arg<'a> {
    fn from(v: u32) -> Self {
        Arg::U32(v)
    }
}

pub struct Cmd<'g> {
    gpu: &'g Gpu,
    cb: CmdBuf,
    enc: Option<Encoder>,
}

impl<'g> Cmd<'g> {
    /// Dispatch `groups` threadgroups of `threads` threads.
    pub fn run(
        &mut self,
        name: &str,
        args: &[Arg],
        groups: (usize, usize, usize),
        threads: (usize, usize, usize),
    ) {
        let enc = self.enc.as_ref().unwrap();
        enc.setComputePipelineState(&self.gpu.pipes[name]);
        for (i, a) in args.iter().enumerate() {
            unsafe {
                match a {
                    Arg::Buf(B(b, off)) => enc.setBuffer_offset_atIndex(Some(b), *off, i),
                    Arg::U32(v) => enc.setBytes_length_atIndex(
                        NonNull::new(v as *const u32 as *mut c_void).unwrap(),
                        4,
                        i,
                    ),
                }
            }
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups.0,
                height: groups.1,
                depth: groups.2,
            },
            MTLSize {
                width: threads.0,
                height: threads.1,
                depth: threads.2,
            },
        );
    }

    pub fn copy(&mut self, src: B, dst: B, bytes: usize) {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        let blit = self.cb.blitCommandEncoder().unwrap();
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                src.0, src.1, dst.0, dst.1, bytes,
            )
        };
        blit.endEncoding();
        self.enc = Some(self.cb.computeCommandEncoder().unwrap());
    }

    pub fn commit(mut self) -> Pending {
        if let Some(e) = self.enc.take() {
            e.endEncoding();
        }
        self.cb.commit();
        Pending(self.cb.clone())
    }

    pub fn finish(self) {
        self.commit().wait();
    }
}

pub struct Pending(CmdBuf);
impl Pending {
    pub fn wait(self) {
        self.0.waitUntilCompleted();
        if let Some(e) = self.0.error() {
            panic!("GPU error: {e:?}");
        }
    }
}
