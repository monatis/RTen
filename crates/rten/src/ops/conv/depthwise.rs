use std::mem::MaybeUninit;
use std::ops::Range;

use rayon::prelude::*;
use rten_base::unroll::unroll_loop;
use rten_simd::ops::{BitOps, NumOps};
use rten_simd::{Isa, SimdOp};
use rten_tensor::prelude::*;
use rten_tensor::{AssumeInit, NdTensor, NdTensorView, NdTensorViewMut};
use smallvec::SmallVec;

use crate::buffer_pool::{AutoReturn, BufferPool};

/// Calculate the output coordinate range for which all input / output
/// coordinates are valid when updating a row of output using:
///
/// ```text
/// for out_x in min_out_x..max_out_x {
///   out_row[out_x] += in_row[out_x * stride + k_x * dilation - pad_left] * kernel_row[k_x]
/// }
/// ```
///
/// Where `in_row` is the un-padded input row of width `in_w` and `out_row` is
/// an output row of width `out_w`.
///
/// In other words, we want to find the minimum and maximum values of `out_x`
/// such that:
///
/// - out_x * stride + k_x * dilation - pad_left >= 0
/// - out_x * stride + k_x * dilation - pad_left <= in_w
/// - out_x >= 0
/// - out_x <= out_w
fn min_max_out_x_coords(
    k_x: usize,
    in_w: usize,
    pad_left: usize,
    stride: usize,
    dilation: usize,
    out_w: usize,
) -> (usize, usize) {
    let min_out_x = pad_left
        .saturating_sub(k_x * dilation)
        .div_ceil(stride)
        .min(out_w);
    let max_out_x = (in_w + pad_left)
        .saturating_sub(k_x * dilation)
        .div_ceil(stride)
        .min(out_w);
    (min_out_x, max_out_x)
}

/// Convolution parameters passed to the kernel which are constant across
/// all calls within a single depthwise conv operation.
struct ConvParams<'a> {
    kernel_h: usize,
    stride_h: usize,
    stride_w: usize,
    dilation_y: usize,
    pad_top: usize,
    in_h: usize,
    in_row_len: usize,
    in_row_stride: usize,

    /// Precomputed map of kernel X coordinate to input and output row
    /// range.
    col_range_for_kernel_x: &'a [(Range<usize>, Range<usize>)],
}

/// Trait for architecture and data-type specific kernels for depthwise
/// convolution.
trait DepthwiseConvKernel<X, W, Y> {
    /// Compute one output row of the depthwise convolution.
    ///
    /// `image_chan` and `kernel_chan` contain the input data and weights for
    /// the channel that corresponds to the output row.
    fn compute_row(
        &self,
        params: &ConvParams,
        out_row: &mut [MaybeUninit<Y>],
        out_y: usize,
        out_init: Y,
        image_chan: &[X],
        kernel_chan: NdTensorView<W, 2>,
        input_zero: X,
        kernel_zero: W,
    );

    /// Compute `out_h` output rows of one channel.
    ///
    /// Row `y` is `out_chan[y * out_row_stride..][..out_row_len]`. The default
    /// implementation calls [`compute_row`](Self::compute_row) for each row.
    fn compute_channel(
        &self,
        params: &ConvParams,
        out_chan: &mut [MaybeUninit<Y>],
        out_row_stride: usize,
        out_row_len: usize,
        out_h: usize,
        out_init: Y,
        image_chan: &[X],
        kernel_chan: NdTensorView<W, 2>,
        input_zero: X,
        kernel_zero: W,
    ) where
        X: Copy,
        W: Copy,
        Y: Copy,
    {
        for out_y in 0..out_h {
            let out_row = &mut out_chan[out_y * out_row_stride..][..out_row_len];
            self.compute_row(
                params,
                out_row,
                out_y,
                out_init,
                image_chan,
                kernel_chan,
                input_zero,
                kernel_zero,
            );
        }
    }
}

struct GenericDepthwiseConvKernel {}

impl DepthwiseConvKernel<f32, f32, f32> for GenericDepthwiseConvKernel {
    fn compute_row(
        &self,
        params: &ConvParams,
        out_row: &mut [MaybeUninit<f32>],
        out_y: usize,
        out_init: f32,
        image_chan: &[f32],
        kernel_chan: NdTensorView<f32, 2>,
        _input_zero: f32,
        _kernel_zero: f32,
    ) {
        let kernel_view = kernel_chan.weakly_checked_view();

        // Initialize output row.
        for x in out_row.iter_mut() {
            x.write(out_init);
        }
        let out_row: &mut [f32] = unsafe { out_row.assume_init() };

        for k_y in 0..params.kernel_h {
            let in_y = out_y * params.stride_h + k_y * params.dilation_y;
            if in_y < params.pad_top || in_y >= params.in_h + params.pad_top {
                continue;
            }

            let in_row_y = in_y - params.pad_top;
            let in_row = &image_chan[in_row_y * params.in_row_stride..][..params.in_row_len];

            for (k_x, (in_range, out_range)) in params.col_range_for_kernel_x.iter().enumerate() {
                let dest = &mut out_row[out_range.clone()];
                let src = &in_row[in_range.clone()];
                let scale = kernel_view[[k_y, k_x]];

                let src_els = src.len().div_ceil(params.stride_w);
                debug_assert!(src_els == dest.len());

                unroll_loop!(0..src_els, i, 4, {
                    unsafe {
                        *dest.get_unchecked_mut(i) +=
                            *src.get_unchecked(i * params.stride_w) * scale;
                    }
                });
            }
        }
    }
}

/// Depthwise convolution kernel for f32 which vectorizes rows with a
/// horizontal stride of one, and falls back to [`GenericDepthwiseConvKernel`]
/// otherwise.
///
/// Each output element is computed with the same operations in the same order
/// as the generic kernel (the initial value, then `out += in * weight` for each
/// kernel row and column, with a separate multiply and add), so the results are
/// identical.
struct SimdDepthwiseConvKernel {}

impl DepthwiseConvKernel<f32, f32, f32> for SimdDepthwiseConvKernel {
    fn compute_row(
        &self,
        params: &ConvParams,
        out_row: &mut [MaybeUninit<f32>],
        out_y: usize,
        out_init: f32,
        image_chan: &[f32],
        kernel_chan: NdTensorView<f32, 2>,
        input_zero: f32,
        kernel_zero: f32,
    ) {
        let out_row_len = out_row.len();
        self.compute_channel_rows(
            params,
            out_row,
            out_row_len,
            out_row_len,
            out_y..out_y + 1,
            out_init,
            image_chan,
            kernel_chan,
            input_zero,
            kernel_zero,
        );
    }

    fn compute_channel(
        &self,
        params: &ConvParams,
        out_chan: &mut [MaybeUninit<f32>],
        out_row_stride: usize,
        out_row_len: usize,
        out_h: usize,
        out_init: f32,
        image_chan: &[f32],
        kernel_chan: NdTensorView<f32, 2>,
        input_zero: f32,
        kernel_zero: f32,
    ) {
        self.compute_channel_rows(
            params,
            out_chan,
            out_row_stride,
            out_row_len,
            0..out_h,
            out_init,
            image_chan,
            kernel_chan,
            input_zero,
            kernel_zero,
        );
    }
}

impl SimdDepthwiseConvKernel {
    /// Compute output rows `rows` of one channel. Row `y` is written to
    /// `out[(y - rows.start) * out_row_stride..][..out_row_len]`.
    #[allow(clippy::too_many_arguments)]
    fn compute_channel_rows(
        &self,
        params: &ConvParams,
        out: &mut [MaybeUninit<f32>],
        out_row_stride: usize,
        out_row_len: usize,
        rows: Range<usize>,
        out_init: f32,
        image_chan: &[f32],
        kernel_chan: NdTensorView<f32, 2>,
        input_zero: f32,
        kernel_zero: f32,
    ) {
        if params.stride_w != 1 {
            let generic = GenericDepthwiseConvKernel {};
            for (i, out_y) in rows.enumerate() {
                let out_row = &mut out[i * out_row_stride..][..out_row_len];
                generic.compute_row(
                    params,
                    out_row,
                    out_y,
                    out_init,
                    image_chan,
                    kernel_chan,
                    input_zero,
                    kernel_zero,
                );
            }
            return;
        }

        DepthwiseRowsF32 {
            params,
            out,
            out_row_stride,
            out_row_len,
            rows,
            out_init,
            image_chan,
            kernel_chan,
        }
        .dispatch();
    }
}

/// Vectorized computation of depthwise convolution rows with a horizontal
/// stride of one. See [`SimdDepthwiseConvKernel`].
struct DepthwiseRowsF32<'a, 'p> {
    params: &'a ConvParams<'p>,
    out: &'a mut [MaybeUninit<f32>],
    out_row_stride: usize,
    out_row_len: usize,
    rows: Range<usize>,
    out_init: f32,
    image_chan: &'a [f32],
    kernel_chan: NdTensorView<'a, f32, 2>,
}

impl SimdOp for DepthwiseRowsF32<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn eval<I: Isa>(self, isa: I) {
        let ops = isa.f32();
        let n_lanes = ops.len();
        let params = self.params;
        let kernel_view = self.kernel_chan.weakly_checked_view();
        debug_assert_eq!(params.stride_w, 1);

        for (i, out_y) in self.rows.enumerate() {
            let out_row = &mut self.out[i * self.out_row_stride..][..self.out_row_len];

            // Initialize output row.
            for x in out_row.iter_mut() {
                x.write(self.out_init);
            }
            let out_row: &mut [f32] = unsafe { out_row.assume_init() };

            for k_y in 0..params.kernel_h {
                let in_y = out_y * params.stride_h + k_y * params.dilation_y;
                if in_y < params.pad_top || in_y >= params.in_h + params.pad_top {
                    continue;
                }

                let in_row_y = in_y - params.pad_top;
                let in_row =
                    &self.image_chan[in_row_y * params.in_row_stride..][..params.in_row_len];

                for (k_x, (in_range, out_range)) in params.col_range_for_kernel_x.iter().enumerate()
                {
                    let dest = &mut out_row[out_range.clone()];
                    let src = &in_row[in_range.clone()];

                    // With a horizontal stride of one, input and output ranges
                    // have the same length.
                    assert_eq!(src.len(), dest.len());
                    let n = dest.len();
                    let scale = ops.splat(kernel_view[[k_y, k_x]]);

                    let mut x = 0;
                    while x + n_lanes <= n {
                        // Safety: `x + n_lanes <= n`, the length of `src` and `dest`.
                        unsafe {
                            let s = ops.load_ptr(src.as_ptr().add(x));
                            let d = ops.load_ptr(dest.as_ptr().add(x));
                            ops.store_ptr(ops.add(d, ops.mul(s, scale)), dest.as_mut_ptr().add(x));
                        }
                        x += n_lanes;
                    }
                    if x < n {
                        let mask = ops.first_n_mask(n - x);
                        // Safety: The mask selects the `n - x` elements left in
                        // `src` and `dest`.
                        unsafe {
                            let s = ops.load_ptr_mask(src.as_ptr().add(x), mask);
                            let d = ops.load_ptr_mask(dest.as_ptr().add(x), mask);
                            ops.store_ptr_mask(
                                ops.add(d, ops.mul(s, scale)),
                                dest.as_mut_ptr().add(x),
                                mask,
                            );
                        }
                    }
                }
            }
        }
    }
}

impl DepthwiseConvKernel<i8, u8, i32> for GenericDepthwiseConvKernel {
    fn compute_row(
        &self,
        params: &ConvParams,
        out_row: &mut [MaybeUninit<i32>],
        out_y: usize,
        out_init: i32,
        image_chan: &[i8],
        kernel_chan: NdTensorView<u8, 2>,
        input_zero: i8,
        kernel_zero: u8,
    ) {
        let kernel_view = kernel_chan.weakly_checked_view();
        let input_zero = input_zero as i32;
        let kernel_zero = kernel_zero as i32;

        // Initialize output row.
        for x in out_row.iter_mut() {
            x.write(out_init);
        }
        let out_row: &mut [i32] = unsafe { out_row.assume_init() };

        for k_y in 0..params.kernel_h {
            let in_y = out_y * params.stride_h + k_y * params.dilation_y;
            if in_y < params.pad_top || in_y >= params.in_h + params.pad_top {
                continue;
            }

            let in_row_y = in_y - params.pad_top;
            let in_row = &image_chan[in_row_y * params.in_row_stride..][..params.in_row_len];

            for (k_x, (in_range, out_range)) in params.col_range_for_kernel_x.iter().enumerate() {
                let dest = &mut out_row[out_range.clone()];
                let src = &in_row[in_range.clone()];
                let scale = kernel_view[[k_y, k_x]] as i32 - kernel_zero;

                let src_els = src.len().div_ceil(params.stride_w);
                debug_assert!(src_els == dest.len());

                unroll_loop!(0..src_els, i, 4, {
                    unsafe {
                        *dest.get_unchecked_mut(i) +=
                            (*src.get_unchecked(i * params.stride_w) as i32 - input_zero) * scale;
                    }
                });
            }
        }
    }
}

/// Compute depthwise convolution for the block of channels from `input`
/// specified by `chan_range` into `output`.
///
/// Convolutions where the group count is equal to the input and output
/// channel count are referred to as _depthwise_. These use a different
/// implementation than general convolutions for efficiency.
///
/// `X`, `W` and `Y` are the input, weight and output data types respectively.
pub struct DepthwiseConvExecutor<X: Copy, W, Y: Copy + Default> {
    kernel: Box<dyn DepthwiseConvKernel<X, W, Y> + Sync>,
}

impl<X: Copy + Default + Sync, W: Copy + Default + Sync, Y: Copy + Default>
    DepthwiseConvExecutor<X, W, Y>
{
    /// Compute depthwise convolution for the block of channels from `input`
    /// specified by `chan_range` into `output`.
    ///
    /// `col_range_for_kernel_x` is a precomputed map of kernel X coordinate to
    /// `(in_range, out_range)` of column ranges that are valid for the input and
    /// output.
    ///
    /// When this function returns, all elements of `output` will have been
    /// initialized.
    fn depthwise_conv_2d_block(
        &self,
        mut output: NdTensorViewMut<MaybeUninit<Y>, 3>, // C, H, W
        chan_range: Range<usize>,
        input: NdTensorView<X, 3>,  // C, H, W
        kernel: NdTensorView<W, 4>, // C, _, Kh, Kw
        bias: Option<NdTensorView<Y, 1>>,
        padding: [usize; 4],
        strides: [usize; 2],
        dilations: [usize; 2],
        col_range_for_kernel_x: &[(Range<usize>, Range<usize>)],
        input_zero: Option<X>,
        kernel_zero: Option<&[W]>,
    ) {
        debug_assert_eq!(input.stride(2), 1, "last dim of input is not contiguous");
        debug_assert_eq!(output.stride(2), 1, "last dim of output is not contiguous");

        let [_, out_h, _out_w] = output.shape();
        let [_, _, k_h, _k_w] = kernel.shape();
        let [_, in_h, _in_w] = input.shape();
        let [stride_h, stride_w] = strides;
        let [pad_top, _pad_left, _pad_bottom, _pad_right] = padding;
        let [dilation_y, _dilation_x] = dilations;

        let conv_params = ConvParams {
            stride_h,
            stride_w,
            kernel_h: k_h,
            pad_top,
            dilation_y,
            in_h,
            in_row_stride: input.stride(1),
            in_row_len: input.size(2),
            col_range_for_kernel_x,
        };

        let input_zero = input_zero.unwrap_or_default();
        for c in chan_range.clone() {
            let kernel_view = kernel.slice([c, 0]);

            let mut out_chan = output.slice_mut([c - chan_range.start]);
            let out_row_stride = out_chan.stride(0);
            let out_row_len = out_chan.size(1);
            let out_chan_data = out_chan.data_mut().unwrap();

            let in_chan = input.slice([c]);
            let in_chan_data = in_chan.data().unwrap();

            let init_value = if let Some(bias) = bias {
                bias[c]
            } else {
                Y::default()
            };

            let kernel_zero = kernel_zero.map(|kz| kz[c]).unwrap_or_default();

            // Here and in the kernel implementations we use manual slicing of
            // the input data rather than tensor `slice` methods for efficiency.
            self.kernel.compute_channel(
                &conv_params,
                out_chan_data,
                out_row_stride,
                out_row_len,
                out_h,
                init_value,
                in_chan_data,
                kernel_view,
                input_zero,
                kernel_zero,
            );
        }
    }

    /// Compute a depthwise convolution of a 2D image.
    pub fn depthwise_conv_2d(
        &self,
        pool: &BufferPool,
        input: &NdTensorView<X, 4>,
        kernel: &NdTensorView<W, 4>,
        bias: Option<NdTensorView<Y, 1>>,
        padding: [usize; 4],
        strides: [usize; 2],
        dilations: [usize; 2],
        out_hw: [usize; 2],
        input_zero: Option<X>,
        kernel_zero: Option<&[W]>,
    ) -> NdTensor<Y, 4> {
        let [batch, _in_c, _in_h, in_w]: [usize; 4] = input.shape();
        let [out_c, _, _k_h, k_w]: [usize; 4] = kernel.shape();
        let [_pad_top, pad_left, _pad_bottom, _pad_right] = padding;
        let [_stride_h, stride_w] = strides;
        let [_dilation_y, dilation_x] = dilations;
        let [out_h, out_w] = out_hw;

        let mut output = NdTensor::uninit_in(pool, [batch, out_c, out_h, out_w]);

        // `conv_2d_depthwise_block` assumes contiguous last dimension.
        let input = input.to_contiguous_in(pool).auto_return(pool);

        // Map of kernel X position to `(in_range, out_range)` of column ranges that
        // are used in the inner loop.
        let col_range_for_kernel_x: SmallVec<[_; 7]> = (0..k_w)
            .map(|k_x| {
                let (min_out_x, max_out_x) =
                    min_max_out_x_coords(k_x, in_w, pad_left, stride_w, dilation_x, out_w);

                // If the output range is empty, the input range must be too. Exit
                // early in case `max_out_x` is zero.
                //
                // This can happen if all the input coordinates which this kernel
                // column would be multiplied with are part of the padding region.
                if min_out_x == max_out_x {
                    return (0..0, 0..0);
                }

                let min_in_x = min_out_x * stride_w + k_x * dilation_x - pad_left;
                let max_in_x = (max_out_x - 1) * stride_w + k_x * dilation_x - pad_left + 1;

                (min_in_x..max_in_x, min_out_x..max_out_x)
            })
            .collect();

        let mut n_init = 0;
        for n in 0..batch {
            let mut out_chans = output.slice_mut(n);
            let input = input.slice(n);

            n_init += out_chans
                .axis_iter_mut(0)
                .into_par_iter()
                .enumerate()
                .map(|(out_chan, mut out_chans)| {
                    let mut out_chans = out_chans
                        .reshaped_mut([1, out_chans.size(0), out_chans.size(1)])
                        .unwrap();
                    self.depthwise_conv_2d_block(
                        out_chans.view_mut(),
                        out_chan..out_chan + 1,
                        input,
                        kernel.view(),
                        bias,
                        padding,
                        strides,
                        dilations,
                        &col_range_for_kernel_x,
                        input_zero,
                        kernel_zero,
                    );

                    out_chans.len()
                })
                .sum::<usize>();
        }

        // Safety: We initialized all output rows
        assert!(n_init == output.len());
        unsafe { output.assume_init() }
    }
}

impl Default for DepthwiseConvExecutor<f32, f32, f32> {
    fn default() -> Self {
        DepthwiseConvExecutor {
            kernel: Box::new(SimdDepthwiseConvKernel {}),
        }
    }
}

impl Default for DepthwiseConvExecutor<i8, u8, i32> {
    fn default() -> Self {
        DepthwiseConvExecutor {
            kernel: Box::new(GenericDepthwiseConvKernel {}),
        }
    }
}

// nb. Tests for depthwise conv are implemented in the main `conv.rs` module,
// except for the comparison of kernels below.

#[cfg(test)]
mod tests {
    use rten_tensor::NdTensor;
    use rten_tensor::prelude::*;
    use rten_tensor::rng::XorShiftRng;

    use super::{DepthwiseConvExecutor, GenericDepthwiseConvKernel, SimdDepthwiseConvKernel};
    use crate::buffer_pool::BufferPool;

    /// The SIMD kernel must produce exactly the same bits as the generic one.
    #[test]
    fn test_simd_depthwise_matches_generic() {
        let generic = DepthwiseConvExecutor::<f32, f32, f32> {
            kernel: Box::new(GenericDepthwiseConvKernel {}),
        };
        let simd = DepthwiseConvExecutor::<f32, f32, f32> {
            kernel: Box::new(SimdDepthwiseConvKernel {}),
        };
        let pool = BufferPool::new();
        let mut rng = XorShiftRng::new(1234);
        let chans = 3;
        let mut n_cases = 0;

        let widths: Vec<usize> = (1..=40).chain([64, 256, 271]).collect();
        for [k_h, k_w] in [[1, 31], [1, 16], [1, 15], [1, 8], [3, 3], [7, 7]] {
            let in_h = if k_h == 1 { 1 } else { 9 };
            for &in_w in &widths {
                for pad in [false, true] {
                    for dilation in [1, 2] {
                        for strides in [[1, 1], [2, 1], [1, 2]] {
                            for batch in [1, 2] {
                                for with_bias in [false, true] {
                                    let [pad_h, pad_w] =
                                        if pad { [k_h / 2, k_w / 2] } else { [0, 0] };
                                    let span_h = dilation * (k_h - 1) + 1;
                                    let span_w = dilation * (k_w - 1) + 1;
                                    if in_h + 2 * pad_h < span_h || in_w + 2 * pad_w < span_w {
                                        continue;
                                    }
                                    let out_h = (in_h + 2 * pad_h - span_h) / strides[0] + 1;
                                    let out_w = (in_w + 2 * pad_w - span_w) / strides[1] + 1;

                                    let input = NdTensor::<f32, 4>::rand(
                                        [batch, chans, in_h, in_w],
                                        &mut rng,
                                    );
                                    let kernel =
                                        NdTensor::<f32, 4>::rand([chans, 1, k_h, k_w], &mut rng);
                                    let bias_values = NdTensor::<f32, 1>::rand([chans], &mut rng);
                                    let bias = with_bias.then_some(bias_values.view());

                                    let run = |exec: &DepthwiseConvExecutor<f32, f32, f32>| {
                                        exec.depthwise_conv_2d(
                                            &pool,
                                            &input.view(),
                                            &kernel.view(),
                                            bias,
                                            [pad_h, pad_w, pad_h, pad_w],
                                            strides,
                                            [dilation, dilation],
                                            [out_h, out_w],
                                            None,
                                            None,
                                        )
                                    };
                                    let expected = run(&generic);
                                    let actual = run(&simd);
                                    assert_eq!(actual.shape(), expected.shape());
                                    assert!(
                                        actual
                                            .iter()
                                            .zip(expected.iter())
                                            .all(|(a, e)| a.to_bits() == e.to_bits()),
                                        "kernel {k_h}x{k_w} width {in_w} pad {pad} dilation {dilation} \
                                         strides {strides:?} batch {batch} bias {with_bias}"
                                    );
                                    n_cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(n_cases > 1000, "only {n_cases} cases");
    }
}
