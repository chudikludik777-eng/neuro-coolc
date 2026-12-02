#include <torch/extension.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

namespace {

constexpr int kBlockSize = 128;

__device__ __forceinline__ void reduce_pair(
    float* first,
    float* second,
    float first_value,
    float second_value,
    int thread_id) {
  first[thread_id] = first_value;
  second[thread_id] = second_value;
  __syncthreads();
  for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (thread_id < stride) {
      first[thread_id] += first[thread_id + stride];
      second[thread_id] += second[thread_id + stride];
    }
    __syncthreads();
  }
}

__device__ __forceinline__ float reduce_max(
    float* values,
    float* scratch,
    float value,
    int thread_id) {
  scratch[thread_id] = value;
  __syncthreads();
  for (int stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (thread_id < stride) {
      scratch[thread_id] =
          fmaxf(scratch[thread_id], scratch[thread_id + stride]);
    }
    __syncthreads();
  }
  return scratch[0];
}

template <typename scalar_t>
__global__ void coolc_quant_step_kernel(
    scalar_t* weights,
    const scalar_t* gradients,
    const int64_t* active_rows,
    const float* row_lr_scales,
    int8_t* m_q,
    uint8_t* v_q,
    at::Half* m_scale,
    at::Half* v_scale,
    float* row_metrics,
    int64_t n_rows,
    int64_t n_cols,
    int64_t n_blocks,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    float bias1,
    float bias2_sqrt,
    bool protect_orthogonal) {
  const int thread_id = threadIdx.x;
  const int64_t active_slot = blockIdx.x;
  const int64_t row = active_rows[active_slot];
  const float effective_lr = lr * row_lr_scales[active_slot];
  __shared__ float shared_a[kBlockSize];
  __shared__ float shared_b[kBlockSize];
  __shared__ float shared_c[kBlockSize];
  __shared__ float shared_d[kBlockSize];

  float dot_local = 0.0f;
  float momentum_norm_local = 0.0f;
  for (int64_t block = 0; block < n_blocks; ++block) {
    const int64_t column = block * kBlockSize + thread_id;
    if (column < n_cols) {
      const int64_t offset = row * n_cols + column;
      const float old_m_scale = static_cast<float>(m_scale[row * n_blocks + block]);
      const float old_m =
          static_cast<float>(m_q[offset]) * old_m_scale / 127.0f;
      float gradient = static_cast<float>(gradients[offset]);
      gradient = (::isfinite(gradient) ? gradient : 0.0f);
      gradient = fminf(1.0f, fmaxf(-1.0f, gradient));
      dot_local += gradient * old_m;
      momentum_norm_local += old_m * old_m;
    }
  }
  reduce_pair(
      shared_a, shared_b, dot_local, momentum_norm_local, thread_id);
  const float dot = shared_a[0];
  const float momentum_norm = shared_b[0];
  const bool conflict =
      protect_orthogonal && (row_lr_scales[active_slot] < 0.99f) &&
      (dot < 0.0f);
  const float projection_scale =
      conflict ? dot / (momentum_norm + 1.0e-6f) : 0.0f;
  float clean_norm_local = 0.0f;
  float raw_norm_local = 0.0f;

  for (int64_t block = 0; block < n_blocks; ++block) {
    const int64_t column = block * kBlockSize + thread_id;
    const int64_t scale_offset = row * n_blocks + block;
    if (column < n_cols) {
      const int64_t offset = row * n_cols + column;
      const float old_m_scale = static_cast<float>(m_scale[scale_offset]);
      const float old_v_scale = static_cast<float>(v_scale[scale_offset]);
      const float old_m =
          static_cast<float>(m_q[offset]) * old_m_scale / 127.0f;
      const float old_v =
          static_cast<float>(v_q[offset]) * old_v_scale / 255.0f;
      float gradient = static_cast<float>(gradients[offset]);
      gradient = (::isfinite(gradient) ? gradient : 0.0f);
      gradient = fminf(1.0f, fmaxf(-1.0f, gradient));
      const float clean_gradient =
          conflict ? gradient - projection_scale * old_m : gradient;

      raw_norm_local += gradient * gradient;
      clean_norm_local += clean_gradient * clean_gradient;

      const float new_m =
          beta1 * old_m + (1.0f - beta1) * clean_gradient;
      const float new_v =
          beta2 * old_v +
          (1.0f - beta2) * clean_gradient * clean_gradient;
      const float update =
          (new_m / bias1) /
          (sqrtf(fmaxf(new_v, 0.0f)) / bias2_sqrt + epsilon);
      const float weight = static_cast<float>(weights[offset]);
      const float updated_weight =
          weight * (1.0f - effective_lr * weight_decay) -
          effective_lr * update;
      weights[offset] = static_cast<scalar_t>(updated_weight);
      shared_a[thread_id] = new_m;
      shared_b[thread_id] = new_v;
    } else {
      shared_a[thread_id] = 0.0f;
      shared_b[thread_id] = 0.0f;
    }
    __syncthreads();

    float max_m = reduce_max(
        shared_a, shared_c, fabsf(shared_a[thread_id]), thread_id);
    float max_v = reduce_max(
        shared_b, shared_d, fmaxf(shared_b[thread_id], 0.0f), thread_id);
    const float safe_max_m = fmaxf(max_m, 1.0e-12f);
    const float safe_max_v = fmaxf(max_v, 1.0e-12f);
    if (thread_id == 0) {
      m_scale[scale_offset] = static_cast<at::Half>(safe_max_m);
      v_scale[scale_offset] = static_cast<at::Half>(safe_max_v);
    }
    __syncthreads();

    if (column < n_cols) {
      const int64_t offset = row * n_cols + column;
      const float m_value = shared_a[thread_id];
      const float v_value = fmaxf(shared_b[thread_id], 0.0f);
      const float m_quantized =
          fminf(127.0f, fmaxf(-127.0f, nearbyintf(m_value / safe_max_m * 127.0f)));
      const float v_quantized =
          fminf(255.0f, fmaxf(0.0f, nearbyintf(v_value / safe_max_v * 255.0f)));
      m_q[offset] = static_cast<int8_t>(m_quantized);
      v_q[offset] = static_cast<uint8_t>(v_quantized);
    }
    __syncthreads();
  }

  reduce_pair(
      shared_a, shared_b, clean_norm_local, raw_norm_local, thread_id);
  if (thread_id == 0) {
    row_metrics[active_slot * 2] =
        conflict ? 0.0f : 1.0f;
    row_metrics[active_slot * 2 + 1] =
        fmaxf(0.0f, 1.0f - shared_a[0] / (shared_b[0] + 1.0e-12f));
  }
}

}  // namespace

std::vector<torch::Tensor> coolc_quant_step_cuda(
    torch::Tensor weights,
    torch::Tensor gradients,
    torch::Tensor active_rows,
    torch::Tensor row_lr_scales,
    torch::Tensor m_q,
    torch::Tensor v_q,
    torch::Tensor m_scale,
    torch::Tensor v_scale,
    double lr,
    double beta1,
    double beta2,
    double epsilon,
    double weight_decay,
    double bias1,
    double bias2_sqrt,
    bool protect_orthogonal) {
  TORCH_CHECK(weights.is_cuda() && gradients.is_cuda(), "weights and gradients must be CUDA tensors");
  TORCH_CHECK(
      weights.device() == gradients.device() &&
          weights.device() == active_rows.device() &&
          weights.device() == row_lr_scales.device() &&
          weights.device() == m_q.device() &&
          weights.device() == v_q.device() &&
          weights.device() == m_scale.device() &&
          weights.device() == v_scale.device(),
      "all CUDA tensors must be on the same device");
  TORCH_CHECK(weights.is_contiguous() && gradients.is_contiguous(), "weights and gradients must be contiguous");
  TORCH_CHECK(weights.scalar_type() == gradients.scalar_type(), "weights and gradients must have matching dtypes");
  TORCH_CHECK(active_rows.is_cuda() && active_rows.scalar_type() == torch::kInt64, "active_rows must be CUDA int64");
  TORCH_CHECK(row_lr_scales.is_cuda() && row_lr_scales.scalar_type() == torch::kFloat32, "row_lr_scales must be CUDA float32");
  TORCH_CHECK(m_q.scalar_type() == torch::kInt8 && v_q.scalar_type() == torch::kUInt8, "moment buffers must be int8/uint8");
  TORCH_CHECK(weights.dim() == 2, "weights must be a matrix");
  TORCH_CHECK(
      weights.scalar_type() == torch::kFloat16 ||
          weights.scalar_type() == torch::kBFloat16 ||
          weights.scalar_type() == torch::kFloat32,
      "weights must be float16, bfloat16, or float32");
  TORCH_CHECK(
      m_scale.scalar_type() == torch::kFloat16 &&
          v_scale.scalar_type() == torch::kFloat16,
      "moment scales must be float16");
  TORCH_CHECK(active_rows.numel() == row_lr_scales.numel(), "active rows and LR scales must have equal lengths");

  const int64_t n_rows = weights.size(0);
  const int64_t n_cols = weights.size(1);
  const int64_t n_blocks = (n_cols + kBlockSize - 1) / kBlockSize;
  TORCH_CHECK(m_q.numel() == n_rows * n_cols && v_q.numel() == n_rows * n_cols, "moment tensor shape mismatch");
  TORCH_CHECK(m_scale.numel() == n_rows * n_blocks && v_scale.numel() == n_rows * n_blocks, "moment scale shape mismatch");
  auto metrics = torch::empty(
      {active_rows.numel(), 2},
      weights.options().dtype(torch::kFloat32));

  if (active_rows.numel() == 0) {
    return {metrics};
  }

  const c10::cuda::CUDAGuard device_guard(weights.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      weights.scalar_type(),
      "coolc_quant_step_cuda",
      [&] {
        coolc_quant_step_kernel<scalar_t><<<
            active_rows.numel(), kBlockSize, 0, stream>>>(
            weights.data_ptr<scalar_t>(),
            gradients.data_ptr<scalar_t>(),
            active_rows.data_ptr<int64_t>(),
            row_lr_scales.data_ptr<float>(),
            m_q.data_ptr<int8_t>(),
            v_q.data_ptr<uint8_t>(),
            reinterpret_cast<at::Half*>(m_scale.data_ptr<at::Half>()),
            reinterpret_cast<at::Half*>(v_scale.data_ptr<at::Half>()),
            metrics.data_ptr<float>(),
            n_rows,
            n_cols,
            n_blocks,
            static_cast<float>(lr),
            static_cast<float>(beta1),
            static_cast<float>(beta2),
            static_cast<float>(epsilon),
            static_cast<float>(weight_decay),
            static_cast<float>(bias1),
            static_cast<float>(bias2_sqrt),
            protect_orthogonal);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {metrics};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("coolc_quant_step_cuda", &coolc_quant_step_cuda);
}
