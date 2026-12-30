#include <torch/extension.h>
#include <pybind11/stl.h>

#include <vector>

std::vector<torch::Tensor> pack_cuda(torch::Tensor input, torch::Tensor ids);
std::vector<torch::Tensor> unpack_cuda(torch::Tensor input, torch::Tensor ids);
std::vector<float> time_cuda(
    torch::Tensor input, torch::Tensor ids, bool decode, int warmup, int trials);
std::vector<int> cuda_versions();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("pack", &pack_cuda);
    module.def("unpack", &unpack_cuda);
    module.def("measure", &time_cuda);
    module.def("versions", &cuda_versions);
}
