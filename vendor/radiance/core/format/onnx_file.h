/* onnx_file.h -- an ONNX model's weights (its graph's initializers) as tensors, read from the
 * protobuf as data.
 *
 * A model part may ship only as ONNX: Ming-3.0-tts' CAM++ speaker encoder is campplus.onnx. This
 * reads the few protobuf fields that hold weights -- ModelProto.graph, GraphProto.initializer and
 * .node, TensorProto's dims, data_type, name and its values (raw_data, or packed float_data /
 * int64_data / int32_data) -- and skips every other field by its wire type. Nothing runs.
 *
 * Exporters name a weight they folded (a convolution with the batch norm after it) "onnx::Conv_N".
 * Such a name says nothing, so a tensor named that way, used as input 1 or 2 of exactly one node, is
 * named after the node instead: the node's path with its last segment (the operator) dropped,
 * slashes as dots, then `.weight` or `.bias` -- "/head/conv1/Conv" input 1 is "head.conv1.weight".
 * A tensor whose bytes live in an external file is refused by name, as are a truncated field, an
 * unknown wire type and values that do not fill the tensor's shape.
 *
 * Values are read in place from the mmapped file when they are aligned, otherwise copied. */
#pragma once
#include "../rad_internal.h"

#include <memory>
#include <string>
#include <vector>

namespace rad {

struct OnnxTensor {
    std::string          name;
    uint32_t             dtype = RAD_DT_INVALID;
    std::vector<int64_t> shape;
    const uint8_t*       data = nullptr;
    uint64_t             bytes = 0;
};

class OnnxFile {
public:
    OnnxFile() = default;
    ~OnnxFile();
    OnnxFile(const OnnxFile&) = delete;
    OnnxFile& operator=(const OnnxFile&) = delete;

    /* RAD_OK, or a negative RAD_E_* with `why` saying what was refused. */
    int  open(const std::string& path, std::string* why);
    void close();

    const std::vector<OnnxTensor>& tensors() const { return tensors_; }

private:
    int parse(std::string* why);

    int            fd_ = -1;
    uint8_t*       map_ = nullptr;
    const uint8_t* base_ = nullptr;
    uint64_t       bytes_ = 0;
    std::vector<OnnxTensor> tensors_;
    std::vector<std::unique_ptr<uint8_t[]>> owned_;
};

}  /* namespace rad */
