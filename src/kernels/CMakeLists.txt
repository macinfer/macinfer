# Kernels in the Metal Shading Language. One file, engine.metal, includes one header per family.
if(NOT MACINFER_BUILD_KERNELS)
  message(STATUS "MacInfer: skipping src/kernels because MACINFER_BUILD_KERNELS=OFF.")
elseif(MACINFER_HAVE_METAL_COMPILER)
  macinfer_add_metallib(macinfer_kernels
    SOURCE   "${CMAKE_CURRENT_SOURCE_DIR}/engine.metal"
    OUTPUT   engine
    INCLUDES
      "${CMAKE_CURRENT_SOURCE_DIR}/calibrate.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/params.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/elementwise.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/matvec.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/matmul.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/attention.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/attention_prefill.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/norms.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/rope.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/routers.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/v4_linear.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/v4_ops.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/v4_attention.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/v4_matmul.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/v4_prompt.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_params.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_ops.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_attention.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_experts.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_matmul.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_prompt.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_attention_tiled.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/inkling2_attention_split.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_params.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_ops.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_deltanet.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_attention.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_matmul.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_prompt.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next_params.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next_common.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next_ops.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next_kda.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next_dsa.h")
  install(FILES "${CMAKE_BINARY_DIR}/engine.metallib"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/macinfer")
else()
  message(STATUS
    "MacInfer: no Metal compiler found, so the kernels in src/kernels are not built. "
    "Install full Xcode, then run: xcodebuild -downloadComponent MetalToolchain")
endif()
