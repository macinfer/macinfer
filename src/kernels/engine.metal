// MacInfer kernels in the Metal Shading Language.
// CMake builds this file into engine.metallib when the Metal compiler is installed.
// Remove the "//" in front of an include when its header has code.
// Design doc: Kernels.

#include "calibrate.h"
#include "matvec.h"
#include "elementwise.h"
#include "norms.h"
#include "rope.h"
#include "attention.h"
#include "attention_prefill.h"
#include "routers.h"
#include "matmul.h"
#include "v4_linear.h"
#include "v4_ops.h"
#include "v4_attention.h"
#include "v4_matmul.h"
#include "v4_prompt.h"
#include "inkling2_ops.h"
#include "inkling2_attention.h"
#include "inkling2_experts.h"
#include "inkling2_matmul.h"
#include "inkling2_prompt.h"
#include "inkling2_attention_tiled.h"
#include "inkling2_attention_split.h"
#include "qwen4_ops.h"
#include "qwen4_deltanet.h"
#include "qwen4_attention.h"
