// metal-cpp is header-only. Exactly one source file must define these two macros before
// it includes the headers. That file then holds the one copy of the metal-cpp symbols.
// Every other file includes <Metal/Metal.hpp> with no macro.
#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
