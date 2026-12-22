// Derived from Splash (Apache-2.0): runtime/engine/KvPageTier.cpp at upstream commit d40c250f. Unchanged.
#include "engine/KvPageTier.hpp"

namespace splash::engine {

template class BasicKvPageTier<kv::PageStorage>;

} // namespace splash::engine
